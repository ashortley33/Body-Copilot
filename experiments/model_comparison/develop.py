"""Development stage: tune every model on the release validation split, run rolling-origin CV
inside development (dates <= 2022-01-05), then freeze configs and cutoffs to frozen.json.

Never reads score-period labels. Run posthoc.py afterwards for the 2022 score period."""
import argparse
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from common import (FIRST_SCORE, FIRST_VALID, HERE, LAST_DEV, SEED, choose_cut, fold_labels, load,
                    read_inputs, score, sha256, timing, window_truth, HOUR_FEATURES, DAY_FEATURES)
from models import (DAILY, DAILY_GRID, HOURLY, HOURLY_GRID, RELEASE_DAILY, RELEASE_HOURLY, SEQ_SEEDS,
                    SEQUENCE, SEQUENCE_GRID, SVM_DAYS, TooSlow, hgb, seq_fit, seq_predict, seq_size, size)

HGB = "HistGradientBoosting (release)"  # internal key (model file names); shown as the tuned family
RELEASE = "Release HGB (frozen config)"  # the shipped settings, refit here as the reference
SHOW = {HGB: "HistGradientBoosting (tuned)"}


MIN_DAYS, MIN_WORKOUTS = 20, 5  # post-hoc per-participant metrics need this many labeled days / workouts
GATE_ONLY = ["average_precision", "roc_auc", "brier"]  # in the hourly stage these describe the shared daily gate


def show(frame):
    """Display names; blank daily-gate probability metrics on hourly-stage rows."""
    frame = frame.assign(model=frame.model.replace(SHOW))
    cols = [c for c in GATE_ONLY if c in frame]
    frame.loc[frame.stage.eq("hourly"), cols] = np.nan
    return frame
CV_START = pd.Timestamp("2019-10-01")  # blocks before this have <1,000 labeled days per quarter
N_BLOCKS = 6                            # 5 folds: fit < B[k-1], cutoff on B[k-1], test on B[k]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def evaluate(y, p, gate, hit, exact, prob=True):
    out = score(y, gate, hit, exact)
    if p is not None and len(np.unique(y)) == 2 and np.ptp(p) > 0:
        out.update(average_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                   brier=brier_score_loss(y, np.clip(p, 0, 1)) if prob else np.nan)
    else:
        out.update(average_precision=float(np.mean(y)), roc_auc=.5, brier=np.nan)
    return out


def hour_quality(scores, truth):
    known = np.isfinite(truth)
    return dict(hour_average_precision=average_precision_score(truth[known], scores[known]),
                hour_roc_auc=roc_auc_score(truth[known], scores[known]))


def daily_fit(name, cfg, X, y):
    idx = np.arange(len(y))
    if name == "SVM (RBF)" and len(idx) > SVM_DAYS:
        idx = np.sort(np.random.default_rng(SEED).choice(idx, SVM_DAYS, replace=False))
    t = time.time()
    model = DAILY[name](cfg).fit(X[idx], y[idx])
    return model, time.time() - t


def hourly_scores(model, X):
    return model.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(-1, 24)


def per1000(seconds, n_days):
    return 1000 * seconds / n_days


class Study:
    def __init__(self, routine, sensors, cache, out):
        self.cache, self.out = cache, out
        self.meta, a, self.key = load(routine, sensors, cache)
        self.daily, self.hourly = np.asarray(a["daily"]), a["hourly"]
        self.truth, self.grid = np.asarray(a["truth"]), np.asarray(a["grid"])
        self.y = self.meta.label.to_numpy()
        self.rows = read_inputs(routine, sensors)
        (cache / "models").mkdir(exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "figures").mkdir(exist_ok=True)

    def stage(self, name, fn):
        """Resume support: each finished stage is stored in the (git-ignored) cache."""
        f = self.cache / f"stage_{name}.joblib"
        if f.exists():
            print("Loaded finished stage", name, flush=True)
            return joblib.load(f)
        result = fn()
        joblib.dump(result, f)
        return result

    def hour_rows(self, days, truth):
        mask = days[:, None] & np.isfinite(truth)
        return np.asarray(self.hourly)[mask], truth[mask]

    def reference_timing(self, fit, truth, targets):
        """Release hourly HGB fit on `fit` days -> (hit, exact) for each target mask."""
        X, Y = self.hour_rows(fit, truth)
        model = hgb(**RELEASE_HOURLY).fit(X, Y)
        return model, [timing(hourly_scores(model, np.asarray(self.hourly[t])), truth[t]) for t in targets]

    # ------------------------------------------------------------------ validation-split tuning
    def tune(self):
        m = self.meta
        tr = m.split.eq("train").to_numpy()
        va = (m.split.eq("threshold") & m.label.notna()).to_numpy()
        dtr = tr & m.label.notna().to_numpy()
        vy, T = self.y[va], self.truth
        print("Reference hourly HGB", flush=True)
        ref, [(hit, exact)] = self.reference_timing(tr, T, [va])
        assert np.array_equal(window_truth(ref, np.asarray(self.hourly[va]), T[va])[0], hit)
        joblib.dump(ref, self.cache / "models" / "reference_hourly.joblib")
        release = json.loads((HERE.parent / "final_next_day_workout" / "metrics.json").read_text())["selection"]
        grid_rows, daily, hourly = [], {}, {}

        for name in DAILY:
            best = None
            for i, cfg in enumerate(DAILY_GRID[name]):
                model, secs = daily_fit(name, cfg, self.daily[dtr], self.y[dtr])
                t = time.time()
                p = model.predict_proba(self.daily[va])[:, 1]
                infer = per1000(time.time() - t, va.sum())
                cut = choose_cut(vy, p, hit)
                r = evaluate(vy, p, p >= cut, hit, exact)
                grid_rows.append(dict(stage="daily", model=name, config=i, params=json.dumps(cfg),
                                      cutoff=cut, **{k: r[k] for k in ["timed_reminder_f1", "f1", "average_precision"]}))
                print(f"daily {name} #{i} timed-F1 {r['timed_reminder_f1']:.4f} ({secs:.0f}s)", flush=True)
                if best is None or r["timed_reminder_f1"] > best["metrics"]["timed_reminder_f1"]:
                    f1cut = choose_cut(vy, p, np.ones_like(hit))  # all-hit objective == daily F1
                    best = dict(config=cfg, cutoff=cut, max_f1_cutoff=f1cut, metrics=r,
                                max_f1=score(vy, p >= f1cut, hit, exact)["f1"], train_seconds=secs,
                                infer_ms_per_1000_days=1000 * infer, size=size(model))
                    joblib.dump(model, self.cache / "models" / f"daily_{slug(name)}.joblib")
            daily[name] = best
        # Parity gate: the release settings reproduce the release validation selection exactly.
        theirs = release["daily_history"]
        release_model = hgb(**RELEASE_DAILY).fit(self.daily[dtr], self.y[dtr])
        release_p = release_model.predict_proba(self.daily[va])[:, 1]
        assert abs(choose_cut(vy, release_p, hit) - theirs["cutoff"]) < 1e-12, "release cutoff not reproduced"
        assert abs(score(vy, release_p >= theirs["cutoff"], hit, exact)["timed_reminder_f1"] - theirs["timed_reminder_f1"]) < 1e-12
        joblib.dump(release_model, self.cache / "models" / "release_daily.joblib")
        print("Parity OK: release validation cutoff", theirs["cutoff"], flush=True)

        for name, column, baseline in [("Always recommend", None, True), ("Weekday routine rule", "rate_weekday", True)]:
            p = np.ones(va.sum()) if column is None else self.daily[va, DAY_FEATURES.index(column)]
            cut = choose_cut(vy, p, hit)
            f1cut = choose_cut(vy, p, np.ones_like(hit))
            daily[name] = dict(config=None, cutoff=cut, max_f1_cutoff=f1cut, baseline=baseline,
                               metrics=evaluate(vy, p if column else None, p >= cut, hit, exact),
                               max_f1=score(vy, p >= f1cut, hit, exact)["f1"], train_seconds=0.,
                               infer_ms_per_1000_days=np.nan, size="rule")

        X, Y = self.hour_rows(tr, T)
        for name in HOURLY:
            best = None
            for i, cfg in enumerate(HOURLY_GRID[name]):
                t = time.time()
                model = HOURLY[name](cfg).fit(X, Y)
                secs = time.time() - t
                t = time.time()
                s = hourly_scores(model, np.asarray(self.hourly[va]))
                infer = per1000(time.time() - t, va.sum())
                h, e = timing(s, T[va])
                crit = float(h[vy == 1].mean())
                grid_rows.append(dict(stage="hourly", model=name, config=i, params=json.dumps(cfg),
                                      workout_day_window=crit))
                print(f"hourly {name} #{i} window {crit:.4f} ({secs:.0f}s)", flush=True)
                if best is None or crit > best["workout_day_window"]:
                    cut = choose_cut(vy, release_p, h)  # HGB daily gate, cutoff re-chosen for this timing
                    best = dict(config=cfg, cutoff=cut, workout_day_window=crit, train_seconds=secs,
                                infer_ms_per_1000_days=1000 * infer, size=size(model),
                                metrics={**evaluate(vy, release_p, release_p >= cut, h, e), **hour_quality(s, T[va])})
                    joblib.dump(model, self.cache / "models" / f"hourly_{slug(name)}.joblib")
            hourly[name] = best
        s = np.asarray(self.hourly[va, :, HOUR_FEATURES.index("weekday_same_rate")])
        h, e = timing(s, T[va])
        cut = choose_cut(vy, release_p, h)
        hourly["Weekday same-hour rule"] = dict(config=None, cutoff=cut, workout_day_window=float(h[vy == 1].mean()),
                                                train_seconds=0., infer_ms_per_1000_days=np.nan, size="rule", baseline=True,
                                                metrics={**evaluate(vy, release_p, release_p >= cut, h, e), **hour_quality(s, T[va])})
        first = next(r for r in grid_rows if r["stage"] == "hourly" and r["model"] == HGB and r["config"] == 0)
        assert abs(first["workout_day_window"] - release["hourly_history"]["workout_day_window"]) < 1e-12

        return dict(daily=daily, hourly=hourly, grid_rows=grid_rows,
                    val=dict(release_p=release_p, hit=hit, exact=exact, y=vy, release_cut=theirs["cutoff"]))

    def tune_sequence(self, name, val):
        """3 seeds x 2 configs on the validation split; config chosen by mean own timed-reminder F1."""
        m, T = self.meta, self.truth
        tr = m.split.eq("train").to_numpy()
        va = (m.split.eq("threshold") & m.label.notna()).to_numpy()
        vy, hit, exact, release_p = self.y[va], val["hit"], val["exact"], val["release_p"]
        seq_tr = tr & (np.isfinite(self.y) | np.isfinite(T).any(axis=1))
        started, runs, grid_rows = time.time(), [], []
        for i, cfg in enumerate(SEQUENCE_GRID):
            for seed in SEQ_SEEDS:
                t = time.time()
                net, epochs = seq_fit(name, cfg, seed, self.grid, self.y, T, seq_tr, va, started)
                secs = time.time() - t
                t = time.time()
                p, s = seq_predict(net, self.grid[np.flatnonzero(va)])
                infer = per1000(time.time() - t, va.sum())
                runs.append(dict(config=i, seed=seed, epochs=epochs, train_seconds=secs,
                                 infer_ms_per_1000_days=1000 * infer, size=seq_size(net),
                                 **self.seq_views(vy, p, s, T[va], hit, exact, release_p)))
                torch.save(net.state_dict(), self.cache / "models" / f"seq_{slug(name)}_{i}_{seed}.pt")
                print(f"seq {name} cfg {i} seed {seed}: own timed-F1 {runs[-1]['own']['timed_reminder_f1']:.4f} "
                      f"({secs:.0f}s, {epochs} epochs)", flush=True)
        frame = pd.DataFrame([dict(config=r["config"], v=r["own"]["timed_reminder_f1"]) for r in runs])
        chosen = int(frame.groupby("config").v.mean().idxmax())
        for r in runs:
            grid_rows.append(dict(stage="sequence", model=name, config=r["config"], seed=r["seed"],
                                  params=json.dumps(SEQUENCE_GRID[r["config"]]),
                                  timed_reminder_f1=r["own"]["timed_reminder_f1"]))
        return dict(config=SEQUENCE_GRID[chosen], config_index=chosen, grid_rows=grid_rows,
                    runs=[r for r in runs if r["config"] == chosen])

    @staticmethod
    def seq_views(y, p, s, truth, ref_hit, ref_exact, release_p):
        """Three views of one sequence model: its own two stages, its daily head with the release
        timing, and its hourly head behind the release daily gate."""
        h, e = timing(s, truth)
        cut = choose_cut(y, p, h)
        dcut = choose_cut(y, p, ref_hit)
        hcut = choose_cut(y, release_p, h)
        f1cut = choose_cut(y, p, np.ones_like(h))
        return dict(cutoff=cut, daily_cutoff=dcut, hourly_cutoff=hcut, max_f1_cutoff=f1cut,
                    own=evaluate(y, p, p >= cut, h, e),
                    daily=evaluate(y, p, p >= dcut, ref_hit, ref_exact),
                    hourly={**evaluate(y, release_p, release_p >= hcut, h, e), **hour_quality(s, truth),
                            "workout_day_window": float(h[y == 1].mean())},
                    max_f1=score(y, p >= f1cut, ref_hit, ref_exact)["f1"])

    def cv_release(self):
        """Release settings in every CV fold (fit < fold start, cutoff on the cutoff block)."""
        b, rows = self.blocks(), []
        for k in range(1, N_BLOCKS):
            y, T = fold_labels(self.rows, self.meta, (b[k - 1], b[k]), through=b[k + 1])
            d = self.meta.date
            fit = (d < b[k - 1]).to_numpy()
            hold = ((d >= b[k - 1]) & (d < b[k])).to_numpy() & np.isfinite(y)
            test = ((d >= b[k]) & (d < b[k + 1])).to_numpy() & np.isfinite(y)
            _, [(hh, _), (th, te)] = self.reference_timing(fit, T, [hold, test])
            dfit = fit & np.isfinite(y)
            model = hgb(**RELEASE_DAILY).fit(self.daily[dfit], y[dfit])
            p_h, p_t = model.predict_proba(self.daily[hold])[:, 1], model.predict_proba(self.daily[test])[:, 1]
            r = evaluate(y[test], p_t, p_t >= choose_cut(y[hold], p_h, hh), th, te)
            f1 = score(y[test], p_t >= choose_cut(y[hold], p_h, np.ones_like(hh)), th, te)["f1"]
            for stage in ["daily", "hourly", "sequence (own two stages)"]:
                rows.append(dict(stage=stage, model=RELEASE, fold=k, **r, max_f1=f1 if stage == "daily" else np.nan,
                                 workout_day_window=float(th[y[test] == 1].mean()) if stage == "hourly" else np.nan))
            print("release fold", k, round(r["timed_reminder_f1"], 4), flush=True)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ rolling-origin CV
    def blocks(self):
        m = self.meta
        dev = m[m.label.notna() & (m.date >= CV_START) & (m.date <= LAST_DEV)].sort_values("date")
        cuts = [CV_START] + [dev.date.iloc[int(len(dev) * k / N_BLOCKS)] for k in range(1, N_BLOCKS)] \
            + [LAST_DEV + pd.Timedelta(days=1)]
        return [pd.Timestamp(c) for c in cuts]

    def cv(self, frozen):
        b = self.blocks()
        rows, block_rows = [], []
        weekday = DAY_FEATURES.index("rate_weekday")
        same_hour = HOUR_FEATURES.index("weekday_same_rate")
        for k in range(1, N_BLOCKS):
            fit_end, hold_end, test_end = b[k - 1], b[k], b[k + 1]
            y, T = fold_labels(self.rows, self.meta, (fit_end, hold_end), through=test_end)
            d = self.meta.date
            fit = (d < fit_end).to_numpy()
            hold = ((d >= fit_end) & (d < hold_end)).to_numpy() & np.isfinite(y)
            test = ((d >= hold_end) & (d < test_end)).to_numpy() & np.isfinite(y)
            hy, ty = y[hold], y[test]
            day = pd.Timedelta(days=1)
            block_rows.append(dict(fold=k, fit_before=str(fit_end.date()),
                                   cutoff_block=f"{fit_end.date()} to {(hold_end - day).date()}",
                                   test_block=f"{hold_end.date()} to {(test_end - day).date()}",
                                   fit_days=int((fit & np.isfinite(y)).sum()), cutoff_days=int(hold.sum()),
                                   test_days=int(test.sum()), test_people=int(self.meta.user_id[test].nunique()),
                                   test_workout_rate=float(ty.mean())))
            print("Fold", block_rows[-1], flush=True)
            ref, [(hh, he), (th, te)] = self.reference_timing(fit, T, [hold, test])
            dfit = fit & np.isfinite(y)
            release_hold = release_test = None
            for name, info in frozen["daily"].items():
                if name == "Always recommend":
                    p_h, p_t = np.ones(hold.sum()), np.ones(test.sum())
                elif name == "Weekday routine rule":
                    p_h, p_t = self.daily[hold, weekday], self.daily[test, weekday]
                else:
                    model, _ = daily_fit(name, info["config"], self.daily[dfit], y[dfit])
                    p_h, p_t = model.predict_proba(self.daily[hold])[:, 1], model.predict_proba(self.daily[test])[:, 1]
                if name == HGB and info["config"] == RELEASE_DAILY:
                    release_hold, release_test = p_h, p_t
                cut = choose_cut(hy, p_h, hh)
                f1cut = choose_cut(hy, p_h, np.ones_like(hh))
                r = evaluate(ty, None if name == "Always recommend" else p_t, p_t >= cut, th, te)
                rows.append(dict(stage="daily", model=name, fold=k, **r, max_f1=score(ty, p_t >= f1cut, th, te)["f1"]))
            if release_hold is None:  # a tuned variant won; the gate is still the release configuration
                model = hgb(**RELEASE_DAILY).fit(self.daily[dfit], y[dfit])
                release_hold, release_test = model.predict_proba(self.daily[hold])[:, 1], model.predict_proba(self.daily[test])[:, 1]
            X, Y = self.hour_rows(fit, T)
            for name, info in frozen["hourly"].items():
                if info.get("baseline"):
                    s_h, s_t = np.asarray(self.hourly[hold, :, same_hour]), np.asarray(self.hourly[test, :, same_hour])
                else:
                    model = ref if (name == HGB and info["config"] == RELEASE_HOURLY) else HOURLY[name](info["config"]).fit(X, Y)
                    s_h, s_t = hourly_scores(model, np.asarray(self.hourly[hold])), hourly_scores(model, np.asarray(self.hourly[test]))
                (h1, _), (h2, e2) = timing(s_h, T[hold]), timing(s_t, T[test])
                cut = choose_cut(hy, release_hold, h1)
                rows.append(dict(stage="hourly", model=name, fold=k, workout_day_window=float(h2[ty == 1].mean()),
                                 **evaluate(ty, release_test, release_test >= cut, h2, e2), **hour_quality(s_t, T[test])))
            seq_days = fit & (np.isfinite(y) | np.isfinite(T).any(axis=1))
            for name, info in frozen["sequence"].items():
                net, _ = seq_fit(name, info["config"], SEQ_SEEDS[0], self.grid, y, T, seq_days, hold, time.time())
                p_h, s_h = seq_predict(net, self.grid[np.flatnonzero(hold)])
                p_t, s_t = seq_predict(net, self.grid[np.flatnonzero(test)])
                h1, _ = timing(s_h, T[hold])
                h2, e2 = timing(s_t, T[test])
                cut, dcut, hcut = choose_cut(hy, p_h, h1), choose_cut(hy, p_h, hh), choose_cut(hy, release_hold, h1)
                f1cut = choose_cut(hy, p_h, np.ones_like(hh))
                rows.append(dict(stage="sequence (own two stages)", model=name, fold=k, **evaluate(ty, p_t, p_t >= cut, h2, e2)))
                rows.append(dict(stage="daily", model=name, fold=k, **evaluate(ty, p_t, p_t >= dcut, th, te),
                                 max_f1=score(ty, p_t >= f1cut, th, te)["f1"]))
                rows.append(dict(stage="hourly", model=name, fold=k, workout_day_window=float(h2[ty == 1].mean()),
                                 **evaluate(ty, release_test, release_test >= hcut, h2, e2), **hour_quality(s_t, T[test])))
                print(f"fold {k} {name} done", flush=True)
        return pd.DataFrame(rows), pd.DataFrame(block_rows)


METRICS = ["f1", "average_precision", "roc_auc", "brier", "balanced_accuracy", "conditional_window",
           "conditional_hour", "all_workout_coverage", "reminder_hit", "timed_reminder_f1",
           "hour_average_precision", "workout_day_window"]


def tables(found, out):
    """Validation-split summary per stage (sequence models: mean and SD over 3 seeds)."""
    rows = []
    for stage in ["daily", "hourly"]:
        for name, info in found[stage].items():
            rows.append(dict(stage=stage, model=name, kind="baseline" if info.get("baseline") else "model",
                             config=json.dumps(info["config"]), cutoff=info["cutoff"],
                             **{k: info["metrics"].get(k) for k in METRICS},
                             max_f1_at_own_cutoff=info.get("max_f1"), train_seconds=info["train_seconds"],
                             infer_ms_per_1000_days=info["infer_ms_per_1000_days"], size=info["size"]))
    for name, info in found["sequence"].items():
        runs = info["runs"]
        for view, stage in [("own", "sequence (own two stages)"), ("daily", "daily"), ("hourly", "hourly")]:
            vals = pd.DataFrame([r[view] for r in runs])
            row = dict(stage=stage, model=name, kind="sequence (3 seeds)", config=json.dumps(info["config"]),
                       cutoff=np.mean([r["cutoff" if view == "own" else view + "_cutoff"] for r in runs]),
                       train_seconds=np.mean([r["train_seconds"] for r in runs]),
                       infer_ms_per_1000_days=np.mean([r["infer_ms_per_1000_days"] for r in runs]), size=runs[0]["size"],
                       max_f1_at_own_cutoff=np.mean([r["max_f1"] for r in runs]) if view == "daily" else None)
            for k in METRICS:
                if k in vals:
                    row[k], row[k + "_seed_sd"] = vals[k].mean(), vals[k].std(ddof=0)
            rows.append(row)
    v = found["val"]
    r = evaluate(v["y"], v["release_p"], v["release_p"] >= v["release_cut"], v["hit"], v["exact"])
    for stage in ["daily", "hourly"]:
        rows.append(dict(stage=stage, model=RELEASE, kind="release", config="release settings",
                         cutoff=v["release_cut"], **{k: r.get(k) for k in METRICS}))
    frame = show(pd.DataFrame(rows))
    frame.to_csv(out / "validation_results.csv", index=False)
    return frame


def main(routine, sensors, cache, out):
    study = Study(routine, sensors, cache, out)
    found = study.stage("tune", study.tune)
    found["sequence"] = {}
    for name in SEQUENCE:
        try:
            found["sequence"][name] = study.stage("seq_" + slug(name), lambda: study.tune_sequence(name, found["val"]))
        except TooSlow as err:
            raise SystemExit(f"STOPPED: {err}. Earlier stages are cached; report before continuing.")
    show(pd.DataFrame(found["grid_rows"] + [r for v in found["sequence"].values() for r in v["grid_rows"]])).to_csv(
        out / "validation_grid.csv", index=False)
    tables(found, out)
    folds, blocks = study.stage("cv", lambda: study.cv(found))
    folds = show(pd.concat([folds, study.stage("cv_release", study.cv_release)], ignore_index=True))
    blocks.to_csv(out / "cv_blocks.csv", index=False)
    folds.to_csv(out / "cv_folds.csv", index=False)
    cols = [c for c in folds.columns if c not in ("stage", "model", "fold")]
    summary = folds.groupby(["stage", "model"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "cv_summary.csv", index=False)
    import figures
    figures.development(out)
    frozen = dict(
        note="Frozen before this study read any score-period label.",
        frozen_at=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        input_hashes=study.key,
        selection=f"fit < {FIRST_VALID.date()}, choose configs and cutoffs on {FIRST_VALID.date()} to "
                  f"{(FIRST_SCORE - pd.Timedelta(days=1)).date()}",
        cv_block_starts=[str(x.date()) for x in study.blocks()],
        versions={p: version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy", "torch", "matplotlib", "duckdb"]}
        | {"python": platform.python_version()},
        seeds=dict(sklearn=SEED, sequence=SEQ_SEEDS, svm_max_days=SVM_DAYS),
        daily={k: dict(config=v["config"], cutoff=v["cutoff"], max_f1_cutoff=v["max_f1_cutoff"], baseline=bool(v.get("baseline")))
               for k, v in found["daily"].items()},
        hourly={k: dict(config=v["config"], gate_cutoff=v["cutoff"], baseline=bool(v.get("baseline")))
                for k, v in found["hourly"].items()},
        sequence={k: dict(config=v["config"], config_index=v["config_index"], seeds=SEQ_SEEDS,
                          cutoffs={str(r["seed"]): dict(own=r["cutoff"], daily=r["daily_cutoff"], hourly=r["hourly_cutoff"],
                                                        max_f1=r["max_f1_cutoff"]) for r in v["runs"]})
                  for k, v in found["sequence"].items()},
        display_names=SHOW, posthoc_rules=dict(min_labeled_days=MIN_DAYS, min_workouts=MIN_WORKOUTS),
        model_file_sha256={f.name: sha256(f) for f in sorted((cache / "models").glob("*"))},
    )
    path = out.parent / "frozen.json"
    if path.exists():  # re-running with cached stages must not move the freeze time
        before = json.loads(path.read_text())
        same = {k: v for k, v in before.items() if k != "frozen_at"} == \
            json.loads(json.dumps({k: v for k, v in frozen.items() if k != "frozen_at"}, default=float))
        if same:
            frozen["frozen_at"] = before["frozen_at"]
    path.write_text(json.dumps(frozen, indent=2, default=float))
    print("Wrote", out.parent / "frozen.json", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routine", type=Path)
    cli.add_argument("sensors", type=Path)
    cli.add_argument("--cache", type=Path, default=HERE.parents[1] / "data" / "model_comparison_cache")
    cli.add_argument("--out", type=Path, default=HERE / "results")
    args = cli.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=6):
        main(args.routine, args.sensors, args.cache, args.out)
