"""Numbers for the NeurIPS-style comparison figures (step 1 of 2; neurips_figures.py plots only these CSVs).

Read-only: loads the hash-frozen models in the cache and the saved CV/post-hoc CSVs; nothing is retuned
and no frozen file is written. New computations are inference only, plus:
  * the busiest-past-hours rule (no training) in the 5 CV folds, with folds rebuilt by fold_labels()
    and the rebuild proven by reproducing the weekday same-hour rule's saved fold scores;
  * one timed refit of the release settings (train split) for the train-time column, not saved.
Selection never uses 2022; 2022 numbers are copied from posthoc_*.csv (busiest rule: gate cutoff chosen
on validation) and labeled post-hoc."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from common import HERE, HOUR_FEATURES, DAY_FEATURES, SEED, choose_cut, fold_labels, load, read_inputs, sha256, timing
from develop import MIN_DAYS, MIN_WORKOUTS, RELEASE, Study, evaluate, hourly_scores, slug
from models import RELEASE_DAILY, RELEASE_HOURLY, SEQUENCE, hgb, seq_predict, size

ROOT = HERE.parents[1]
ROUTINE = ROOT / "data/routine_hourly_development (5).parquet"
SENSORS = ROOT / "data/openmhc_hourly_sensor_values_development (2).parquet"
CACHE, RES = ROOT / "data/model_comparison_cache", HERE / "results"
OUT = RES / "neurips"
OURS = "HGB (ours)"
BUSIEST = "Busiest-past-hours rule"
RANDOM = "Random"   # no-training baseline: uniform random scores, cutoff chosen like every other model
# display name -> (name in the saved CSVs / frozen.json, family)
DAILY = {OURS: (RELEASE, "ours"), "Logistic regression": ("Logistic regression", "classical"),
         "Random forest": ("Random forest", "classical"), "SVM (RBF)": ("SVM (RBF)", "classical"),
         "MLP": ("MLP (2 hidden layers)", "classical"), "Transformer": ("Transformer encoder", "deep"),
         "Weekday rule": ("Weekday routine rule", "baseline"), "Always recommend": ("Always recommend", "baseline"),
         RANDOM: (RANDOM, "baseline")}
TIMING = {OURS: (RELEASE, "ours"), "Logistic regression": ("Logistic regression", "classical"),
          "Random forest": ("Random forest", "classical"), "1D-CNN": ("1D-CNN", "deep"), "GRU": ("GRU", "deep"),
          "Transformer": ("Transformer encoder", "deep"), "Weekday rule": ("Weekday same-hour rule", "baseline"),
          BUSIEST: (BUSIEST, "baseline"), RANDOM: (RANDOM, "baseline")}   # timing "Weekday rule" = weekday same-hour rule
COUNTS = ["days", "workouts", "tp", "fp", "tn", "fn", "timed", "wd_hit"]


def counts(y, gate, hit):
    pos = y == 1
    return np.array([len(y), pos.sum(), (pos & gate).sum(), (~pos & gate).sum(), (~pos & ~gate).sum(),
                     (pos & ~gate).sum(), (pos & gate & hit).sum(), (pos & hit).sum()], float)


def rates(c):
    """c: (..., 8) counts -> pooled daily F1, conditional window hit, workout-day window hit."""
    c = np.moveaxis(np.asarray(c, float), -1, 0)
    days, w, tp, fp, tn, fn, timed, wd = c
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(f1=2 * tp / (2 * tp + fp + fn), conditional_window=timed / tp, workout_day_window=wd / w)


def busiest(grid):
    return grid[:, 0].sum(axis=1).astype(float) + 1e-6   # as diagnose.hourly_analysis(): person's own 56-day counts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((HERE / "frozen.json").read_text())
    assert {"routine": sha256(ROUTINE), "sensors": sha256(SENSORS)} == frozen["input_hashes"]
    for name, digest in frozen["model_file_sha256"].items():
        assert sha256(CACHE / "models" / name) == digest, f"{name} changed after freezing"
    meta, a, _ = load(ROUTINE, SENSORS, CACHE)
    models = CACHE / "models"
    stored = json.loads((HERE.parent / "final_next_day_workout" / "metrics.json").read_text())["selection"]
    cut0 = stored["daily_history"]["cutoff"]
    vres = pd.read_csv(RES / "validation_results.csv")
    vget = lambda stage, model, col: float(vres.loc[(vres.stage == stage) & (vres.model == model), col].iloc[0])

    # ------------------------------------------------------------ validation split (selection data)
    va = (meta.split.eq("threshold") & meta.label.notna()).to_numpy()
    y, T = meta.label.to_numpy()[va], np.asarray(a["truth"])[va]
    daily, hourly, grid = np.asarray(a["daily"])[va], np.asarray(a["hourly"])[va], np.asarray(a["grid"])[va]
    people = meta.user_id.to_numpy()[va]
    who = np.random.default_rng(SEED).permutation(np.unique(people))   # anonymous order, never saved
    ref = joblib.load(models / "reference_hourly.joblib")
    release = joblib.load(models / "release_daily.joblib")
    release_p = release.predict_proba(daily)[:, 1]
    hit, exact = timing(hourly_scores(ref, hourly), T)
    ours_gate = release_p >= cut0
    assert abs(choose_cut(y, release_p, hit) - cut0) < 1e-12
    assert abs(evaluate(y, release_p, ours_gate, hit, exact)["f1"] - 0.704399) < 1e-6

    def per_person(gate, h):
        return np.stack([counts(y[people == p], gate[people == p], h[people == p]) for p in who])

    cube, summary = {}, []   # cube[(stage, model)] = (people, 8) counts
    for show, (name, fam) in DAILY.items():
        if name == "Transformer encoder":   # sequence daily head: 3 seeds, frozen per-seed daily cutoffs
            info, gates, f1s = frozen["sequence"][name], [], []
            for seed in info["seeds"]:
                net = SEQUENCE[name](info["config"]["width"])
                net.load_state_dict(torch.load(models / f"seq_{slug(name)}_{info['config_index']}_{seed}.pt"))
                gates.append(seq_predict(net, grid)[0] >= info["cutoffs"][str(seed)]["daily"])
                f1s.append(evaluate(y, None, gates[-1], hit, exact)["f1"])
            assert abs(np.mean(f1s) - vget("daily", name, "f1")) < 1e-9, show
            cube[("daily", show)] = np.mean([per_person(g, hit) for g in gates], axis=0)
            summary.append(dict(stage="daily", model=show, family=fam, val_f1=float(np.mean(f1s)),
                                same_call_as_ours=float(np.mean([np.mean(g == ours_gate) for g in gates]))))
            continue
        if name == RANDOM:
            p = np.random.default_rng(SEED).random(len(y))
            random_daily_cut = choose_cut(y, p, hit)
            gate = p >= random_daily_cut
        elif name == RELEASE:
            gate = ours_gate
        else:
            p = (np.ones(len(y)) if name == "Always recommend" else daily[:, DAY_FEATURES.index("rate_weekday")]
                 if name == "Weekday routine rule" else joblib.load(models / f"daily_{slug(name)}.joblib").predict_proba(daily)[:, 1])
            gate = p >= frozen["daily"][name]["cutoff"]
        f1 = evaluate(y, None, gate, hit, exact)["f1"]
        if name != RANDOM:
            assert abs(f1 - vget("daily", name, "f1")) < 1e-9, show
        cube[("daily", show)] = per_person(gate, hit)
        summary.append(dict(stage="daily", model=show, family=fam, val_f1=f1, same_call_as_ours=float(np.mean(gate == ours_gate))))

    hits_by_model = {}
    for show, (name, fam) in TIMING.items():
        if name == RELEASE:
            runs = [(ours_gate, hit)]
        elif name in frozen["sequence"]:
            info, runs = frozen["sequence"][name], []
            for seed in info["seeds"]:
                net = SEQUENCE[name](info["config"]["width"])
                net.load_state_dict(torch.load(models / f"seq_{slug(name)}_{info['config_index']}_{seed}.pt"))
                h, _ = timing(seq_predict(net, grid)[1], T)
                runs.append((release_p >= info["cutoffs"][str(seed)]["hourly"], h))
        else:
            s = (np.random.default_rng(SEED).random((len(y), 24)) if name == RANDOM else busiest(grid) if name == BUSIEST else hourly[:, :, HOUR_FEATURES.index("weekday_same_rate")]
                 if name == "Weekday same-hour rule" else hourly_scores(joblib.load(models / f"hourly_{slug(name)}.joblib"), hourly))
            h, _ = timing(s, T)
            cut = choose_cut(y, release_p, h) if name in (BUSIEST, RANDOM) else frozen["hourly"][name]["gate_cutoff"]
            if name == RANDOM:
                random_timing_cut = cut
            if name == BUSIEST:
                busiest_cut = cut
                assert round(100 * h[y == 1].mean(), 1) == 64.0   # published in hourly_analysis.md
            runs = [(release_p >= cut, h)]
            hits_by_model[show] = h
        per_run = [per_person(g, h) for g, h in runs]
        c = np.mean(per_run, axis=0)   # sequence models: mean of 3 seeds' counts (as posthoc.py)
        r = rates(c.sum(axis=0))
        if name not in (BUSIEST, RANDOM):   # validation_results.csv averages the seeds' rates
            saved = np.mean([rates(x.sum(axis=0))["conditional_window"] for x in per_run])
            assert abs(saved - vget("hourly", name, "conditional_window")) < 1e-9, show
        cube[("timing", show)] = c
        summary.append(dict(stage="timing", model=show, family=fam, val_conditional_window=r["conditional_window"],
                            val_workout_day_window=r["workout_day_window"]))
    rf_same = int(np.sum(hits_by_model["Random forest"] != hit))
    print(f"RF vs ours timing: per-day hit differs on {rf_same} validation days (equal pooled value is a coincidence)")

    # per-participant validation metrics (anonymous, shuffled, no day counts)
    rows = []
    for (stage, show), c in cube.items():
        ok = (c[:, 0] >= MIN_DAYS) & (c[:, 1] >= MIN_WORKOUTS)
        r = rates(c[ok])
        metric = "f1" if stage == "daily" else "conditional_window"
        v = np.where(c[ok, 2] >= MIN_WORKOUTS, r[metric], np.nan) if stage == "timing" else r[metric]
        rows += [dict(stage=stage, model=show, metric=metric, value=x) for x in v]
    pd.DataFrame(rows).to_csv(OUT / "val_people.csv", index=False)

    # paired participant bootstrap on validation (same resampled people for every model)
    draw = np.random.default_rng(SEED).integers(len(who), size=(10000, len(who)))
    boot = []
    for stage, metric in [("daily", "f1"), ("timing", "conditional_window"), ("timing", "workout_day_window")]:
        base, base_obs = rates(cube[(stage, OURS)][draw].sum(axis=1))[metric], rates(cube[(stage, OURS)].sum(axis=0))[metric]
        for (st, show), c in cube.items():
            if st != stage or show == OURS:
                continue
            d = rates(c[draw].sum(axis=1))[metric] - base
            boot.append(dict(stage=stage, model=show, metric=metric, observed=rates(c.sum(axis=0))[metric],
                             diff=rates(c.sum(axis=0))[metric] - base_obs, ci_low=np.nanquantile(d, .025),
                             ci_high=np.nanquantile(d, .975), n_people=len(who)))
    pd.DataFrame(boot).to_csv(OUT / "val_bootstrap.csv", index=False)

    # ------------------------------------------------------------ CV folds (saved) + busiest rule (rebuilt)
    folds = pd.read_csv(RES / "cv_folds.csv")
    blocks = pd.read_csv(RES / "cv_blocks.csv")
    start = dict(zip(blocks.fold, blocks.test_block.str[:10]))
    cv = []
    for stage, table, cols in [("daily", DAILY, ["f1"]), ("timing", TIMING, ["conditional_window", "workout_day_window"])]:
        src = "daily" if stage == "daily" else "hourly"
        for show, (name, fam) in table.items():
            if name in (BUSIEST, RANDOM):
                continue
            part = folds[(folds.stage == src) & (folds.model == name)].sort_values("fold")
            assert list(part.fold) == [1, 2, 3, 4, 5], (stage, name)
            for _, r in part.iterrows():
                cv.append(dict(stage=stage, model=show, family=fam, fold=int(r.fold), test_start=start[r.fold],
                               **{c: r[c] for c in cols}))
    rows_all = read_inputs(ROUTINE, SENSORS)
    b = Study.blocks(SimpleNamespace(meta=meta))
    assert [str(x.date()) for x in b] == frozen["cv_block_starts"]
    D, H, G = np.asarray(a["daily"]), a["hourly"], np.asarray(a["grid"])
    same_hour = HOUR_FEATURES.index("weekday_same_rate")
    for k in range(1, 6):
        yk, Tk = fold_labels(rows_all, meta, (b[k - 1], b[k]), through=b[k + 1])
        d = meta.date
        fit = (d < b[k - 1]).to_numpy() & np.isfinite(yk)
        hold = ((d >= b[k - 1]) & (d < b[k])).to_numpy() & np.isfinite(yk)
        test = ((d >= b[k]) & (d < b[k + 1])).to_numpy() & np.isfinite(yk)
        gate_model = hgb(**RELEASE_DAILY).fit(D[fit], yk[fit])
        ph, pt = gate_model.predict_proba(D[hold])[:, 1], gate_model.predict_proba(D[test])[:, 1]
        hy, ty = yk[hold], yk[test]
        rng = np.random.default_rng(SEED + k)
        rand_h, rand_t = rng.random((hold.sum(), 24)), rng.random((test.sum(), 24))
        rand_ph, rand_pt = rng.random(hold.sum()), rng.random(test.sum())
        hours = (d < b[k - 1]).to_numpy()[:, None] & np.isfinite(Tk)
        ref_k = hgb(**RELEASE_HOURLY).fit(np.asarray(H)[hours], Tk[hours])
        (hh, _), (th, te) = timing(hourly_scores(ref_k, np.asarray(H[hold])), Tk[hold]), timing(hourly_scores(ref_k, np.asarray(H[test])), Tk[test])
        for name, p_h, p_t in [("Weekday routine rule", D[hold, DAY_FEATURES.index("rate_weekday")], D[test, DAY_FEATURES.index("rate_weekday")]),
                               (RANDOM, rand_ph, rand_pt)]:
            f1 = evaluate(ty, None, p_t >= choose_cut(hy, p_h, hh), th, te)["f1"]
            if name == RANDOM:
                cv.append(dict(stage="daily", model=RANDOM, family="baseline", fold=k, test_start=start[k], f1=f1))
            else:   # proves the daily-cutoff rebuild matches develop.cv()
                assert abs(folds[(folds.stage == "daily") & (folds.model == name) & (folds.fold == k)].f1.iloc[0] - f1) < 1e-12
        for name, score_fn in [(RANDOM, lambda m: rand_h if m is hold else rand_t),("Weekday same-hour rule", lambda m: np.asarray(H[m][:, :, same_hour])),
                               (BUSIEST, lambda m: busiest(G[m]))]:
            (h1, _), (h2, e2) = timing(score_fn(hold), Tk[hold]), timing(score_fn(test), Tk[test])
            r = evaluate(ty, pt, pt >= choose_cut(hy, ph, h1), h2, e2)
            wd = float(h2[ty == 1].mean())
            if name in (BUSIEST, RANDOM):
                cv.append(dict(stage="timing", model=name, family="baseline", fold=k, test_start=start[k],
                               conditional_window=r["conditional_window"], workout_day_window=wd))
            else:   # proves the fold rebuild matches develop.cv()
                saved = folds[(folds.stage == "hourly") & (folds.model == name) & (folds.fold == k)].iloc[0]
                assert abs(saved.conditional_window - r["conditional_window"]) < 1e-12 and abs(saved.workout_day_window - wd) < 1e-12
        print("CV fold", k, "rebuilt and checked", flush=True)
    pd.DataFrame(cv).to_csv(OUT / "cv_scores.csv", index=False)

    # ------------------------------------------------------------ 2022 post-hoc (copied; busiest rule computed with its validation cutoff)
    ph = pd.read_csv(RES / "posthoc_results.csv")
    sc = (meta.split.eq("score") & meta.label.notna()).to_numpy()
    ys, Ts = meta.label.to_numpy()[sc], np.asarray(a["truth"])[sc]
    ps = release.predict_proba(D[sc])[:, 1]
    hs, es = timing(busiest(G[sc]), Ts)
    rb = evaluate(ys, ps, ps >= busiest_cut, hs, es)
    rng = np.random.default_rng(SEED + 100)
    hr, er = timing(rng.random((len(ys), 24)), Ts)
    rr = evaluate(ys, ps, ps >= random_timing_cut, hr, er)
    rd = evaluate(ys, None, rng.random(len(ys)) >= random_daily_cut, hs, es)
    post = []
    for stage, table in [("daily", DAILY), ("timing", TIMING)]:
        for show, (name, fam) in table.items():
            if name == BUSIEST:
                post.append(dict(stage=stage, model=show, conditional_window=rb["conditional_window"],
                                 workout_day_window=float(hs[ys == 1].mean())))
                continue
            if name == RANDOM:
                post.append(dict(stage=stage, model=show, f1=rd["f1"]) if stage == "daily" else
                            dict(stage=stage, model=show, conditional_window=rr["conditional_window"],
                                 workout_day_window=float(hr[ys == 1].mean())))
                continue
            r = ph[(ph.stage == ("daily" if stage == "daily" else "hourly")) & (ph.model == name)].iloc[0]
            post.append(dict(stage=stage, model=show, f1=r.f1) if stage == "daily" else
                        dict(stage=stage, model=show, conditional_window=r.conditional_window, workout_day_window=r.workout_day_window))
    pd.DataFrame(post).to_csv(OUT / "posthoc_2022.csv", index=False)

    # ------------------------------------------------------------ cost: train seconds and size
    tr = meta.split.eq("train").to_numpy()
    dtr = tr & meta.label.notna().to_numpy()
    yall, Tall = meta.label.to_numpy(), np.asarray(a["truth"])
    t = time.time(); m1 = hgb(**RELEASE_DAILY).fit(D[dtr], yall[dtr]); t1 = time.time() - t
    mask = tr[:, None] & np.isfinite(Tall)
    t = time.time(); m2 = hgb(**RELEASE_HOURLY).fit(np.asarray(H)[mask], Tall[mask]); t2 = time.time() - t
    assert size(m1) == size(release) and size(m2) == size(ref)   # the timed refit is the frozen model
    cost = []
    for stage, table in [("daily", DAILY), ("timing", TIMING)]:
        for show, (name, fam) in table.items():
            if name == RELEASE:
                sec, sz = (t1, size(release)) if stage == "daily" else (t2, size(ref))
            elif fam == "baseline":
                sec, sz = 0.0, "rule"
            else:
                st = "daily" if stage == "daily" else "hourly"
                sec, sz = vget(st, name, "train_seconds"), vres.loc[(vres.stage == st) & (vres.model == name), "size"].iloc[0]
            cost.append(dict(stage=stage, model=show, train_seconds=sec, size=sz))
    pd.DataFrame(cost).to_csv(OUT / "cost.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "val_summary.csv", index=False)
    print("Wrote", OUT)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with threadpool_limits(limits=6):
        main()
