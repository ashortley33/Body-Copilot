"""POST-HOC, already-viewed score period (2022-01-06 to 2022-09-11).

Reads only frozen.json and the models it hashes; nothing here can change a model choice,
configuration or cutoff. Results are labeled post-hoc because this period was already used
when the release was compared to its predecessor."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import figures
from common import DAY_FEATURES, HERE, HOUR_FEATURES, SEED, load, select_window, sha256, timing
from develop import MIN_DAYS, MIN_WORKOUTS, RELEASE, evaluate, hour_quality, hourly_scores, show, slug
from models import SEQUENCE, seq_predict

COUNTS = ["days", "workouts", "tp", "fp", "tn", "fn", "timed"]


def counts(y, gate, hit):
    pos = y == 1
    return dict(days=len(y), workouts=int(pos.sum()), tp=int((pos & gate).sum()), fp=int((~pos & gate).sum()),
                tn=int((~pos & ~gate).sum()), fn=int((pos & ~gate).sum()), timed=int((pos & gate & hit).sum()))


def rates(c):
    c = {k: np.asarray(v, float) for k, v in c.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(f1=2 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]),
                    timed_reminder_f1=2 * c["timed"] / (c["tp"] + c["fp"] + c["workouts"]),
                    conditional_window=c["timed"] / c["tp"],
                    all_workout_coverage=c["timed"] / c["workouts"])


def main(routine, sensors, cache, out, period="score"):
    frozen = json.loads((out.parent / "frozen.json").read_text())
    key = {"routine": sha256(routine), "sensors": sha256(sensors)}
    assert key == frozen["input_hashes"], "inputs differ from the frozen development run"
    for name, digest in frozen["model_file_sha256"].items():
        assert sha256(cache / "models" / name) == digest, f"{name} changed after freezing"
    meta, a, _ = load(routine, sensors, cache)
    te = (meta.split.eq(period) & meta.label.notna()).to_numpy()
    y, T = meta.label.to_numpy()[te], np.asarray(a["truth"])[te]
    daily, hourly, grid = np.asarray(a["daily"])[te], np.asarray(a["hourly"])[te], np.asarray(a["grid"])[te]
    people = meta.user_id[te].to_numpy()
    order = np.random.default_rng(SEED).permutation(np.unique(people))  # seeded shuffle, mapping never saved
    person = pd.Series(people).map({p: f"Person {i + 1}" for i, p in enumerate(order)}).to_numpy()
    models = cache / "models"

    ref = joblib.load(models / "reference_hourly.joblib")
    ref_scores = hourly_scores(ref, hourly)
    hit, exact = timing(ref_scores, T)
    release = joblib.load(models / "release_daily.joblib")
    release_p = release.predict_proba(daily)[:, 1]
    stored = json.loads((HERE.parent / "final_next_day_workout" / "metrics.json").read_text())
    weekday_p = daily[:, DAY_FEATURES.index("rate_weekday")]
    # As train.py's habit(): window chosen on the float32 feature itself (timing() sums in float64,
    # which can break near-ties differently).
    start, hour = select_window(hourly[:, :, HOUR_FEATURES.index("weekday_same_rate")])
    weekday_h = (np.take_along_axis(T, start[:, None] + np.arange(3), axis=1) == 1).any(axis=1)
    weekday_e = T[np.arange(len(T)), hour] == 1
    checks = [(stored["test"], release_p >= stored["cutoff"], hit, exact),
              (stored["weekday_baseline"], weekday_p >= stored["weekday_cutoff"], weekday_h, weekday_e),
              (stored["always_recommend"], np.ones(len(y), bool), hit, exact)]
    for want, gate, h, e in checks:
        r = evaluate(y, None, gate, h, e)
        if period == "score":  # the release metrics describe the score period only
            assert all(r[k] == want[k] for k in ["tp", "fp", "tn", "fn", "timed"]), (r, want)
    print("Parity", "OK" if period == "score" else "skipped (dry run)", "for release, weekday and always rows", flush=True)

    rows, per_person, decisions = [], [], []  # decisions: (stage, model, gate, hit) for bootstrap

    def record(stage, model, p, gate, h, e, extra=None, seed=None):
        rows.append(dict(stage=stage, model=model, seed=seed, **evaluate(y, p, gate, h, e), **(extra or {})))
        decisions.append((stage, model, seed, gate, h))

    gate = release_p >= stored["cutoff"]
    record("daily", RELEASE, release_p, gate, hit, exact)
    record("hourly", RELEASE, release_p, gate, hit, exact,
           dict(workout_day_window=float(hit[y == 1].mean()), **hour_quality(ref_scores, T)))
    record("sequence (own two stages)", RELEASE, release_p, gate, hit, exact)
    record("sequence (own two stages)", "Weekday routine rule (as in train.py)", weekday_p,
           weekday_p >= stored["weekday_cutoff"], weekday_h, weekday_e)
    record("sequence (own two stages)", "Always recommend", None, np.ones(len(y), bool), hit, exact)
    for name, info in frozen["daily"].items():
        if name == "Always recommend":
            p = np.ones(len(y))
        elif name == "Weekday routine rule":
            p = daily[:, DAY_FEATURES.index("rate_weekday")]
        else:
            p = joblib.load(models / f"daily_{slug(name)}.joblib").predict_proba(daily)[:, 1]
        record("daily", name, None if name == "Always recommend" else p, p >= info["cutoff"], hit, exact,
               dict(max_f1_at_own_cutoff=evaluate(y, p, p >= info["max_f1_cutoff"], hit, exact)["f1"]))
    for name, info in frozen["hourly"].items():
        if info["baseline"]:
            s = hourly[:, :, HOUR_FEATURES.index("weekday_same_rate")]
        else:
            s = hourly_scores(joblib.load(models / f"hourly_{slug(name)}.joblib"), hourly)
        h, e = timing(s, T)
        record("hourly", name, release_p, release_p >= info["gate_cutoff"], h, e,
               dict(workout_day_window=float(h[y == 1].mean()), **hour_quality(s, T)))
    for name, info in frozen["sequence"].items():
        for seed in info["seeds"]:
            net = SEQUENCE[name](info["config"]["width"])
            net.load_state_dict(torch.load(models / f"seq_{slug(name)}_{info['config_index']}_{seed}.pt"))
            p, s = seq_predict(net, grid)
            h, e = timing(s, T)
            c = info["cutoffs"][str(seed)]
            record("sequence (own two stages)", name, p, p >= c["own"], h, e, seed=seed)
            record("daily", name, p, p >= c["daily"], hit, exact,
                   dict(max_f1_at_own_cutoff=evaluate(y, p, p >= c["max_f1"], hit, exact)["f1"]), seed=seed)
            record("hourly", name, release_p, release_p >= c["hourly"], h, e,
                   dict(workout_day_window=float(h[y == 1].mean()), **hour_quality(s, T)), seed=seed)

    frame = show(pd.DataFrame(rows))
    num = frame.select_dtypes("number").columns.drop("seed")
    summary = frame.groupby(["stage", "model"], sort=False)[num].mean()
    spread = frame.groupby(["stage", "model"], sort=False)[num].std(ddof=0).add_suffix("_seed_std")
    spread[frame.groupby(["stage", "model"], sort=False).size() < 2] = np.nan  # seed spread only for sequence models
    summary = summary.join(spread).reset_index()
    summary.insert(0, "period", "POST-HOC already-viewed score period 2022-01-06..2022-09-11" if period == "score"
                   else "DRY RUN on the validation split (plumbing check only)")
    summary.to_csv(out / "posthoc_results.csv", index=False)

    # Per-participant counts; sequence models average their three seeds' counts.
    table = []
    for stage, model, seed, gate, h in decisions:
        for who in np.unique(person):
            m = person == who
            table.append(dict(stage=stage, model=model, seed=seed, person=who, **counts(y[m], gate[m], h[m])))
    table = show(pd.DataFrame(table)).groupby(["stage", "model", "person"], sort=False)[COUNTS].mean().reset_index()
    ok = (table.days >= MIN_DAYS) & (table.workouts >= MIN_WORKOUTS)
    people_rates = pd.concat([table.loc[ok, ["stage", "model", "person"]].reset_index(drop=True),
                              pd.DataFrame(rates(table.loc[ok, COUNTS]))], axis=1)
    # A window hit rate from one or two flagged days is 0 or 1 by construction.
    people_rates.loc[(table.loc[ok, "tp"] < MIN_WORKOUTS).to_numpy(), "conditional_window"] = np.nan
    people_rates.to_csv(out / "posthoc_people.csv", index=False)  # no day counts: they fingerprint people

    # Paired participant bootstrap: identical resampled participants for every model.
    who = np.unique(person)
    draw = np.random.default_rng(SEED).integers(len(who), size=(10000, len(who)))
    boot = []
    for stage in ["daily", "hourly", "sequence (own two stages)"]:
        part = table[table.stage == stage]
        cube = {m: g.set_index("person").loc[who, COUNTS].to_numpy() for m, g in part.groupby("model", sort=False)}
        base = rates(dict(zip(COUNTS, cube[RELEASE][draw].sum(axis=1).T)))
        base_obs = rates(dict(zip(COUNTS, cube[RELEASE].sum(axis=0))))
        for model, c in cube.items():
            mine = rates(dict(zip(COUNTS, c[draw].sum(axis=1).T)))
            obs = rates(dict(zip(COUNTS, c.sum(axis=0))))
            for metric in ["f1", "timed_reminder_f1", "conditional_window", "all_workout_coverage"]:
                d = mine[metric] - base[metric]
                boot.append(dict(stage=stage, model=model, metric=metric,
                                 observed=float(obs[metric]), observed_diff=float(obs[metric] - base_obs[metric]),
                                 value_ci_low=np.nanquantile(mine[metric], .025), value_ci_high=np.nanquantile(mine[metric], .975),
                                 mean_diff=np.nanmean(d), ci_low=np.nanquantile(d, .025), ci_high=np.nanquantile(d, .975),
                                 share_better=float(np.mean(d > 0)), share_worse=float(np.mean(d < 0))))
    boot = pd.DataFrame(boot)
    boot.insert(0, "period", "POST-HOC already-viewed score period")
    boot.to_csv(out / "posthoc_bootstrap.csv", index=False)
    figures.posthoc(out, people_rates, boot[boot.model != RELEASE])
    print(summary[["stage", "model", "f1", "timed_reminder_f1", "conditional_window", "average_precision"]].to_string(), flush=True)
    print("N participants with per-person metrics:", people_rates.person.nunique(), "of", len(who))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routine", type=Path)
    cli.add_argument("sensors", type=Path)
    cli.add_argument("--cache", type=Path, default=HERE.parents[1] / "data" / "model_comparison_cache")
    cli.add_argument("--out", type=Path, default=HERE / "results")
    cli.add_argument("--period", choices=["score", "threshold"], default="score",
                     help="threshold = dry run on the already-used validation split")
    args = cli.parse_args()
    with threadpool_limits(limits=6):
        main(args.routine, args.sensors, args.cache, args.out, args.period)
