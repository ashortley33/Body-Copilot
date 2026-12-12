"""Reproduce the participant result in Section 5.4 with the final model.

After running train.py, use its saved bundle:
python participant_audit.py ROUTINE.parquet SENSORS.parquet --bundle retrained/model.joblib
The matching dataset user_id and test counts are printed locally.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast import read_inputs
from train import make_table, window_truth


def participant_counts(rows, bundle):
    counts = []
    for user_id, history in rows.groupby("user_id", sort=False):
        if not history["split"].eq("score").any():
            continue
        meta, daily, hourly, truth = make_table(history)
        test = (meta["split"].eq("score") & meta["label"].notna()).to_numpy()
        if not test.any():
            continue

        workout = meta.loc[test, "label"].to_numpy() == 1
        model = bundle["daily"]
        probability = model.predict_proba(daily[test, :model.n_features_in_])[:, 1]
        flagged_workout = workout & (probability >= bundle["cutoff"])
        window_hit, hour_hit, _, _ = window_truth(bundle["hourly"], hourly[test], truth[test])
        counts.append({
            "user_id": user_id,
            "labeled_test_days": int(test.sum()),
            "workout_days": int(workout.sum()),
            "flagged_workout_days": int(flagged_workout.sum()),
            "missed_workout_days": int(np.count_nonzero(workout & ~flagged_workout)),
            "window_hits": int(np.count_nonzero(flagged_workout & window_hit)),
            "hour_hits": int(np.count_nonzero(flagged_workout & hour_hit)),
        })
    return pd.DataFrame(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routine", type=Path)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    rows = read_inputs(args.routine, args.sensors)
    counts = participant_counts(rows, joblib.load(args.bundle))
    if counts.empty:
        raise SystemExit("No labeled test days found.")
    matches = counts[(counts["workout_days"] == 30) & (counts["flagged_workout_days"] == 2)]
    print(f"Checked {len(counts)} participants across {counts['labeled_test_days'].sum()} labeled test days.")
    if matches.empty:
        raise SystemExit("No participant had 2 flagged workout days out of 30.")
    print(matches.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
