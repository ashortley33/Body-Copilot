"""Compute the Section 3 Pearson correlations from labeled training person-days."""
import argparse
from pathlib import Path

import pandas as pd

from forecast import DAY_FEATURES, read_inputs
from train import FIRST_VALID, make_table


def correlations(routine, sensors):
    rows = read_inputs(routine, sensors, before=FIRST_VALID)
    columns = ["count_7", "rate_7", "lag1"]
    indices = [DAY_FEATURES.index(column) for column in columns]
    samples = []
    for _, history in rows.groupby("user_id", sort=False):
        meta, daily, _, _ = make_table(history)
        frame = pd.DataFrame(daily[:, indices], columns=columns)
        frame["workout"] = meta["label"]
        samples.append(frame)
    data = pd.concat(samples, ignore_index=True).dropna(subset=["workout"])
    # Pearson correlations use all observed pairs for each feature independently.
    return pd.DataFrame({
        "paired_training_days": data[columns].count(),
        "pearson_r": data[columns].corrwith(data["workout"]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routine", type=Path)
    parser.add_argument("sensors", type=Path)
    args = parser.parse_args()
    print(correlations(args.routine, args.sensors).to_string(float_format="{:.6f}".format))
