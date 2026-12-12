"""Shared preprocessing and prediction for the next-day Body Copilot forecast."""
import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

KEYS = ["user_id", "date", "hour"]
LABEL = "recorded_workout_hour"
SENSORS = ["heart_rate_bpm", "watch_steps_as_stored", "watch_active_energy_as_stored"]
SENSOR_FEATURES = [f"{channel}_{suffix}" for channel in ["steps", "energy"]
                   for suffix in ["yesterday", "observed_hours", "prior28_mean", "relative_to_mean"]]
DAY_FEATURES = ["weekday", "lag1", "lag2", "lag3", "lag7"] + [
    f"{name}_{days}" for days in [7, 28, 56, "weekday"] for name in ["count", "rate"]]
HOUR_FEATURES = ([f"yesterday_h{h}" for h in range(24)] + [f"yesterday_known_h{h}" for h in range(24)]
                 + [f"hour_{h}" for h in range(24)] + [f"weekday_{d}" for d in range(7)]
                 + [f"{period}_{kind}_{stat}" for period in ["7d", "28d", "weekday"]
                    for kind in (["same", "nearby"] if period == "weekday" else ["same", "nearby", "all"])
                    for stat in ["count", "rate"]] + ["lag7", "lag7_known"])


def read_inputs(routine, sensors, user=None, before=None):
    db = duckdb.connect()
    def read(path, columns):
        table = db.read_parquet(str(path)).project(", ".join(KEYS + columns))
        if user is not None:
            table = table.filter(duckdb.ColumnExpression("user_id") == duckdb.ConstantExpression(str(user)))
        if before is not None:
            table = table.filter(duckdb.ColumnExpression("date") < duckdb.ConstantExpression(pd.Timestamp(before).to_pydatetime()))
        return table.df()
    try:
        r = read(routine, [LABEL, "split"])
        s = read(sensors, SENSORS)
    finally:
        db.close()
    frame = r.merge(s, on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not frame.pop("_merge").eq("both").all():
        raise ValueError("Routine and sensor keys must match exactly.")
    if frame.empty and before is None:
        raise ValueError("Input data is empty.")
    if frame[KEYS].isna().any().any() or not frame.hour.isin(range(24)).all():
        raise ValueError("Invalid date, participant or hour.")
    if not frame[LABEL].dropna().isin([0, 1]).all():
        raise ValueError("Workout labels must be 0, 1 or missing.")
    if not np.array_equal(frame.date, frame.date.dt.normalize()):
        raise ValueError("Expected calendar dates at midnight.")
    if not frame.groupby(KEYS[:2]).size().eq(24).all():
        raise ValueError("Expected 24 unique hours per stored day.")
    if np.isinf(frame[SENSORS].to_numpy()).any():
        raise ValueError("Infinite sensor readings.")
    return frame.sort_values(KEYS).reset_index(drop=True)


def person_calendar(rows, through=None):
    first, last = (through, through) if rows.empty else (rows.date.min(), rows.date.max())
    dates = pd.date_range(first - pd.Timedelta(days=56), max(last, through) if through is not None else last)
    slots = dates.get_indexer(rows.date.drop_duplicates())
    n = len(dates)
    raw = np.full((n, 24), np.nan, np.float32)
    raw[slots] = rows[LABEL].to_numpy(dtype=np.float32, na_value=np.nan).reshape(-1, 24)
    values = np.full((n, 24, 3), np.nan, np.float32)
    values[slots] = rows[SENSORS].to_numpy(dtype=np.float32, na_value=np.nan).reshape(-1, 24, 3)
    worn = np.isfinite(values).any(axis=2)
    positive = (raw == 1).any(axis=1)
    observed_rest = (~positive) & np.isfinite(raw).all(axis=1)
    possible_rest = (~positive) & (~observed_rest) & (worn.sum(axis=1) >= 12)
    positions = np.arange(n)
    first_workout = np.flatnonzero(positive)
    after_first = positions >= (first_workout[0] if len(first_workout) else n)
    next_workout = np.minimum.accumulate(np.where(positive, positions, n)[::-1])[::-1]
    # An inferred label is available only after a subsequent workout closes the logging interval.
    confirmed = np.where(possible_rest & after_first, next_workout, n)
    base_day = np.where(positive, 1., np.where(observed_rest, 0., np.nan))
    return dates, slots, raw, values, worn, confirmed, base_day


def features(calendar, targets):
    dates, _, raw, values, worn, confirmed, base_day = calendar
    prev = targets[:, None] - np.arange(1, 57)
    inferred = confirmed[prev] < targets[:, None]
    days = np.where(inferred, 0., base_day[prev])
    history = np.where(inferred[:, :, None] & worn[prev] & ~np.isfinite(raw[prev]), 0., raw[prev])
    weekday = dates[targets].dayofweek.to_numpy()
    daily = [weekday, *[days[:, k-1] for k in [1, 2, 3, 7]]]
    for a in [days[:, :7], days[:, :28], days, days[:, 6::7]]:
        count = np.isfinite(a).sum(axis=1)
        daily.extend([count, (np.nansum(a, axis=1) + 1) / (count + 2)])
    # Daily sums stay in the units stored by the source. A missing day stays missing.
    sv = values[prev[:, :29], :, 1:]
    obs = np.isfinite(sv).sum(axis=2)
    total = np.where(obs > 0, np.nansum(sv, axis=2, dtype=np.float64), np.nan)
    sensor = []
    for channel in range(2):
        yesterday = total[:, 0, channel]
        baseline = total[:, 1:29, channel]
        count = np.isfinite(baseline).sum(axis=1)
        mean = np.nansum(baseline, axis=1) / np.where(count, count, np.nan)
        sensor.extend([yesterday, obs[:, 0, channel], mean, yesterday / np.where(mean > 0, mean, np.nan)])
    sensor = np.column_stack(sensor).astype("float32")
    size = len(targets)
    hourly = np.empty((size, 24, len(HOUR_FEATURES) + len(SENSOR_FEATURES)), dtype="float32")
    yesterday = history[:, 0]
    hourly[:, :, :24] = np.nan_to_num(yesterday)[:, None, :]
    hourly[:, :, 24:48] = np.isfinite(yesterday)[:, None, :]
    hourly[:, :, 48:72] = np.eye(24)
    hourly[:, :, 72:79] = np.eye(7)[weekday, None, :]
    j = 79
    for idx, block in enumerate([history[:, :7], history[:, :28], history[:, 6::7]]):
        p = (block == 1).sum(axis=1)
        n = np.isfinite(block).sum(axis=1)
        def neighbors(x):
            padded = np.pad(x, ((0, 0), (1, 1)))
            return padded[:, :-2] + x + padded[:, 2:]
        pairs = [(p, n), (neighbors(p), neighbors(n))]
        if idx < 2:
            pairs.append((p.sum(axis=1, keepdims=True), n.sum(axis=1, keepdims=True)))
        for hits, count in pairs:
            hourly[:, :, j] = count
            hourly[:, :, j+1] = (hits + .25) / (count + 5)
            j += 2
    hourly[:, :, j] = np.nan_to_num(history[:, 6])
    hourly[:, :, j+1] = np.isfinite(history[:, 6])
    assert j+2 == len(HOUR_FEATURES)
    hourly[:, :, j+2:] = sensor[:, None, :]
    return np.column_stack([*daily, sensor]).astype("float32"), hourly


def select_window(scores):
    start = sliding_window_view(scores, 3, axis=1).sum(axis=2).argmax(axis=1)
    window = start[:, None] + np.arange(3)
    hour = start + np.take_along_axis(scores, window, axis=1).argmax(axis=1)
    return start, hour


def predict(bundle, rows, target):
    target = pd.Timestamp(target).normalize()
    if rows.user_id.nunique() > 1 or (rows.date >= target).any():
        raise ValueError("Pass one person's history strictly before the forecast date.")
    cal = person_calendar(rows, target)
    daily, hourly = features(cal, np.array([len(cal[0])-1]))
    day_p = float(bundle["daily"].predict_proba(daily[:, :bundle["daily"].n_features_in_])[0, 1])
    yes = day_p >= bundle["cutoff"]
    result = dict(date=str(target.date()), history_days=int(rows.date.nunique()), workout_probability=day_p, recommend=yes,
                  window_start=None, window_end_exclusive=None, recommended_hour=None)
    if yes:
        model = bundle["hourly"]
        prob = model.predict_proba(hourly[0, :, :model.n_features_in_])[:, 1][None, :]
        start, hour = select_window(prob)
        result.update(window_start=int(start[0]), window_end_exclusive=int(start[0])+3,
                      recommended_hour=int(hour[0]))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ["routine", "sensors", "user", "date"]:
        cli.add_argument(arg)
    cli.add_argument("--bundle", type=Path, default=Path(__file__).with_name("model.joblib"))
    args = cli.parse_args()
    rows = read_inputs(args.routine, args.sensors, args.user, args.date)
    print(json.dumps(predict(joblib.load(args.bundle), rows, args.date), indent=2))
