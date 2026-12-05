"""Shared harness: reuses the frozen release's labels, features, decision rule and scoring."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final_next_day_workout"))

import train as release  # noqa: E402  (main() is guarded; importing runs nothing)
from forecast import DAY_FEATURES, HOUR_FEATURES, person_calendar, read_inputs, select_window  # noqa: E402,F401
from train import FIRST_SCORE, FIRST_VALID, bootstrap, choose_cut, make_table, score, window_truth  # noqa: E402,F401

ND, NH = len(DAY_FEATURES), len(HOUR_FEATURES)  # 13 daily and 97 hourly history features
SEED = 498
LAST_DEV = pd.Timestamp("2022-01-05")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(routine, sensors, cache):
    """Release table (labels, 13 daily, 97 hourly features, hourly truth) plus the 56x24 history grid.

    Cached under `cache`, which must stay outside source control (it holds participant IDs)."""
    cache.mkdir(parents=True, exist_ok=True)
    key = {"routine": sha256(routine), "sensors": sha256(sensors)}
    stamp = cache / "key.json"
    if stamp.exists() and json.loads(stamp.read_text()) == key:
        meta = pd.read_parquet(cache / "meta.parquet")
        arrays = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in ["daily", "hourly", "truth", "grid"]}
        return meta, arrays, key
    rows = read_inputs(routine, sensors)
    print("Building release features", flush=True)
    meta, daily, hourly, truth = make_table(rows)
    grid = history_grid(rows, meta, hourly)
    meta.to_parquet(cache / "meta.parquet")
    for name, a in [("daily", daily[:, :ND]), ("hourly", hourly[:, :, :NH]), ("truth", truth), ("grid", grid)]:
        np.save(cache / f"{name}.npy", np.ascontiguousarray(a))
    stamp.write_text(json.dumps(key))
    return load(routine, sensors, cache)


def history_grid(rows, meta, hourly):
    """Past 56 days x 24 hours: workout label, observed flag, wear flag (int8, channels first).

    Uses the exact masking of forecast.features(): an inferred rest hour counts only when the
    confirming workout happened before the target date. No target-day information."""
    out = np.zeros((len(meta), 3, 56, 24), np.int8)
    offset = 0
    for _, person in rows.groupby("user_id", sort=False):
        dates, slots, raw, _, worn, confirmed, _ = person_calendar(person)
        prev = slots[:, None] - np.arange(1, 57)
        inferred = confirmed[prev] < slots[:, None]
        history = np.where(inferred[:, :, None] & worn[prev] & ~np.isfinite(raw[prev]), 0., raw[prev])
        block = slice(offset, offset + len(slots))
        out[block, 0] = history == 1
        out[block, 1] = np.isfinite(history)
        out[block, 2] = worn[prev]
        offset += len(slots)
    assert offset == len(meta)
    # Same history as the release features: yesterday's labels/flags and the lag-7 day.
    assert np.array_equal(out[:, 0, 0], hourly[:, 0, :24])
    assert np.array_equal(out[:, 1, 0], hourly[:, 0, 24:48])
    assert np.array_equal(out[:, 0, 6, 5], hourly[:, 5, NH - 2])
    return out


def fold_labels(rows, meta, bounds, through=None):
    """Release outcome rule with fold-specific adjudication ends, aligned to `meta` rows.

    bounds = (b1, b2): days before b1 are confirmed through b1, days in [b1, b2) through b2,
    days from b2 through `through` (exclusive; default: all data). Rows on or after `through`
    are dropped first, so no later workout can confirm a rest day. This calls release.outcomes()
    itself with its split constants temporarily moved, so no label logic is rewritten here.
    Days not covered come back as NaN."""
    if through is not None:
        rows = rows[rows.date < pd.Timestamp(through)]
    y_all = np.full(len(meta), np.nan)
    h_all = np.full((len(meta), 24), np.nan, np.float32)
    where = pd.MultiIndex.from_frame(meta[["user_id", "date"]])
    saved = release.FIRST_VALID, release.FIRST_SCORE
    release.FIRST_VALID, release.FIRST_SCORE = map(pd.Timestamp, bounds)
    try:
        for user, person in rows.groupby("user_id", sort=False):
            cal = person_calendar(person)
            d = pd.Series(cal[0][cal[1]])
            split = pd.Series(np.select([d < bounds[0], d < bounds[1]], ["train", "threshold"], "score"))
            y, h, _ = release.outcomes(cal, split)
            ix = where.get_indexer(pd.MultiIndex.from_arrays([np.repeat(user, len(d)), d]))
            assert (ix >= 0).all()
            y_all[ix], h_all[ix] = y, h
    finally:
        release.FIRST_VALID, release.FIRST_SCORE = saved
    return y_all, h_all


def timing(scores, truth):
    """Release window rule on any (days, 24) score matrix -> (3-hour hit, exact-hour hit)."""
    start, hour = select_window(np.asarray(scores, np.float64))
    outcome = np.take_along_axis(truth, start[:, None] + np.arange(3), axis=1)
    return (outcome == 1).any(axis=1), truth[np.arange(len(truth)), hour] == 1
