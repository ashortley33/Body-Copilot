"""Synthetic regression checks for the wear rule, causal histories and the packaged predictor."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from forecast import DAY_FEATURES, LABEL, SENSORS, features, person_calendar, predict, select_window


def sample():
    dates = pd.date_range("2022-01-01", periods=7)
    rows = pd.DataFrame({"date":dates.repeat(24), "hour":np.tile(np.arange(24),len(dates)),
                         "user_id":"example",LABEL:np.nan})
    for col in SENSORS:
        rows[col] = np.nan
    for day,hours in zip(dates,[12,12,12,11,12,12,12]):
        rows.loc[(rows.date==day)&(rows.hour<hours),SENSORS[1]] = 0.
    for day in dates[[1,4]]:
        rows.loc[rows.date==day,LABEL] = 0.
        rows.loc[(rows.date==day)&(rows.hour==14),LABEL] = 1.
    return rows, dates


def check(bundle_path=None):
    if bundle_path is None:
        bundle_path = Path("retrained/model.joblib")
        legacy_path = Path(__file__).with_name("model.joblib")
        if not bundle_path.is_file() and legacy_path.is_file():
            bundle_path = legacy_path
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing model bundle at {bundle_path}. Run train.py first or pass --bundle PATH.")
    rows,dates = sample()
    cal = person_calendar(rows)
    grid,slots,_,_,_,confirmed,original = cal
    assert np.array_equal(confirmed[slots]<len(grid),[False,False,True,False,False,False,False])
    assert np.isnan(original[slots[2]])
    # On Jan 5 the later confirming workout is still in the future of the forecast.
    # On Jan 6 the Jan 3 gap has been closed by the Jan 5 workout.
    for i,lag,expected in [(4,2,np.nan),(5,3,0.)]:
        day,hour = features(cal,np.array([slots[i]]))
        v=day[0,DAY_FEATURES.index(f"lag{lag}")]
        assert (np.isnan(v) if np.isnan(expected) else v==expected)
        before = rows[rows.date<dates[i]]
        prefix = person_calendar(before,dates[i])
        dx,hx = features(prefix,np.array([len(prefix[0])-1]))
        np.testing.assert_equal(dx,day)
        np.testing.assert_equal(hx,hour)
    assert select_window(np.ones((1,24)))[0][0]==0
    bundle=joblib.load(bundle_path)
    cold=predict(bundle,rows.iloc[:0],dates[0])
    assert cold["history_days"]==0 and 0<=cold["workout_probability"]<=1
    output=predict(bundle,rows,dates[-1]+pd.Timedelta("1d"))
    if output["recommend"]:
        assert output["window_start"]<=output["recommended_hour"]<output["window_end_exclusive"]
    else:
        assert output["recommended_hour"] is None
    print("Wear-boundary, missing-day, future-record, tie-breaking and inference checks passed.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help="Model bundle produced by train.py")
    check(parser.parse_args().bundle)
