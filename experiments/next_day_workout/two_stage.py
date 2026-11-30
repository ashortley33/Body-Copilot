"""Forecast workout occurrence and, on predicted positives, a four-hour window."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from next_day import predict as predict_day

HERE = Path(__file__).resolve().parent


def best_window(probabilities):
    return sliding_window_view(probabilities, 4, axis=-1).sum(axis=-1).argmax(axis=-1)


def forecast(date, history, model_dir=HERE):
    """history maps past dates to 24 hourly values (1, 0 or null) for one person."""
    date = pd.Timestamp(date).normalize()
    dates = pd.date_range(end=date-pd.Timedelta(days=1), periods=56)
    past = np.full((56, 24), np.nan)
    daily = {}
    for key, values in history.items():
        day = pd.Timestamp(key).normalize()
        if day >= date:
            raise ValueError("All input dates must precede the forecast.")
        y = np.asarray(values, dtype=float)
        if y.shape != (24,) or not (np.isnan(y) | np.isin(y, [0, 1])).all():
            raise ValueError("Each past date needs 24 entries of 0, 1 or null.")
        if day in dates:
            past[dates.get_loc(day)] = y
            daily[str(day.date())] = 1 if (y == 1).any() else (0 if np.isfinite(y).all() else None)
    result = predict_day(model_dir/"model.joblib", str(date.date()), daily)
    result.update(window_start=None, window_end_exclusive=None)
    if result["prediction"] == "no":
        return result
    x = {}
    for h, v in enumerate(past[-1]):
        x[f"previous_day_hour_{h:02d}"] = np.nan_to_num(v)
        x[f"previous_day_known_{h:02d}"] = float(np.isfinite(v))
        x[f"target_hour_{h:02d}"] = (np.arange(24)==h).astype(float)
    for i, name in enumerate(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]):
        x[name] = float(date.dayofweek==i)
    def rate(name, p, n):
        x[name+"_rate"] = (p+.25)/(n+5)
        x[name+"_count"] = n
    for window, a in [("7d",past[-7:]), ("28d",past[-28:]), ("56d",past[::7])]:
        p = (a==1).sum(axis=0)
        n = np.isfinite(a).sum(axis=0)
        if window=="56d":
            exact,near = "same_weekday_hour_", "same_weekday_nearby_"
        else:
            exact,near = "same_hour_", "nearby_hour_"
            rate("all_hours_"+window,p.sum(),n.sum())
        rate(exact+window,p,n)
        rate(near+window,np.convolve(p,[1,1,1],"same"),np.convolve(n,[1,1,1],"same"))
    for lag in [1,7]:
        x[f"lag_{lag}d"] = np.nan_to_num(past[-lag])
        x[f"lag_{lag}d_known"] = np.isfinite(past[-lag]).astype(float)
    model=joblib.load(model_dir/"previous_day_plus_routine_context.joblib")
    rows=pd.DataFrame(x,index=range(24)).loc[:,model.feature_names_in_].astype("float32")
    start=int(best_window(model.predict_proba(rows)[:,1]))
    result.update(window_start=start,window_end_exclusive=start+4)
    return result


def evaluate(day_file,hour_file,out):
    days=pd.read_csv(day_file,parse_dates=["date"]).set_index(["user_id","date"]).sort_index()
    hourly=pd.read_parquet(hour_file)
    grid=hourly.pivot(index=["user_id","date"], columns="hour",values="p_previous_day_plus_routine_context").sort_index()
    truth=hourly.pivot(index=["user_id","date"],columns="hour",values="recorded_workout_hour").reindex_like(grid)
    if not days.index.equals(grid.index) or list(grid.columns)!=list(range(24)) or grid.isna().any().any():
        raise ValueError("Mismatched forecast keys or incomplete hourly predictions.")
    y=truth.to_numpy(float,na_value=np.nan)
    label=np.where((y==1).any(axis=1),1.,np.where(np.isfinite(y).all(axis=1),0.,np.nan))
    if not np.array_equal(label, days.label.to_numpy(),equal_nan=True):
        raise ValueError("Outcome definitions differ across models.")
    gate=days.daily_classifier_yes.eq(1).to_numpy()
    start=best_window(grid.to_numpy())
    outcome=sliding_window_view(y,4,axis=1)[np.arange(len(y)),start]
    hit=np.where((outcome==1).any(axis=1),1.,np.where(np.isfinite(outcome).all(axis=1),0.,np.nan))
    result=days[["label","daily_classifier","daily_classifier_yes"]].copy()
    result["window_start"]=pd.array(np.where(gate,start,np.nan),dtype="Int64")
    result["window_end_exclusive"]=result.window_start+4
    result["window_hit"]=np.where(gate,hit,np.nan)
    out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/"forecasts.csv")
    counts=dict(total=len(days),known=int(np.isfinite(label).sum()),correct_day=int((label==gate).sum()),
        true_positive=int((gate & (label==1)).sum()),true_negative=int((~gate & (label==0)).sum()),
        false_positive=int((gate & (label==0)).sum()),false_negative=int((~gate & (label==1)).sum()),
        workout_days=int((label==1).sum()),both_right=int((gate & (hit==1)).sum()),
        ungated_hits=int((hit==1).sum()),issued=int(gate.sum()))
    (out/"counts.json").write_text(json.dumps(counts,indent=2))
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    run=sub.add_parser("predict")
    run.add_argument("date")
    run.add_argument("history",type=Path)
    ev=sub.add_parser("evaluate")
    for k in ["daily_csv","hourly_parquet","output"]:
        ev.add_argument(k,type=Path)
    args=p.parse_args()
    if args.command=="predict":
        print(json.dumps(forecast(args.date,json.loads(args.history.read_text()))))
    else:
        evaluate(args.daily_csv,args.hourly_parquet,args.output)
