"""Fit, select on validation, freeze, then evaluate the Body Copilot two-stage model."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from forecast import (DAY_FEATURES, HOUR_FEATURES, SENSOR_FEATURES, features, person_calendar,
                      predict, read_inputs, select_window)

PARTS = ["train", "threshold", "score"]
FIRST_VALID = pd.Timestamp("2021-05-22")
FIRST_SCORE = pd.Timestamp("2022-01-06")


def outcomes(calendar, splits):
    dates, slots, raw, _, worn, confirmed, original = calendar
    # Outcome adjudication may use records through the end of this split only.
    ends = {"train":dates.searchsorted(FIRST_VALID), "threshold":dates.searchsorted(FIRST_SCORE),
            "score":len(dates)}
    inferred = confirmed[slots] < splits.map(ends).to_numpy()
    y = np.where(inferred, 0., original[slots])
    hours = np.where(inferred[:, None] & worn[slots] & ~np.isfinite(raw[slots]), 0., raw[slots])
    return y, hours, inferred


def make_table(rows):
    meta = rows.drop_duplicates(["user_id", "date"])[["user_id", "date", "split"]].reset_index(drop=True)
    expected = np.select([meta.date < FIRST_VALID, meta.date < FIRST_SCORE], PARTS[:2], default="score")
    if not np.array_equal(meta.split, expected) or meta.date.max() > pd.Timestamp("2022-09-11"):
        raise ValueError("Unexpected chronological split in source.")
    if not rows.groupby(["user_id", "date"]).split.nunique().eq(1).all():
        raise ValueError("Split changes within one date.")
    daily = np.empty((len(meta), len(DAY_FEATURES)+len(SENSOR_FEATURES)), np.float32)
    hourly = np.empty((len(meta), 24, len(HOUR_FEATURES)+len(SENSOR_FEATURES)), np.float32)
    truth = np.empty((len(meta), 24), np.float32)
    offset = 0
    metadata = []
    for _, person in rows.groupby("user_id", sort=False):
        cal = person_calendar(person)
        dates, slots, _, _, _, _, original = cal
        data = meta.iloc[offset:offset+len(slots)]
        assert np.array_equal(dates[slots], data.date)
        y, truth[offset:offset+len(slots)], inferred = outcomes(cal, data.split)
        metadata.append(pd.DataFrame({"label": y, "inferred_rest": inferred, "original": original[slots]}))
        for i in range(0, len(slots), 128):
            block = slots[i:i+128]
            ix = slice(offset+i, offset+i+len(block))
            daily[ix], hourly[ix] = features(cal, block)
        offset += len(slots)
    return pd.concat([meta, pd.concat(metadata, ignore_index=True)], axis=1), daily, hourly, truth


def fraction(a, b):
    return float(a / b) if b else None


def score(y, gate, hit, exact):
    pos = y == 1
    tp = int((pos & gate).sum())
    fp = int((~pos & gate).sum())
    tn = int((~pos & ~gate).sum())
    fn = int((pos & ~gate).sum())
    timed = int((pos & gate & hit).sum())
    return dict(days=len(y), workouts=int(pos.sum()), tp=tp, fp=fp, tn=tn, fn=fn, timed=timed,
                f1=fraction(2*tp, 2*tp+fp+fn), accuracy=fraction(tp+tn, len(y)),
                balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2, precision=fraction(tp,tp+fp),
                recall=fraction(tp,tp+fn), reminder_hit=fraction(timed,tp+fp),
                conditional_window=fraction(timed,tp), conditional_hour=fraction((gate & pos & exact).sum(),tp),
                all_workout_coverage=fraction(timed,tp+fn), overall=fraction(timed+tn,len(y)),
                timed_reminder_f1=fraction(2*timed, int(gate.sum()+pos.sum())))


def choose_cut(y, p, hit):
    # Harmonic mean of correctly timed reminders / reminders and correctly timed reminders / workouts.
    indices = np.argsort(-p, kind="stable")
    boundaries = np.flatnonzero(np.r_[np.diff(p[indices]) != 0, True])
    counts = boundaries+1
    hits = np.cumsum((hit & (y == 1))[indices])[boundaries]
    objectives = 2 * hits / (counts + (y == 1).sum())
    i = boundaries[np.argmax(objectives)]
    return float(p[indices[i]])


def window_truth(model, x, truth):
    n = model.n_features_in_
    prob = model.predict_proba(x[:, :, :n].reshape(-1, n))[:, 1].reshape(-1,24)
    start, hour = select_window(prob)
    outcome = np.take_along_axis(truth, start[:, None]+np.arange(3), axis=1)
    # Here all positive days have a fully observed 24-hour workout channel.
    positives = (truth == 1).any(axis=1)
    if np.isnan(outcome[positives]).any():
        raise ValueError("Workout-day window with indeterminate outcome.")
    return (outcome == 1).any(axis=1), truth[np.arange(len(truth)), hour] == 1, start, hour


def bootstrap(ids, y, gate, hit):
    counts = []
    for person in np.unique(ids):
        mask = ids == person
        pos = y[mask] == 1
        g = gate[mask]
        counts.append([len(g),pos.sum(),g.sum(),(pos & g).sum(),(pos & g & hit[mask]).sum(),(~pos & ~g).sum()])
    counts = np.array(counts)
    rng = np.random.default_rng(498)
    n,pos,alerts,tp,timed,tn = counts[rng.integers(len(counts), size=(10000,len(counts)))].sum(axis=1).T
    metrics = {"daily_f1":2*tp/(pos+alerts), "conditional_window":timed/tp, "overall":(timed+tn)/n,
               "all_workout_coverage":timed/pos, "reminder_hit":timed/alerts}
    return {name:np.nanquantile(a,[.025,.975]).tolist() for name,a in metrics.items()}


def main(routine, sensors, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = read_inputs(routine,sensors)
    print("Building date-aware features", flush=True)
    meta, daily, hourly, truth = make_table(rows)
    audit = {}
    for part, g in meta.groupby("split"):
        valid = g[g.label.notna()]
        audit[part] = dict(days=len(g), people=g.user_id.nunique(), labeled=len(valid),
                           labeled_people=valid.user_id.nunique(), workouts=int(valid.label.sum()),
                           original_rest=int((g.original==0).sum()), inferred_rest=int(g.inferred_rest.sum()),
                           unknown=int(g.label.isna().sum()), start=str(g.date.min().date()), end=str(g.date.max().date()))
    tr = meta.split.eq("train").to_numpy()
    va = (meta.split.eq("threshold") & meta.label.notna()).to_numpy()
    te = (meta.split.eq("score") & meta.label.notna()).to_numpy()
    day_tr = tr & meta.label.notna().to_numpy()
    hour_tr = tr[:,None] & np.isfinite(truth)
    val_y = meta.label.to_numpy()[va]
    experiments = {}
    hourly_models = {}
    for variant, nf in [("history",len(HOUR_FEATURES)),("history_sensors",hourly.shape[-1])]:
        print("Fitting hourly", variant, flush=True)
        model = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=15,
                     min_samples_leaf=75, l2_regularization=2, max_bins=64, early_stopping=False, random_state=498)
        model.fit(hourly[:, :, :nf][hour_tr], truth[hour_tr])
        hit, _, _, _ = window_truth(model, hourly[va], truth[va])
        experiments["hourly_"+variant] = {"workout_day_window":float(hit[val_y==1].mean())}
        hourly_models[variant] = model
    best_hour = max(hourly_models, key=lambda k:experiments["hourly_"+k]["workout_day_window"])
    hour_model = hourly_models[best_hour]
    hit, exact, _, _ = window_truth(hour_model, hourly[va], truth[va])
    daily_models = {}
    tradeoffs = []
    for variant, nf in [("history",len(DAY_FEATURES)),("history_sensors",daily.shape[-1])]:
        print("Fitting daily",variant,flush=True)
        model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.06, max_leaf_nodes=9,
                    min_samples_leaf=60, l2_regularization=4, early_stopping=False, random_state=498)
        model.fit(daily[day_tr,:nf],meta.label[day_tr])
        p = model.predict_proba(daily[va,:nf])[:,1]
        cut = choose_cut(val_y, p, hit)
        metrics = score(val_y,p>=cut,hit,exact)
        experiments["daily_"+variant] = dict(cutoff=cut, average_precision=float(average_precision_score(val_y,p)), **metrics)
        daily_models[variant] = model
        for t in np.unique(np.r_[np.arange(0,1,.05),cut]):
            tradeoffs.append(dict(variant=variant, cutoff=t, **score(val_y,p>=t,hit,exact)))
    best_day = max(daily_models,key=lambda k:experiments["daily_"+k]["timed_reminder_f1"])
    day_model = daily_models[best_day]
    cut = experiments["daily_"+best_day]["cutoff"]
    bundle = dict(daily=day_model,hourly=hour_model,cutoff=cut,day_variant=best_day,hour_variant=best_hour,
                  day_columns=(DAY_FEATURES+SENSOR_FEATURES)[:day_model.n_features_in_],
                  hour_columns=(HOUR_FEATURES+SENSOR_FEATURES)[:hour_model.n_features_in_])
    joblib.dump(bundle,output/"model.joblib",compress=3)
    pd.DataFrame(tradeoffs).to_csv(output/"validation_cutoffs.csv",index=False)
    print("Frozen candidates:",best_day,best_hour,cut,flush=True)
    # Select the simple weekday baseline's gate on validation, using its own timing predictions.
    def habit(mask):
        p = daily[mask,DAY_FEATURES.index("rate_weekday")]
        hours = hourly[mask,:,HOUR_FEATURES.index("weekday_same_rate")]
        start, hour = select_window(hours)
        observed = truth[mask]
        hit = (np.take_along_axis(observed,start[:,None]+np.arange(3),axis=1)==1).any(axis=1)
        return p,hit,observed[np.arange(len(hour)),hour]==1
    bp,bh,_ = habit(va)
    bcut = choose_cut(val_y,bp,bh)
    y = meta.label[te].to_numpy()
    p = day_model.predict_proba(daily[te,:day_model.n_features_in_])[:,1]
    gate = p>=cut
    hit,exact,start,hour = window_truth(hour_model,hourly[te],truth[te])
    bp,bh,be = habit(te)
    result = score(y,gate,hit,exact)
    result.update(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)))
    # Compare batch evaluation and reloaded, history-only production inference on both decisions.
    reloaded = joblib.load(output/"model.joblib")
    checked=0
    for decision in [False,True]:
        matches = np.flatnonzero(gate==decision)
        for i in matches[::max(1,len(matches)//5)][:5]:
            day = meta[te].iloc[i]
            history = rows[(rows.user_id==day.user_id)&(rows.date<day.date)]
            if history.empty:
                continue
            replay = predict(reloaded,history,day.date)
            assert np.isclose(replay["workout_probability"],p[i],rtol=0,atol=1e-12)
            assert replay["recommend"]==bool(gate[i])
            assert replay["window_start"]==(int(start[i]) if gate[i] else None)
            assert replay["recommended_hour"]==(int(hour[i]) if gate[i] else None)
            checked+=1
    assert checked>=2
    report = dict(input_hashes={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [routine,sensors]},
                  hourly_rows=len(rows),participants=meta.user_id.nunique(),split_counts=audit,
                  sklearn_version=sklearn.__version__, selection=experiments,day_variant=best_day,hour_variant=best_hour,
                  cutoff=cut,test=result,participant_bootstrap_95=bootstrap(meta.user_id[te].to_numpy(),y,gate,hit),
                  weekday_baseline=score(y,bp>=bcut,bh,be),weekday_cutoff=bcut,
                  always_recommend=score(y,np.ones(len(y),bool),hit,exact),replay_checks=checked)
    (output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report, indent=2),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routine",type=Path)
    cli.add_argument("sensors",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    with threadpool_limits(limits=3):
        main(args.routine,args.sensors,args.output)
