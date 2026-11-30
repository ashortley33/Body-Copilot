"""Fit or run a daily binary workout forecast using personal daily history."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve


def features(labels, prior):
    """Input is a continuous daily index with values 1, 0, or missing."""
    past = labels.shift(1)
    x = pd.DataFrame(index=labels.index)
    x["weekday_number"] = labels.index.dayofweek
    for lag in [1, 2, 3, 7]:
        x[f"lag_{lag}"] = labels.shift(lag)
    for length in [7, 28, 56]:
        window = past.rolling(length, min_periods=0)
        x[f"count_{length}"] = window.count()
        x[f"rate_{length}"] = (window.sum() + 2 * prior) / (window.count() + 2)
    same = pd.concat([labels.shift(k) for k in range(7, 57, 7)], axis=1)
    x["weekday_count"] = same.count(axis=1)
    x["weekday_rate"] = (same.sum(axis=1) + 2 * prior) / (same.count(axis=1) + 2)
    return x


def calendar_features(labels, prior):
    grid = pd.date_range(labels.index.min(), labels.index.max())
    return features(labels.reindex(grid), prior).loc[labels.index]


def choose_cut(y, probability):
    # Maximize balanced accuracy, giving both outcomes equal weight.
    fpr, tpr, thresholds = roc_curve(y, probability, drop_intermediate=False)
    valid = np.isfinite(thresholds)
    return float(thresholds[valid][np.argmax((tpr-fpr)[valid])])


def fit(data, output):
    raw = pd.read_parquet(data, columns=["user_id","date","hour","split","recorded_workout_hour"])
    if raw.duplicated(["user_id","date","hour"]).any():
        raise ValueError("Duplicate hourly rows")
    days = raw.groupby(["user_id","date","split"]).recorded_workout_hour.agg(["count","max"]).reset_index()
    days["label"] = days["max"].astype(float).where(days["count"].eq(24) | days["max"].eq(1))
    prior = days.loc[days.split.eq("train"),"label"].mean()
    records = []
    for _, g in days.groupby("user_id"):
        g = g.set_index("date").sort_index()
        records.append(g.join(calendar_features(g.label, prior)).reset_index())
    frame = pd.concat(records, ignore_index=True)
    cols = [c for c in frame if c not in days.columns]
    train = frame[frame.split.eq("train") & frame.label.notna()]
    model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=60,
                  learning_rate=.06,l2_regularization=4,early_stopping=False,random_state=498)
    model.fit(train[cols],train.label)
    frame["daily_classifier"] = model.predict_proba(frame[cols])[:,1]
    frame["always_yes"] = 1.
    val = frame[frame.split.eq("threshold") & frame.label.notna()]
    scored = frame[frame.split.eq("score")].copy()
    known = scored[scored.label.notna()]
    results = []
    for name in ["always_yes","weekday_rate","daily_classifier"]:
        cutoff = .5 if name=="always_yes" else choose_cut(val.label,val[name])
        decision = known[name].ge(cutoff)
        tn,fp,fn,tp = confusion_matrix(known.label,decision,labels=[0,1]).ravel()
        person_auc = [roc_auc_score(g.label,g[name]) for _,g in known.groupby("user_id") if g.label.nunique()==2]
        results.append(dict(model=name,cutoff=cutoff,tn=tn,fp=fp,fn=fn,tp=tp,
            accuracy=(tp+tn)/len(known),workout_recall=tp/(tp+fn),no_workout_recall=tn/(tn+fp),
            balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,auc=roc_auc_score(known.label,known[name]),
            brier=brier_score_loss(known.label,known[name]),within_person_mean_auc=np.mean(person_auc),
            people_with_both=len(person_auc)))
        scored[name+"_yes"] = scored[name].ge(cutoff).astype(int)
    output.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=model,prior=prior,columns=cols,cutoff=results[-1]["cutoff"]),output/"model.joblib")
    pd.DataFrame(results).to_csv(output/"metrics.csv",index=False)
    scored[["user_id","date","label","daily_classifier","daily_classifier_yes","weekday_rate","weekday_rate_yes"]].to_csv(output/"daily_predictions.csv",index=False)
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print("Labeled days (train, validation, score):",len(train),len(val),len(known))


def predict(model_path, date, history):
    bundle = joblib.load(model_path)
    target = pd.Timestamp(date).normalize()
    grid = pd.date_range(end=target, periods=57)
    y = pd.Series(np.nan,index=grid)
    for day,value in history.items():
        day = pd.Timestamp(day).normalize()
        if day>=target or value not in (0,1,None):
            raise ValueError("Supply only dates before the forecast and labels 0, 1, or null")
        if day in grid:
            y.loc[day] = np.nan if value is None else value
    x = features(y,bundle["prior"]).loc[[target],bundle["columns"]]
    p = float(bundle["model"].predict_proba(x)[0,1])
    return dict(date=str(target.date()),probability_recorded_workout=p,prediction="yes" if p>=bundle["cutoff"] else "no")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    train_parser=commands.add_parser("fit")
    train_parser.add_argument("parquet",type=Path)
    train_parser.add_argument("output",type=Path)
    predict_parser=commands.add_parser("predict")
    predict_parser.add_argument("model",type=Path)
    predict_parser.add_argument("date")
    predict_parser.add_argument("history_json",type=Path)
    args=parser.parse_args()
    if args.command=="fit":
        fit(args.parquet,args.output)
    else:
        print(json.dumps(predict(args.model,args.date,json.loads(args.history_json.read_text()))))
