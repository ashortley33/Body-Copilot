"""Compare the frozen final and previous three-hour pipelines on identical revised day labels."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from forecast import features, person_calendar, read_inputs
from train import score, window_truth


def compare(routine, sensors, previous_csv, folder):
    rows = read_inputs(routine, sensors)
    bundle = joblib.load(folder/"model.joblib")
    old = pd.read_csv(previous_csv, parse_dates=["date"]).set_index(["user_id","date"],verify_integrity=True)
    records = []
    for person, g in rows.groupby("user_id",sort=False):
        cal = person_calendar(g)
        dates, stored, raw, _, worn, confirmed, base_day = cal
        selected = stored[dates[stored] >= pd.Timestamp("2022-01-06")]
        for j in range(0,len(selected),128):
            slots = selected[j:j+128]
            inferred = confirmed[slots] < len(dates)
            y = np.where(inferred,0.,base_day[slots])
            truth = np.where(inferred[:,None] & worn[slots] & ~np.isfinite(raw[slots]),0.,raw[slots])
            dx,hx = features(cal,slots)
            day_model = bundle["daily"]
            gate = day_model.predict_proba(dx[:,:day_model.n_features_in_])[:,1]>=bundle["cutoff"]
            hit,exact,_,_ = window_truth(bundle["hourly"],hx,truth)
            prev = old.loc[[(person,d) for d in dates[slots]]]
            old_gate = prev.daily_classifier_yes.eq(1).to_numpy()
            for i in np.flatnonzero(np.isfinite(y)):
                old_hit = old_exact = False
                if old_gate[i] and y[i]==1:
                    start = int(prev.window_start.iloc[i])
                    old_hit = (truth[i,start:start+3]==1).any()
                    old_exact = truth[i,int(prev.recommended_hour.iloc[i])]==1
                records.append((person,y[i],gate[i],hit[i],exact[i],old_gate[i],old_hit,old_exact))
    ar = pd.DataFrame(records,columns=["user","y","gate","hit","exact","old_gate","old_hit","old_exact"])
    def evaluate(prefix):
        return score(ar.y.to_numpy(),*[ar[prefix+c].to_numpy() for c in ["gate","hit","exact"]])
    result = {"previous_frozen_on_revised_labels":evaluate("old_"),"final_on_revised_labels":evaluate("")}
    expected = json.loads((folder/"metrics.json").read_text())["test"]
    assert all(expected[k]==v for k,v in result["final_on_revised_labels"].items())
    # Paired resampling keeps all days from the same person together.
    group_counts=[]
    for _,g in ar.groupby("user"):
        pos = g.y==1
        counts = [len(g),pos.sum()]
        for prefix in ["","old_"]:
            gate = g[prefix+"gate"]
            counts.extend([gate.sum(),(gate & pos).sum(),(gate & pos & g[prefix+"hit"]).sum(),(~gate & ~pos).sum()])
        group_counts.append(counts)
    counts=np.array(group_counts)
    rng=np.random.default_rng(498)
    n,pos,g,tp,h,tn,og,otp,oh,otn=counts[rng.integers(len(counts),size=(10000,len(counts)))].sum(axis=1).T
    changes={"daily_f1":2*tp/(pos+g)-2*otp/(pos+og),"overall":(h+tn-oh-otn)/n,
             "reminder_hit":h/g-oh/og,"all_workout_coverage":(h-oh)/pos,
             "timed_reminder_f1":2*h/(pos+g)-2*oh/(pos+og)}
    result["paired_difference_95"]={k:np.quantile(v,[.025,.975]).tolist() for k,v in changes.items()}
    (folder/"previous_comparison.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["routine","sensors","previous_forecasts","folder"]:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=3):
        compare(args.routine,args.sensors,args.previous_forecasts,args.folder)
