"""Export the final, auditable outcome labels from the two source files on your machine."""
import argparse
import duckdb
import numpy as np
import pandas as pd

from forecast import SENSORS, person_calendar, read_inputs
from train import outcomes


def export(routine, sensors, destination):
    rows=read_inputs(routine,sensors)
    outputs=[]
    for _,g in rows.groupby("user_id",sort=False):
        cal=person_calendar(g)
        _,slots,_,_,worn,_,original=cal
        days=g.drop_duplicates("date")
        y,h,inferred=outcomes(cal,days.split)
        frame=g[["user_id","date","hour","split","recorded_workout_hour",*SENSORS]].copy()
        frame["wear_observed"]=worn[slots].ravel()
        frame["wear_hours"]=np.repeat(worn[slots].sum(axis=1),24)
        frame["original_day_label"]=np.repeat(original[slots],24)
        frame["final_day_label"]=np.repeat(y,24)
        frame["inferred_rest"]=np.repeat(inferred,24)
        frame["final_hour_label"]=h.ravel()
        outputs.append(frame)
    result=pd.concat(outputs,ignore_index=True)
    duckdb.from_df(result).write_parquet(destination,compression="zstd")
    print("Exported",len(result),"hourly rows.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["routine","sensors","destination"]:
        parser.add_argument(name)
    args=parser.parse_args()
    export(args.routine,args.sensors,args.destination)
