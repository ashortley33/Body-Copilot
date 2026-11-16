"""Reproduce daily next-day forecasts; no random train/test split."""
from model import build_candidates, fit_scores, choose_window, contains_activity
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, hashlib, json, platform, time
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits


def run(prepared, out):
    prepared=Path(prepared);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Never quietly mix cached forecasts from changed data or code.
    if (out/'predictions.jsonl').exists():
        raise ValueError('Choose an empty --out directory to preserve earlier results.')
    meta=json.loads((prepared/'metadata.json').read_text())
    days=pd.read_pickle(prepared/'daily_rows.pkl');habits=pd.read_pickle(prepared/'hour_habits.pkl')
    labels=pd.read_pickle(prepared/'hour_labels.pkl');observations=pd.read_pickle(prepared/'hour_observations.pkl')
    candidates=build_candidates(days,habits,labels,observations,meta)
    dates=sorted(days.loc[days.forecast_eligible,'target_date'].unique());records=[];fits=[];started=time.perf_counter()
    habit_lookup=habits.set_index(['participant','target_date']).sort_index()
    manifest={'task':'Conditional four-hour activity overlap; not session start or daily occurrence accuracy.',
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__},
        'source_sha256':meta['source_sha256'],'dates':meta['dates'],
        'status':'Exploratory reproduction of previously examined dates.',
        'training':'All strictly earlier eligible workout days; up to56 days of causal personal feature history.',
        'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    (out/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=2) as pool:
        for n,t in enumerate(dates,1):
            t=pd.Timestamp(t); target_days=days[days.forecast_eligible & days.target_date.eq(t)].sort_values('participant')
            jobs={};today={}
            for mode,(rows,x) in candidates.items():
                tr=rows.training_eligible & rows.target_date.lt(t)
                te=rows.forecast_eligible & rows.target_date.eq(t)
                if not tr.any(): raise ValueError(f'No training examples before {t.date()}')
                assert rows.loc[tr,'target_date'].max()<t
                jobs[mode]=pool.submit(fit_scores,x[tr],rows.loc[tr,'target'].to_numpy(),x[te])
                today[mode]=rows.loc[te,['participant','hour']].copy()
                fits.append({'date':str(t.date()),'model':mode,'training_days':len(rows.loc[tr,['participant','target_date']].drop_duplicates()),
                    'training_rows':int(tr.sum()),'last_training_date':str(rows.loc[tr,'target_date'].max().date())})
            score_maps={}
            for mode,job in jobs.items():
                today[mode]['score']=job.result()
                score_maps[mode]={int(pid):g.sort_values('hour').score.to_numpy() for pid,g in today[mode].groupby('participant')}
            for d in target_days.itertuples():
                key=(d.participant,t)
                actual=np.flatnonzero(labels.loc[key].fillna(0).to_numpy()).tolist() if key in labels.index else []
                # The historical hourly export rounded before summing; preserve that definition.
                hp=score_maps['hourly'][d.participant].round(8);wp=score_maps['direct'][d.participant]
                prior=habit_lookup.loc[key].sort_values('hour').habit_hour_rate_56.to_numpy()
                records.append({'date':str(t.date()),'participant':int(d.participant),'phase':d.phase,
                    'primary_evaluation':bool(d.primary_evaluation),'actual_workout':int(d.day_y) if pd.notna(d.day_y) else None,
                    'recorded_hours':actual,'weekday_alert':bool(d.day_weekday_workout_rate_56>=.42),
                    'starts':{'direct_four_hour':int(wp.argmax()),'workout_days_expanding':choose_window(hp),'personal_hour_habit':choose_window(prior)},
                    'hour_scores':hp.tolist(),'window_scores':wp.tolist()})
            if n==1 or n%20==0 or n==len(dates):print(f'{n}/{len(dates)} dates, {time.perf_counter()-started:.0f}s',flush=True)
    earlier=[r for r in records if r['phase']=='validation' and r['primary_evaluation'] and r['actual_workout']==1]
    if not earlier: raise ValueError('Need earlier workout evaluation days to select the fixed-window control.')
    fixed=max(range(21),key=lambda s:sum(contains_activity(s,r['recorded_hours']) for r in earlier))
    for r in records:r['starts']['fixed_earlier_window']=fixed
    (out/'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n')
    (out/'fixed_window.json').write_text(json.dumps({'start':fixed,'selected_on':'earlier validation workout days only'},indent=2))
    pd.DataFrame(fits).to_csv(out/'fit_diagnostics.csv',index=False)
    rows=[]
    for phase in ['validation','test']:
        primary=[r for r in records if r['phase']==phase and r['primary_evaluation']]
        positive=[r for r in primary if r['actual_workout']==1]
        for name in records[0]['starts']:
            hits=[contains_activity(r['starts'][name],r['recorded_hours']) for r in positive]
            rows.append({'phase':phase,'model':name,'workout_days':len(positive),'people':len({r['participant'] for r in positive}),
                'hits':sum(hits),'coverage':float(np.mean(hits)) if hits else None,
                'gated_hits':sum(hit and r['weekday_alert'] for hit,r in zip(hits,positive)),
                'daily_alerts':sum(r['weekday_alert'] for r in primary)})
    result=pd.DataFrame(rows);result.to_csv(out/'comparison.csv',index=False)
    print(result.to_string(index=False));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',default='artifacts/prepared');p.add_argument('--out',default='artifacts/run')
    a=p.parse_args();run(a.prepared,a.out)
