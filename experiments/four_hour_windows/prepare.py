"""Prepare original LifeSnaps CSVs with strictly past-only features."""
from pathlib import Path
import argparse, ast, hashlib, json
import numpy as np
import pandas as pd

def prepare(daily_path, hourly_path, out, first='2021-06-28', split_date='2021-09-18', end_date='2022-01-21'):
    daily_path=Path(daily_path); hourly_path=Path(hourly_path); out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads(Path(__file__).with_name('feature_schema.json').read_text())
    core=meta['core_features']
    recent=['steps','calories','bpm','resting_hr','sleep_hours','minutes_below_default_zone_1','lightly_active_minutes','moderately_active_minutes','very_active_minutes']
    d=pd.read_csv(daily_path,parse_dates=['date'],low_memory=False);h=pd.read_csv(hourly_path,usecols=['id','date','hour','steps','bpm','activityType'],parse_dates=['date'],low_memory=False).drop_duplicates(['id','date','hour'])
    def nonwalking(v):return any(str(x).strip().casefold()!='walk' for x in ast.literal_eval(v)) if pd.notna(v) else False
    mapping={str(pid):i for i,pid in enumerate(sorted(d.id.unique()))}
    if not set(h.id).issubset(mapping):
        raise ValueError('Hourly participant missing from daily source.')
    h['nonwalking']=h.activityType.map(nonwalking).astype(int);h['observed']=(h.bpm.gt(0)&h.steps.notna())|h.activityType.notna();h['hour']=h.hour.astype(int);h['outcome']=h.nonwalking.astype(float).where(h.observed);h['participant']=h.id.map(mapping)
    assert not d.duplicated(['id','date']).any() and h.hour.between(0,23).all()
    daily_positive=d.set_index(['id','date']).activityType.map(nonwalking)
    aggregate=h.groupby(['id','date']).agg(observed_hours=('observed','sum'),recorded_workout=('nonwalking','max'),recorded_workout_hours=('nonwalking','sum'))
    joint=aggregate.join(daily_positive.rename('daily_positive'));paired=joint.daily_positive.notna();assert joint.loc[paired,'recorded_workout'].eq(joint.loc[paired,'daily_positive'].astype(int)).all()
    calendar=pd.date_range(min(h.date.min(),d.date.min())-pd.Timedelta(days=1),max(h.date.max(),d.date.max())+pd.Timedelta(days=1))

    # Rebuild the established causal physiological summaries, preserving the old feature definitions.
    d['sleep_hours']=d.minutesAsleep.where(d.minutesAsleep.gt(0)&d.minutesAsleep.le(1440))/60
    inactive=d.steps.isna()&d.bpm.isna()
    for c in ['lightly_active_minutes','moderately_active_minutes','very_active_minutes']:d.loc[inactive&d[c].eq(0),c]=np.nan
    blocks=[]
    for pid,g in d.groupby('id'):
        g=g.set_index('date').sort_index();dates=pd.date_range(g.index.min(),g.index.max()+pd.Timedelta(days=1));z=g.reindex(dates)[core];f=pd.DataFrame(index=dates)
        for c in core:
            f['raw_'+c]=z[c];older=z[c].shift(1).rolling(55,min_periods=3);median=older.median()
            f['normal_median_'+c]=median;f['deviation_from_normal_'+c]=z[c]-median;f['normal_observed_fraction_'+c]=z[c].shift(1).rolling(55,min_periods=0).count()/55
        for c in recent:
            mean7=z[c].rolling(7,min_periods=3).mean();mean28=z[c].rolling(28,min_periods=7).mean()
            f['week_mean_'+c]=mean7;f['week_vs_month_'+c]=mean7-mean28;f['week_observed_fraction_'+c]=z[c].rolling(7,min_periods=0).count()/7
        f=f.copy();f['id']=pid;f['target_date']=dates+pd.Timedelta(days=1);blocks.append(f.reset_index(drop=True))
    physiology=pd.concat(blocks,ignore_index=True);physical_features=['raw_'+c for c in core]+meta['norm_features']+meta['recent_features'];assert len(physical_features)==99

    grid=pd.MultiIndex.from_product([sorted(mapping),calendar],names=['id','target_date']).to_frame(index=False)
    daily=grid.merge(aggregate.reset_index().rename(columns={'date':'target_date'}),on=['id','target_date'],how='left',validate='one_to_one')
    for c in ['observed_hours','recorded_workout','recorded_workout_hours']:daily[c]=daily[c].fillna(0).astype(int)
    daily['participant']=daily.id.map(mapping);daily['well_observed']=daily.observed_hours.ge(22)
    # Zero means no recorded workout on a highly observed day, not proven absence of exercise.
    daily['day_y']=daily.recorded_workout.astype(float).where(daily.well_observed)
    daily['label_status']=np.select([daily.well_observed&daily.recorded_workout.eq(1),daily.well_observed,daily.recorded_workout.eq(1)],['recorded_workout','well_observed_no_recorded_workout','known_workout_low_coverage'],default='insufficient_observation_unknown')
    daily=daily.merge(physiology[['id','target_date']+physical_features],on=['id','target_date'],how='left',validate='one_to_one')
    global_day=daily.groupby('target_date').day_y.agg(['sum','count']).reindex(calendar);global_prior=(global_day['sum'].shift(1).rolling(56,min_periods=1).sum()+.5)/(global_day['count'].shift(1).rolling(56,min_periods=1).sum()+1)
    history=[]
    for pid,g in daily.groupby('id',sort=False):
        g=g.set_index('target_date').reindex(calendar);y=g.day_y;past=y.shift(1);f=pd.DataFrame(index=calendar)
        for window in [7,28,56]:
            count=past.rolling(window,min_periods=0).count();total=past.rolling(window,min_periods=1).sum().fillna(0)
            f[f'day_workout_rate_{window}']=(total+2*global_prior)/(count+2);f[f'day_label_fraction_{window}']=count/window
        weekday_rate=pd.Series(index=calendar,dtype=float)
        for k in range(7):
            q=y.where(calendar.dayofweek==k).shift(1);count=q.rolling(56,min_periods=0).count();total=q.rolling(56,min_periods=1).sum().fillna(0);mask=calendar.dayofweek==k
            weekday_rate.loc[mask]=((total+3*f.day_workout_rate_56)/(count+3)).loc[mask]
        f['day_weekday_workout_rate_56']=weekday_rate
        proof=g.recorded_workout.astype(float).where(g.well_observed|g.recorded_workout.eq(1))
        f['day_workout_yesterday']=proof.shift(1);f['day_workout_last_week']=proof.shift(7)
        last=pd.Series(calendar,index=calendar).where(g.recorded_workout.eq(1)).ffill().shift(1)
        f['day_days_since_recorded_workout']=(pd.Series(calendar,index=calendar)-last).dt.days.clip(upper=57).fillna(57)
        tracked=g.observed_hours.ge(12).astype(float).shift(1).rolling(56,min_periods=1).sum().fillna(0)
        f['prior_tracked_days56']=tracked;f['day_prior_tracked_fraction56']=tracked/56;f['day_past_mean_observed_hours7']=g.observed_hours.shift(1).rolling(7,min_periods=1).mean()
        f['id']=pid;f['target_date']=calendar;history.append(f.reset_index(drop=True))
    history=pd.concat(history,ignore_index=True);day_history=[c for c in history if c.startswith('day_')];assert len(day_history)==12
    daily=daily.merge(history,on=['id','target_date'],how='left',validate='one_to_one')
    daily['weekday']=daily.target_date.dt.weekday;daily['weekday_sin']=np.sin(2*np.pi*daily.weekday/7);daily['weekday_cos']=np.cos(2*np.pi*daily.weekday/7)
    daily['enough_history']=daily.prior_tracked_days56.ge(14)
    daily['gate_train_eligible']=daily.well_observed&daily.enough_history
    start=pd.Timestamp(first);split=pd.Timestamp(split_date);end=pd.Timestamp(end_date)
    daily['forecast_eligible']=daily.enough_history&daily.target_date.between(start,end)
    daily['primary_evaluation']=daily.forecast_eligible&daily.well_observed
    daily['phase']=np.where(daily.target_date.lt(split),'validation','test')
    daily=daily.sort_values(['target_date','participant']).reset_index(drop=True)

    # Recompute every candidate-hour habit using past observations; target-day wear is never an input.
    pooled=h.groupby(['date','hour']).outcome.agg(['sum','count']);s=pooled['sum'].unstack('hour').reindex(index=calendar,columns=range(24)).fillna(0);n=pooled['count'].unstack('hour').reindex(index=calendar,columns=range(24)).fillna(0)
    hour_prior=(s.shift(1).rolling(56,min_periods=1).sum()+.5)/(n.shift(1).rolling(56,min_periods=1).sum()+1);hourblocks=[]
    for pid,g in h.groupby('id'):
        y=g.pivot(index='date',columns='hour',values='outcome').reindex(index=calendar,columns=range(24));past=y.shift(1);mats={}
        for window in [7,28,56]:
            count=past.rolling(window,min_periods=0).count();total=past.rolling(window,min_periods=1).sum().fillna(0);mats[f'habit_hour_rate_{window}']=(total+2*hour_prior)/(count+2)
        n56=past.rolling(56,min_periods=0).count();rate56=mats['habit_hour_rate_56'];weekrate=pd.DataFrame(index=calendar,columns=range(24),dtype=float);weekcount=weekrate.copy()
        for k in range(7):
            q=y.where(np.repeat((calendar.dayofweek==k)[:,None],24,axis=1)).shift(1);count=q.rolling(56,min_periods=0).count();total=q.rolling(56,min_periods=1).sum().fillna(0);mask=calendar.dayofweek==k
            weekrate.loc[mask]=((total+3*rate56)/(count+3)).loc[mask];weekcount.loc[mask]=count.loc[mask]/8
        dategrid=pd.DataFrame(np.repeat(calendar.values[:,None],24,axis=1),index=calendar,columns=range(24));last=dategrid.where(y.eq(1)).ffill().shift(1)
        mats.update({'habit_weekday_hour_rate_56':weekrate,'habit_hour_observed_fraction_56':n56/56,'habit_weekday_observed_fraction_56':weekcount,'habit_activity_yesterday_at_hour':past,'habit_activity_last_week_at_hour':y.shift(7),'habit_days_since_hour_activity':(dategrid-last).apply(lambda x:x.dt.days).clip(upper=57).fillna(57)})
        f=pd.DataFrame({c:v.to_numpy().reshape(-1) for c,v in mats.items()});f['participant']=mapping[pid];f['target_date']=np.repeat(calendar.values,24);f['hour']=np.tile(np.arange(24),len(calendar));hourblocks.append(f)
    hours=pd.concat(hourblocks,ignore_index=True)

    # Store observations separately: raw missing labels must not become negatives.
    observations=h.pivot(index=['participant','date'],columns='hour',values='observed').reindex(columns=range(24))
    labels=h.pivot(index=['participant','date'],columns='hour',values='nonwalking').reindex(columns=range(24))
    daily.to_pickle(out/'daily_rows.pkl'); hours.to_pickle(out/'hour_habits.pkl')
    labels.to_pickle(out/'hour_labels.pkl'); observations.to_pickle(out/'hour_observations.pkl')
    meta.update(day_physical_features=physical_features,day_history_features=day_history,participant_mapping=mapping)
    meta['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [daily_path,hourly_path]}
    meta['dates']={'first':first,'split':split_date,'last':end_date}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(f'Prepared {daily.forecast_eligible.sum()} forecast days; outputs in {out}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--daily',required=True);p.add_argument('--hourly',required=True)
    p.add_argument('--out',default='artifacts/prepared')
    p.add_argument('--first',default='2021-06-28');p.add_argument('--split',default='2021-09-18');p.add_argument('--last',default='2022-01-21')
    a=p.parse_args();prepare(a.daily,a.hourly,a.out,a.first,a.split,a.last)
