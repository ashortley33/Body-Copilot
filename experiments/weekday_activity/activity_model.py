"""Reproducible weekday-routine experiment. Training/validation only."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

KEYS = ['id', 'plan_date']
TARGET = 'recorded_activity_hour'
HISTORY = ['history_7d', 'history_28d', 'prior_fraction_28d', 'daytype_hour_rate_28d']
ROUTINE = ['same_weekday_hour_rate_56d', 'same_weekday_hour_observations_56d']
SIGNALS = ['steps', 'hr', 'resting_hr', 'hrv', 'sleep_hours']
WEARABLES = [f'mean_{s}_{d}d' for d in [7, 28] for s in SIGNALS] + [f'sd_{s}_14d' for s in SIGNALS]
EXTRA_STEPS = ['same_weekday_hour_mean_steps_56d']
ARMS = {'A': HISTORY, 'B': HISTORY + ROUTINE, 'C': HISTORY + ROUTINE + EXTRA_STEPS + WEARABLES}
ARM_LABELS = {'A': 'Time + existing history', 'B': 'Added weekday routine', 'C': 'Added wearables'}


def read_csv(path, dates=()):
    return pd.read_csv(path, parse_dates=list(dates), float_precision='round_trip')


def ambiguous_dates(frame, bad):
    return pd.MultiIndex.from_frame(frame[['id', 'date']]).isin(pd.MultiIndex.from_frame(bad[['id', 'date']]))


def audit_intervals(events, protocol):
    events = events.copy()
    events['end'] = events.start + pd.to_timedelta(events.duration_ms, unit='ms')
    events['reason'] = ''
    conflicts = events.groupby(['id', 'logId']).agg(starts=('start', 'nunique'), durations=('duration_ms', 'nunique'))
    conflicts = conflicts.loc[conflicts.starts.gt(1) | conflicts.durations.gt(1)].index
    flags = {
        'conflicting_event_versions': pd.MultiIndex.from_frame(events[['id', 'logId']]).isin(conflicts),
        'elapsed_over_12h': events.duration_ms.gt(protocol['label_qc']['max_elapsed_hours'] * 3600000),
        'unlocalized_pause_over_2h': (events.duration_ms - events.active_duration_ms).gt(protocol['label_qc']['max_unlocalized_pause_hours'] * 3600000),
        'invalid_duration': ~np.isfinite(events.duration_ms) | events.duration_ms.le(0),
    }
    for name, mask in flags.items():
        events.loc[mask, 'reason'] += name + ';'
    events['trusted'] = events.reason.eq('')
    return events.drop_duplicates(['id', 'logId', 'start', 'duration_ms']).reset_index(drop=True)


def label_hours(hourly, events):
    """Any trusted overlap wins; otherwise a questionable overlap is unknown.

    Earliest ending trusted overlap is sufficient to establish a positive.
    This availability marker prevents unfinished sessions entering history.
    """
    hourly = hourly.reset_index(drop=True).copy()
    hourly['hour_start'] = hourly.date + pd.to_timedelta(hourly.hour, unit='h')
    hourly['hour_end'] = hourly.hour_start + pd.Timedelta(hours=1)
    positive = np.zeros(len(hourly), dtype=bool)
    uncertain = np.zeros(len(hourly), dtype=bool)
    available = np.full(len(hourly), np.datetime64('NaT'), dtype='datetime64[ns]')
    groups = {p: np.asarray(indices) for p, indices in hourly.groupby('id').groups.items()}
    starts = hourly.hour_start.to_numpy()
    ends = hourly.hour_end.to_numpy()
    for event in events.itertuples(index=False):
        indices = groups.get(event.id)
        if indices is None:
            continue
        end = event.end if pd.notna(event.end) and event.end > event.start else event.start.normalize() + pd.Timedelta(days=1)
        hit = indices[(starts[indices] < np.datetime64(end)) & (ends[indices] > np.datetime64(event.start))]
        if event.trusted:
            positive[hit] = True
            old = available[hit]
            available[hit] = np.where(np.isnat(old), np.datetime64(end), np.minimum(old, np.datetime64(end)))
        else:
            uncertain[hit] = True
    hourly[TARGET] = np.where(positive, 1., np.where(uncertain, np.nan, 0.))
    hourly['questionable_overlap'] = uncertain
    hourly['label_available_at'] = available
    hourly.loc[~positive, 'label_available_at'] = hourly.loc[~positive, 'hour_end']
    return hourly


def prepare_features(root):
    root = Path(root)
    out = root / 'results'
    out.mkdir(exist_ok=True)
    protocol = json.loads((root / 'experiment_protocol.json').read_text())
    base = read_csv(root / 'inputs/cohort_and_observed_wearables.csv', ['date', 'plan_date'])
    hourly = read_csv(root / 'inputs/hourly_source_no_test.csv', ['date'])
    bad = read_csv(root / 'inputs/excluded_ambiguous_dates.csv', ['date'])
    raw_events = pd.read_csv(root / 'inputs/exercise_intervals_no_test.csv', dtype={'logId': str}, parse_dates=['start'])
    assert set(base.split) == {'train', 'validation'}
    assert not base.duplicated(['id', 'date', 'hour']).any()
    assert not hourly.duplicated(['id', 'date', 'hour']).any()
    assert base.groupby(KEYS).split.nunique().max() == 1
    assert base.weekday.eq(base.date.dt.dayofweek).all()
    assert (base.date.ge(base.plan_date) & base.date.lt(base.plan_date + pd.Timedelta(days=7))).all()
    assert not ambiguous_dates(base, bad).any()
    last = base.groupby('id').date.max()
    assert raw_events.start.lt(raw_events.id.map(last) + pd.Timedelta(days=1)).all()
    assert hourly.date.le(hourly.id.map(last)).all()
    for _, person in base.groupby('id'):
        a = person.loc[person.split.eq('train'), 'plan_date']
        b = person.loc[person.split.eq('validation'), 'plan_date']
        if len(a) and len(b):
            assert a.max() + pd.Timedelta(days=7) <= b.min()
    events = audit_intervals(raw_events, protocol)
    events.to_csv(out / 'activity_interval_audit.csv', index=False)
    coverage = ~ambiguous_dates(hourly, bad) & np.isfinite(hourly.bpm) & np.isfinite(hourly.steps) & hourly.steps.ge(0) & hourly.hour.between(6, 21)
    hourly = label_hours(hourly.loc[coverage], events)
    hourly['weekday'] = hourly.date.dt.dayofweek
    hourly['daytype'] = hourly.weekday.ge(5).astype(int)
    hourly.to_csv(out / 'hourly_labels.csv', index=False)
    labels = hourly[['id', 'date', 'hour', TARGET, 'questionable_overlap']]
    data = base.merge(labels, on=['id', 'date', 'hour'], validate='one_to_one', how='left')
    excluded = data.loc[data[TARGET].isna(), ['source_row_id', 'id', 'date', 'hour', 'split', 'questionable_overlap']].copy()
    excluded['reason'] = 'uncertain_activity_interval'
    excluded.to_csv(out / 'excluded_candidate_hours.csv', index=False)
    data = data.loc[data[TARGET].notna()].reset_index(drop=True)
    data[TARGET] = data[TARGET].astype(int)
    groups = dict(tuple(hourly.groupby('id')))
    rows, cutoffs = [], []
    for week_number, ((person, t), targets) in enumerate(data.groupby(KEYS, sort=True), 1):
        h = groups[person]
        past = h.loc[h.date.ge(t - pd.Timedelta(days=56)) & h.hour_end.le(t)]
        known = past.loc[past[TARGET].notna() & past.label_available_at.le(t)]
        p28 = known.loc[known.date.ge(t - pd.Timedelta(days=28))]
        all28 = p28[TARGET].mean()
        all56 = known[TARGET].mean()
        cutoffs.append({'id': person, 'plan_date': t, 'max_source_hour_end': past.hour_end.max(), 'max_positive_available_at': known.label_available_at.max(),
                        'past_observed_hours': len(past), 'past_known_labels': len(known), 'unfinished_positive_hours_excluded': int((past[TARGET].eq(1) & past.label_available_at.gt(t)).sum())})
        assert past.empty or past.hour_end.max() <= t
        assert known.empty or known.label_available_at.max() <= t
        # Group once per week rather than scanning the history for each candidate.
        r = targets[KEYS + ['hour', 'weekday', 'daytype']].drop_duplicates().reset_index(drop=True)
        def summary(source, keys, value=TARGET):
            grouped = source.groupby(keys)[value].agg(['sum', 'count', 'mean'])
            index = pd.Index(r[keys[0]]) if len(keys) == 1 else pd.MultiIndex.from_frame(r[keys])
            found = grouped.reindex(index).reset_index(drop=True)
            found[['sum', 'count']] = found[['sum', 'count']].fillna(0)
            return found
        r['prior_fraction_28d'] = all28
        hour28 = summary(p28, ['hour'])
        p7 = p28.loc[p28.date.ge(t - pd.Timedelta(days=7))]
        hour7 = summary(p7, ['hour'])
        r['history_7d'] = hour7['mean'].where(hour7['count'].ge(3))
        r['history_28d'] = hour28['mean'].where(hour28['count'].ge(12))
        ph28 = hour28['mean'].fillna(all28)
        group28 = summary(p28, ['hour', 'daytype'])
        r['daytype_hour_rate_28d'] = (group28['sum'] + 3 * ph28) / (group28['count'] + 3)
        hour56 = summary(known, ['hour'])
        ph56 = hour56['mean'].fillna(all56)
        broad = summary(known, ['hour', 'daytype'])
        broad_rate = (broad['sum'] + 3 * ph56) / (broad['count'] + 3)
        specific = summary(known, ['hour', 'weekday'])
        r['same_weekday_hour_rate_56d'] = (specific['sum'] + 3 * broad_rate) / (specific['count'] + 3)
        r['same_weekday_hour_observations_56d'] = specific['count'].astype(int)
        steps = summary(past, ['hour', 'weekday'], 'steps')
        r['same_weekday_hour_mean_steps_56d'] = steps['mean'].where(steps['count'].ge(3))
        r['same_weekday_hour_steps_observations_56d'] = steps['count'].astype(int)
        rows.append(r.drop(columns='daytype'))
        if week_number % 100 == 0:
            print(f'Prepared {week_number} participant-weeks', flush=True)
    data = data.merge(pd.concat(rows, ignore_index=True), on=KEYS + ['hour', 'weekday'], validate='many_to_one')
    pd.DataFrame(cutoffs).to_csv(out / 'forecast_cutoff_checks.csv', index=False)
    data.to_csv(root / 'activity_features.csv', index=False, float_format='%.17g')
    audit = {'original_cohort_rows': len(base), 'retained_rows': len(data), 'excluded_hours': len(excluded),
             'excluded_by_split': excluded.split.value_counts().to_dict(), 'raw_event_records': len(raw_events),
             'trusted_interval_records': int(events.trusted.sum()), 'questionable_interval_records': int((~events.trusted).sum()),
             'questionable_distinct_event_ids': len(events.loc[~events.trusted, ['id', 'logId']].drop_duplicates()),
             'long_or_paused_distinct_events': len(events.loc[events.reason.str.contains('elapsed|pause'), ['id', 'logId']].drop_duplicates()),
             'train_rows': int(data.split.eq('train').sum()), 'validation_rows': int(data.split.eq('validation').sum()),
             'validation_people': data.loc[data.split.eq('validation'), 'id'].nunique(),
             'unknown_history_hours': int(hourly[TARGET].isna().sum()),
             'test_rows_loaded': 0, 'test_rows_scored': 0}
    (out / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)
    return data


def median_unit(col):
    if col in ROUTINE + EXTRA_STEPS:
        return KEYS + ['hour', 'weekday']
    if col == 'daytype_hour_rate_28d':
        return KEYS + ['hour', 'daytype']
    if col.startswith('history_'):
        return KEYS + ['hour']
    return KEYS


def make_model(algorithm, numeric):
    if algorithm == 'HGB':
        return HistGradientBoostingClassifier(learning_rate=.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=100,
            l2_regularization=1., categorical_features=['hour', 'weekday'], early_stopping=False, random_state=42)
    prep = ColumnTransformer([('time', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['hour', 'weekday']),
                              ('numbers', StandardScaler(), numeric)])
    return Pipeline([('preparation', prep), ('model', LogisticRegression(C=1, solver='lbfgs', max_iter=2000, tol=1e-6))])


def inputs(frame, features, medians):
    x = frame[features].fillna(pd.Series(medians))
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Nonfinite model inputs remain.')
    return x


def predict(bundle, frame, name):
    item = bundle['models'][name]
    with threadpool_limits(limits=2):
        return item['estimator'].predict_proba(inputs(frame, item['features'], bundle['training_medians']))[:, 1]


def selected_hours(frame, p):
    z = frame[['source_row_id', 'id', 'plan_date', 'date', 'hour', TARGET]].copy()
    z['probability'] = p
    z = z.sort_values(['id', 'plan_date', 'probability', 'date', 'hour'], ascending=[True, True, False, True, True], kind='mergesort')
    return z.drop_duplicates(KEYS + ['date']).groupby(KEYS, sort=False).head(3)


def score(frame, p):
    y = frame[TARGET].to_numpy()
    selections = selected_hours(frame, p)
    hits, slots = int(selections[TARGET].sum()), len(selections)
    return {'rows': len(y), 'positive_hours': int(y.sum()), 'prevalence': float(y.mean()),
            'average_precision': average_precision_score(y, p) if y.sum() else np.nan,
            'brier_score': brier_score_loss(y, p), 'top3_hits': hits, 'top3_slots': slots, 'top3_precision': hits / slots,
            'top3_weeks': len(frame[KEYS].drop_duplicates()), 'top3_weeks_with_hit': int(selections.groupby(KEYS)[TARGET].sum().gt(0).sum())}


def train_and_save(root):
    root = Path(root)
    data = read_csv(root / 'activity_features.csv', ['date', 'plan_date'])
    if set(data.split) != {'train', 'validation'}:
        raise ValueError('Only train and validation splits allowed. Final test is reserved.')
    train = data.loc[data.split.eq('train')]
    val = data.loc[data.split.eq('validation')]
    medians, records = {}, []
    for col in ARMS['C']:
        unit = median_unit(col)
        unique = train.drop_duplicates(unit)
        assert train.groupby(unit)[col].nunique().max() <= 1
        medians[col] = float(unique[col].median())
        assert np.isfinite(medians[col])
        records.append({'feature': col, 'training_median': medians[col], 'unit': ','.join(unit),
                        'training_observed_units': int(unique[col].notna().sum()), 'validation_missing_rows': int(val[col].isna().sum())})
    pd.DataFrame(records).to_csv(root / 'results/training_medians.csv', index=False)
    versions = {'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
                'scikit-learn': sklearn.__version__, 'scipy': scipy.__version__, 'joblib': joblib.__version__}
    bundle = {'format_version': 1, 'target': TARGET, 'training_medians': medians, 'models': {}, 'versions': versions}
    predictions = val[['source_row_id', 'id', 'date', 'plan_date', 'hour', TARGET]].copy()
    scores, participant_scores, selections, caught_warnings = [], [], [], []
    for algorithm in ['LR', 'HGB']:
        for arm, numeric in ARMS.items():
            name = algorithm + '_' + arm
            features = ['hour', 'weekday'] + numeric
            assert not set(features).intersection({TARGET, 'activity_start', 'steps', 'bpm', 'date', 'split', 'id'})
            model = make_model(algorithm, numeric)
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(inputs(train, features, medians), train[TARGET])
            caught_warnings.extend({'model': name, 'warning': str(w.message)} for w in caught)
            bundle['models'][name] = {'features': features, 'estimator': model}
            for split, frame in [('train', train), ('validation', val)]:
                p = predict(bundle, frame, name)
                scores.append({'model': name, 'algorithm': algorithm, 'arm': arm, 'description': ARM_LABELS[arm], 'split': split, **score(frame, p)})
                if split == 'validation':
                    predictions[name] = p
                    chosen = selected_hours(frame, p)
                    chosen['model'] = name
                    selections.append(chosen)
                    for person, indices in frame.groupby('id').indices.items():
                        participant_scores.append({'model': name, 'id': person, **score(frame.iloc[indices], p[indices])})
            print(f'{name}: validation AP={scores[-1]["average_precision"]:.6f}; top3={scores[-1]["top3_hits"]}/{scores[-1]["top3_slots"]}', flush=True)
    (root / 'models').mkdir(exist_ok=True)
    joblib.dump(bundle, root / 'models/activity_routine_models.joblib', compress=3)
    pd.DataFrame(scores).to_csv(root / 'results/model_scores.csv', index=False)
    pd.DataFrame(participant_scores).to_csv(root / 'results/participant_scores.csv', index=False)
    pd.concat(selections, ignore_index=True).to_csv(root / 'results/selected_validation_hours.csv', index=False)
    predictions.to_csv(root / 'results/validation_predictions.csv', index=False, float_format='%.17g')
    pd.DataFrame(caught_warnings, columns=['model', 'warning']).to_csv(root / 'results/fit_warnings.csv', index=False)
    saved = joblib.load(root / 'models/activity_routine_models.joblib')
    diffs = {name: float(np.max(np.abs(predict(saved, val, name) - predictions[name].to_numpy()))) for name in saved['models']}
    assert max(diffs.values()) == 0
    manifest = {'versions': versions, 'fits': 6, 'feature_sets': {k: v['features'] for k, v in bundle['models'].items()},
                'test_rows_scored': 0, 'saved_model_max_probability_differences': diffs,
                'feature_csv_sha256': hashlib.sha256((root / 'activity_features.csv').read_bytes()).hexdigest()}
    (root / 'results/run_manifest.json').write_text(json.dumps(manifest, indent=2))
    return bundle, pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train', 'all'])
    parser.add_argument('--root', default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.action in ['prepare', 'all']:
        prepare_features(args.root)
    if args.action in ['train', 'all']:
        train_and_save(args.root)


if __name__ == '__main__':
    main()
