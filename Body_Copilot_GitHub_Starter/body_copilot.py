"""Recorded-start baselines: training, saving, loading, and probability prediction."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

KEYS = ['id', 'plan_date']
HISTORY = ['history_7d', 'history_28d', 'prior_fraction_28d', 'daytype_hour_rate_28d']
SIGNALS = ['steps', 'hr', 'resting_hr', 'hrv', 'sleep_hours']
WEARABLES = [f'mean_{s}_{d}d' for d in [7, 28] for s in SIGNALS] + [f'sd_{s}_14d' for s in SIGNALS]
FEATURES = ['hour', 'weekday'] + HISTORY + WEARABLES
MODEL_NAMES = ['logistic_history', 'logistic_wearables', 'boosted_history', 'boosted_wearables']
TARGET = 'activity_start'


def versions():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'scipy': scipy.__version__,
            'scikit-learn': sklearn.__version__, 'joblib': joblib.__version__}


def make_model(name, numeric):
    if name.startswith('boosted'):
        return HistGradientBoostingClassifier(
            learning_rate=.05, max_iter=100, max_leaf_nodes=7, min_samples_leaf=100,
            l2_regularization=1., categorical_features=['hour', 'weekday'],
            early_stopping=False, random_state=42)
    prep = ColumnTransformer([
        ('time', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['hour', 'weekday']),
        ('numbers', StandardScaler(), numeric)])
    return Pipeline([('preparation', prep), ('model', LogisticRegression(
        C=1, solver='lbfgs', max_iter=2000, tol=1e-6))])


def prepare_inputs(frame, columns, medians):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing feature columns: {sorted(missing)}')
    x = frame[columns].apply(pd.to_numeric, errors='raise').copy()
    if not x.hour.isin(range(6, 22)).all() or not x.weekday.isin(range(7)).all():
        raise ValueError('Expected candidate hours 6-21 and weekday Monday=0 through Sunday=6.')
    x = x.fillna(pd.Series(medians))
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Inputs contain unresolved missing or infinite values.')
    return x


def predict_probabilities(bundle, frame, model_name='boosted_wearables'):
    """Input is an extracted feature table, NOT raw Fitbit measurements."""
    saved = bundle['models'][model_name]
    x = prepare_inputs(frame, saved['features'], bundle['training_medians'])
    with threadpool_limits(limits=2):
        return saved['estimator'].predict_proba(x)[:, 1]


def weekly_selection_metrics(frame, probabilities):
    z = frame[['id', 'plan_date', 'date', 'hour', TARGET]].copy()
    z['probability'] = probabilities
    z = z.sort_values(['id', 'plan_date', 'probability', 'date', 'hour'],
                     ascending=[True, True, False, True, True], kind='mergesort')
    z = z.drop_duplicates(['id', 'plan_date', 'date']).groupby(KEYS, sort=False).head(3)
    hits, slots = int(z[TARGET].sum()), len(z)
    return {'top3_hits': hits, 'top3_slots': slots, 'top3_precision': hits / slots}


def train_and_save(data_path, root):
    root = Path(root)
    frame = pd.read_csv(data_path, parse_dates=['date', 'plan_date'], float_precision='round_trip')
    required = set(KEYS + ['date', 'split', TARGET, 'source_row_id', 'daytype'] + FEATURES)
    if not required.issubset(frame):
        raise ValueError(f'Missing columns: {sorted(required - set(frame))}')
    if set(frame.split) != {'train', 'validation'}:
        raise ValueError('This starter accepts only train and validation rows; no test rows.')
    if not frame[TARGET].isin([0, 1]).all() or frame.duplicated(['id', 'date', 'hour']).any():
        raise ValueError('Check binary labels and duplicate participant-hour rows.')
    if frame.groupby(KEYS).split.nunique().max() != 1:
        raise ValueError('A participant-week spans multiple splits.')
    for _, person in frame.groupby('id'):
        a = person.loc[person.split.eq('train'), 'plan_date']
        b = person.loc[person.split.eq('validation'), 'plan_date']
        if len(a) and len(b) and a.max() + pd.Timedelta(days=7) > b.min():
            raise ValueError('Training and validation weeks overlap or are out of order.')
    train = frame.loc[frame.split.eq('train')]
    medians = {}
    for col in HISTORY + WEARABLES:
        unit = (KEYS + ['hour', 'daytype'] if col == 'daytype_hour_rate_28d'
                else KEYS + ['hour'] if col.startswith('history_') else KEYS)
        medians[col] = float(train.drop_duplicates(unit)[col].median())
    if not all(np.isfinite(list(medians.values()))):
        raise ValueError('A feature has no usable training median.')
    bundle = {'format_version': 1, 'target': TARGET,
              'status': 'Recorded-start development baseline; final test not evaluated.',
              'training_medians': medians, 'versions': versions(), 'models': {}}
    scores = []
    for name in MODEL_NAMES:
        numeric = HISTORY + (WEARABLES if name.endswith('wearables') else [])
        columns = ['hour', 'weekday'] + numeric
        model = make_model(name, numeric)
        with threadpool_limits(limits=2):
            model.fit(prepare_inputs(train, columns, medians), train[TARGET])
        bundle['models'][name] = {'features': columns, 'estimator': model}
        for split in ['train', 'validation']:
            part = frame.loc[frame.split.eq(split)]
            probability = predict_probabilities(bundle, part, name)
            scores.append({'model': name, 'split': split, 'hours': len(part),
                           'start_hours': int(part[TARGET].sum()),
                           'average_precision': average_precision_score(part[TARGET], probability),
                           'brier_score': brier_score_loss(part[TARGET], probability),
                           **weekly_selection_metrics(part, probability)})
        print(f'Trained {name}; validation AP = {scores[-1]["average_precision"]:.6f}', flush=True)
    (root / 'models').mkdir(parents=True, exist_ok=True)
    (root / 'results').mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, root / 'models/recorded_start_baselines.joblib', compress=3)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(root / 'results/model_metrics.csv', index=False)
    manifest = {k: v for k, v in bundle.items() if k != 'models'}
    manifest['model_features'] = {k: v['features'] for k, v in bundle['models'].items()}
    manifest['training_hours'] = len(train)
    manifest['validation_hours'] = int(frame.split.eq('validation').sum())
    manifest['test_hours_evaluated'] = 0
    manifest['source_feature_csv_sha256'] = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    (root / 'models/model_info.json').write_text(json.dumps(manifest, indent=2))
    return bundle, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'predict'])
    parser.add_argument('--data', required=True, help='Path to extracted feature CSV')
    parser.add_argument('--root', default='.', help='Project directory containing models/results')
    parser.add_argument('--model', choices=MODEL_NAMES, default='boosted_wearables')
    parser.add_argument('--output', default='predictions.csv')
    args = parser.parse_args()
    root = Path(args.root)
    if args.action == 'train':
        train_and_save(args.data, root)
    else:
        # Load only this team's trusted saved model; joblib is a pickle-based format.
        bundle = joblib.load(root / 'models/recorded_start_baselines.joblib')
        frame = pd.read_csv(args.data, float_precision='round_trip')
        result = frame[[c for c in ['source_row_id', 'id', 'date', 'plan_date', 'hour'] if c in frame]].copy()
        result['recorded_start_probability'] = predict_probabilities(bundle, frame, args.model)
        result.to_csv(args.output, index=False)
        print(f'Saved {len(result)} probabilities to {args.output}')


if __name__ == '__main__':
    main()
