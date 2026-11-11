"""Verify saved probabilities and validation metrics without retraining."""
from pathlib import Path
import json
import joblib
import numpy as np
from activity_model import read_csv, predict, score

root = Path(__file__).resolve().parent
data = read_csv(root / 'activity_features.csv', ['date', 'plan_date'])
assert set(data.split) == {'train', 'validation'}, 'Final test rows must not enter this experiment.'
validation = data.loc[data.split.eq('validation')]
reference = read_csv(root / 'results/validation_predictions.csv')
metrics = read_csv(root / 'results/model_scores.csv').query("split == 'validation'").set_index('model')
assert validation.source_row_id.to_list() == reference.source_row_id.to_list()
bundle = joblib.load(root / 'models/activity_routine_models.joblib')
report = []
for name in bundle['models']:
    p = predict(bundle, validation, name)
    difference = float(np.max(np.abs(p - reference[name].to_numpy())))
    assert difference <= 1e-12, (name, 'Prediction mismatch', difference)
    result = score(validation, p)
    assert abs(result['average_precision'] - metrics.loc[name, 'average_precision']) <= 1e-12
    assert result['top3_hits'] == metrics.loc[name, 'top3_hits']
    assert result['top3_slots'] == metrics.loc[name, 'top3_slots']
    report.append({'model': name, 'average_precision': result['average_precision'],
                   'top3_hits': result['top3_hits'], 'top3_slots': result['top3_slots'],
                   'max_probability_difference': difference})
print(json.dumps({'verified': True, 'test_rows_scored': 0, 'models': report}, indent=2))
