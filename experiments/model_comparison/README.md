# Supplementary: model comparison

Is gradient boosting (HGB) the right choice? We compared it with 13 alternative models and rules. Every model used the same data, features, labels, tuning budget and decision rule, and was scored on the 2022 test period.

| Model | Model 1: daily F1 | Model 2: 3-hour window hit |
|---|---:|---:|
| **HGB (Body Copilot)** | **76.4** | **77.4** |
| Random forest | 77.0 | 76.5 |
| MLP | 76.6 | 77.3 |
| Logistic regression | 76.1 | 76.6 |
| Transformer (raw history) | 75.7 | 70.9 |
| GRU / 1D-CNN (raw history) | 76.0 / 75.6 | 55.7 / 55.4 |
| Weekday rule | 73.1 | 75.6 |
| Always recommend | 61.6 | – |

**Takeaway.** The classical models tie on the daily decision, because the signal is a simple weekly routine. Deep sequence models do much worse at timing, because they learn the average person's schedule rather than each individual's. HGB is kept.

Reproduce with `pip install -r requirements.txt`, then `python develop.py ROUTINE.parquet SENSORS.parquet` followed by `python posthoc.py ROUTINE.parquet SENSORS.parquet`. Results are written to `results/*.csv`.
