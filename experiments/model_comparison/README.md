# Model comparison (paper Table 1)

Why gradient boosting? Before the test period, we compared Body Copilot with other models on the same days, using five rolling, time-ordered cross-validation folds. Every timing model runs behind the same Model 1 decision.

| Model | Daily F1 (%) | Window hit (%) | Size (M1 / M2) |
|---|---:|---:|---|
| **HGB (ours)** | **70.7** | **68.9** | **1,700 / 3,480 nodes** |
| Random forest | 70.7 | 68.8 | 256,688 / 150,292 nodes |
| Logistic regression | 70.3 | 68.3 | 24 / 98 weights |
| SVM | 70.7 | – | – |
| MLP | 70.7 | – | – |
| Transformer | 70.2 | 50.1 | – |
| 1D-CNN | – | 48.4 | – |
| GRU | – | 41.1 | – |
| Personal weekday rule | 66.2 | 64.3 | rule |
| Busiest-past-hours rule | – | 65.0 | rule |
| Random | 61.2 | 24.0 | – |

- **Daily decision:** the learned models tie at about 70% F1, about 4 points above the weekday rule.
- **Timing:** HGB, random forest and logistic regression, all using the same 97 features, tie at 68–69%. Transformer, 1D-CNN and GRU models reading the raw 56-day × 24-hour history reach only 41–50%, below the simple rules.
- **Why HGB:** among the tied models, HGB uses about 150× (daily) and 43× (hourly) fewer tree nodes than random forest. Unlike logistic regression, it handles missing values without imputation.

## Reproduce

Put the two OpenMHC-XS files produced by `notebooks/preprocessing.ipynb` in `../../data/` as `routine_hourly_development.parquet` and `openmhc_hourly_sensor_values_development.parquet`, then run:

```sh
pip install -r requirements.txt
python develop.py ../../data/routine_hourly_development.parquet ../../data/openmhc_hourly_sensor_values_development.parquet   # tuning + 5 rolling CV folds, writes frozen.json
python posthoc.py ../../data/routine_hourly_development.parquet ../../data/openmhc_hourly_sensor_values_development.parquet
python neurips_data.py                               # Table 1 numbers -> results/neurips/cv_scores.csv, cost.csv
```
