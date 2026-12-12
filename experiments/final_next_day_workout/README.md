# Final model: two-stage next-day workout forecast

This is the model described in the report. **Model 1** decides whether to send a reminder for tomorrow. If it does, **Model 2** picks a three-hour window and the best hour inside it. Both models are scikit-learn `HistGradientBoostingClassifier`s.

## Run

Use Python 3.12.

```sh
python -m pip install -r requirements.txt
python train.py ROUTINE.parquet SENSORS.parquet retrained          # writes retrained/model.joblib
python forecast.py ROUTINE.parquet SENSORS.parquet PARTICIPANT_ID 2022-03-26 --bundle retrained/model.joblib
python verify.py                                                   # checks retrained/model.joblib
python section3_correlations.py ROUTINE.parquet SENSORS.parquet    # Section 3, training days only
```

For a different training output directory, use `python verify.py --bundle OUTPUT/model.joblib`.
The Section 3 script reports Pearson correlations with the workout-day label. It uses the final model’s seven-day known-day count, smoothed seven-day workout rate, and previous-day label. Each correlation excludes days missing either value in that pair.

`forecast.py` reads only dates before the forecast date. Hours run from 0 to 23; a window of 15–18 means 3 p.m. to 6 p.m. When no reminder is sent, the timing fields are left empty.

## Labels

- A day with any recorded workout hour is a **workout day**.
- A day with no workout is a **likely rest day** if the watch was worn for at least 12 hours (any heart-rate, step or active-energy value counts) and the day falls within the person's recorded workout span.
- All other days stay **unknown** and are not used as targets.

| Period | Dates | Labeled days | People | Workout days |
|---|---|---:|---:|---:|
| Train | through May 21, 2021 | 23,151 | 94 | 8,937 |
| Validation | May 22, 2021 – Jan 5, 2022 | 4,113 | 27 | 1,828 |
| Test | Jan 6 – Sep 11, 2022 | 4,025 | 24 | 1,791 |

## Models

| | Inputs | Trees | Output |
|---|---|---|---|
| **Model 1** | 13 features: tomorrow's weekday, daily labels 1/2/3/7 days earlier, and workout rates and counts over 7/28/56 days and the last 8 same weekdays | 100 (≤ 9 leaves, lr 0.06) | Workout probability; remind if ≥ 0.474 |
| **Model 2** | 97 features per hour: hour and weekday, yesterday's 24 hourly labels, the same hour a week earlier, and hourly workout rates and counts | 120 (≤ 15 leaves, lr 0.08) | Score for each of the 24 hours; best 3-hour sum → window, top hour → best time |

Rates are smoothed so that a short history does not produce extreme values: (workout days + 1) / (known days + 2) for Model 1 and (workout hours + 0.25) / (known hours + 5) for Model 2. Adding sensor features did not help on validation (window hit 67.72% with history only vs. 67.12% with sensors), so both models use workout history only.

## Test results

| Measure | Value |
|---|---:|
| Daily F1 / accuracy | 76.4% / 79.4% |
| Workout days flagged | 1,342 / 1,791 |
| Rest days with a reminder | 380 / 2,234 |
| 3-hour window hit (correctly flagged days) | 77.4% |
| Exact-hour hit (correctly flagged days) | 60.8% |
| All workout days correctly timed | 58.0% |

Full numbers are in `metrics.json`, and cutoff choices are in `validation_cutoffs.csv`.
