# Body Copilot next-day workout forecast

Both stages use scikit-learn’s HistGradientBoostingClassifier and the original OpenMHC-XS recorded workout labels. This branch includes the fitted estimators, training and prediction code, a synthetic input example, and aggregate evaluation results.

[Class presentation with speaker notes](presentation/Body_Copilot_Three_Hour_Class_Presentation.pptx). The other slides and figures in the presentation folder document the earlier four-hour experiment.

## Run a forecast

From `experiments/next_day_workout`, use Python 3.12 and run:

```sh
python -m pip install -r requirements.txt
python two_stage.py predict 2022-03-26 example_history.json
```

A forecast accepts a target date and one person's history. The JSON object maps dates before the target to arrays of exactly 24 hourly values, in order from midnight (index 0) through 11 p.m. (index 23). A 1 means a recorded workout, a 0 means observed with no recorded workout, and null means unknown. Missing dates stay unknown. Only the previous 56 calendar days contribute. The code rejects a date on or after the target.

## Model 1 — whether a workout will be recorded

`next_day.py` implements training and standalone inference. The standalone predictor takes the target date and a date-to-daily-label mapping. The combined predictor constructs those daily labels from hourly inputs. Any recorded workout hour makes the day positive. A day is negative when all 24 hours are observed and zero. Every other day is unknown.

The model receives one row of 13 features. Monday is weekday 0 and Sunday is 6. The row contains the target weekday, four daily labels at lags of 1, 2, 3 and 7 days, known-day counts and workout rates for the previous 7, 28 and 56 days, and a count and rate over the previous eight matching weekdays. Rates use (positive days + 2 × training prevalence) / (known days + 2). The standalone output contains date, probability_recorded_workout and prediction. A probability at or above 0.9069461699051575 gives “yes”.

```sh
python next_day.py predict model.joblib 2022-03-26 example_daily_history.json
```

## Model 2 — which three-hour window and hour to recommend

`work/experiment_20/build_next_day_model.py` trains the hourly model. The active estimator is previous_day_plus_routine_context.joblib. The trainer also fits the original previous-day-only comparison model. `two_stage.py` constructs the active model's inputs, applies the daily decision and selects the window.

Each candidate hour has one row of 97 features. These are the previous day's 24 hour labels and 24 known flags, 24 target-hour and 7 target-weekday indicators, 16 historical rate/count features, and the target hour's value and known flag seven days earlier. Over 7 and 28 days, history is summarized for the same hour, the hour plus its immediate neighbors, and all hours. Over the last eight matching weekdays, it is summarized for the same hour and nearby hours. Neighboring hours stop at the day's boundaries. Each rate is (recorded workout hours + 0.25) / (known hours + 5). See feature_names.json for the exact fitted column order for both estimators.

The hourly model produces 24 scores for the target day. The pipeline adds the scores for each of the 22 consecutive three-hour windows and selects the largest sum. It recommends the hour with the largest individual score within that window. Ties at either step go to the earliest start.

The forecast returns the date, daily probability, yes/no decision, window start, exclusive end and recommended hour. A recommended hour of 16 means 4 to 5 pm. An exclusive end of 24 means midnight at the end of the target day. A daily no gives null for all three timing fields.

Output for the synthetic history bundled in this repository

```json
{"date":"2022-03-26","probability_recorded_workout":0.998328340155972,"prediction":"yes","window_start":15,"window_end_exclusive":18,"recommended_hour":16}
```

The class presentation uses a separate forecast from the evaluation period.

## Evaluation on OpenMHC-XS

The fitted estimators use the original OpenMHC-XS workout labels and one person's prior workout history. The training input is dataset_input/routine_hourly_development.parquet. Validation ends January 5, 2022. Scoring covers January 6 to September 11, 2022. The same 2,126 labeled days and 24 participants were used for both window lengths. The date range has been used for earlier development comparisons.

A window hits if any of its three hourly labels is a recorded workout. The recommended hour has its own diagnostic result. A window containing missing observations and no recorded workout is unknown unless all three hours are observed. Every correctly flagged workout day in this evaluation had a known window outcome.

| Measure | Result |
| --- | --- |
| Daily accuracy | 1,711 / 2,126 = 80.5% |
| Daily workout F1 | 0.870 |
| Three-hour hit rate on correctly flagged workout days | 1,085 / 1,394 = 77.8% |
| Exact recommended-hour hit rate on those days | 852 / 1,394 = 61.1% |
| Both stages correct across all workout days | 1,085 / 1,791 = 60.6% |
| Correct rest-day call or correctly timed workout | 1,402 / 2,126 = 65.9% |

On 233 correctly flagged workout days, a different hour inside the three-hour window contained exercise while the recommended hour did not. All 233 count as successful forecasts. The previous four-hour decision rule covered 1,130 of the same 1,394 flagged workout days.

Place the separately distributed daily_predictions.csv and score_predictions.parquet in evaluation/. The following command regenerates the per-day forecasts and counts from the OpenMHC-XS model scores.

```sh
python two_stage.py evaluate evaluation/daily_predictions.csv evaluation/score_predictions.parquet results
```

## Train the models again

Place the separately distributed OpenMHC-XS processed table at `dataset_input/routine_hourly_development.parquet`, then run the following from this experiment directory. The first command trains the daily model and writes to retrained/daily. The second trains both hourly models under outputs/experiment_20. The shipped models in the top-level directory remain available for the prediction command above.

```sh
python next_day.py fit dataset_input/routine_hourly_development.parquet retrained/daily
python work/experiment_20/build_next_day_model.py
```

