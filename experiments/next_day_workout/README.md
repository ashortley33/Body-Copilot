# Body Copilot next-day workout forecast

Both stages use scikit-learn's HistGradientBoostingClassifier. This folder contains the two fitted models, training and prediction code, a synthetic example, and aggregate evaluation results. [Slides and graphs](presentation/) show the evaluated OpenMHC forecast. The project distributes participant-level tables and histories separately.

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

## Model 2 — which four-hour window to issue

`work/experiment_20/build_next_day_model.py` trains the hourly model. The active estimator is previous_day_plus_routine_context.joblib. The trainer also fits the original previous-day-only comparison model. `two_stage.py` constructs the active model's inputs, applies the daily decision and selects the window.

Each candidate hour has one row of 97 features. These are the previous day's 24 hour labels and 24 known flags, 24 target-hour and 7 target-weekday indicators, 16 historical rate/count features, and the target hour's value and known flag seven days earlier. Over 7 and 28 days, history is summarized for the same hour, the hour plus its immediate neighbors, and all hours. Over the last eight matching weekdays, it is summarized for the same hour and nearby hours. Neighboring hours stop at the day's boundaries. Each rate is (recorded workout hours + 0.25) / (known hours + 5). See feature_names.json for the exact fitted column order for both estimators.

The hourly model produces 24 probabilities of recorded exercise, one per clock hour. The pipeline sums the four hourly values for each of 21 possible consecutive four-hour windows, within the day. It picks the earliest window tied for the highest score. The sum ranks windows and is not a window probability.

The combined CLI returns date, probability_recorded_workout, prediction, window_start and window_end_exclusive. The last two fields are integer hours or null. An end value of 24 means the following midnight. The CLI returns the selected interval, while the 24 probabilities are intermediate model outputs. On a daily “no” decision, the hourly model is skipped and both window fields are null.

The example histories are synthetic. The presentation shows a separate observed forecast from the evaluation period.

## Evaluation

On previously examined dates from January through September 2022, OpenMHC provided known daily outcomes for 2,126 of 4,825 person-days. Of the 24 scored participants, 23 had training-period labels. A timing hit means at least one recorded workout hour fell inside the forecast window.

| Measure | Calculation | Score |
| --- | --- | --- |
| Daily classification accuracy | (1,394 true positives + 317 true negatives) / 2,126 labeled days | 80.5% |
| Daily balanced accuracy | Mean of 77.8% workout recall and 94.6% no-workout recall | 86.2% |
| Timing hit rate on correctly identified workouts | 1,130 hits / 1,394 true positives | 81.1% |
| Both stages correct across all workout days | 1,130 hits / 1,791 workout days | 63.1% |
| Fully correct decision across all labeled days, crediting a correct no-workout decision or a timing hit | (317 + 1,130) / 2,126 | 68.1% |
| Timing hit rate if a window is issued on every workout day, bypassing the daily classifier | 1,378 hits / 1,791 workout days | 76.9% |

Always predicting a workout gave 84.2% ordinary accuracy and 50% balanced accuracy. Stage 1 missed 397 recorded workouts and predicted a workout on 18 observed no-workout days. Stage 2 placed 264 correctly identified workouts outside the selected window.

To reproduce the counts, place the separately distributed daily_predictions.csv and score_predictions.parquet in evaluation/. Then run:
```sh
python two_stage.py evaluate evaluation/daily_predictions.csv evaluation/score_predictions.parquet results
```

## Train the models again

Place the separately distributed processed file at `dataset_input/routine_hourly_development.parquet` under this experiment. Run the following in the experiment folder. The first command trains the daily model and writes to retrained/daily. The second trains both hourly models under outputs/experiment_20. The shipped models in the top-level directory remain available for the prediction command above.

```sh
python next_day.py fit dataset_input/routine_hourly_development.parquet retrained/daily
python work/experiment_20/build_next_day_model.py
```

