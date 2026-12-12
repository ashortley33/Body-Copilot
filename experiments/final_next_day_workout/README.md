# Body Copilot final next-day reminder model

This release predicts whether to recommend a workout time tomorrow. When the daily model recommends a reminder, the timing model returns a contiguous three-hour window and one preferred hour within it. Both estimators are stored in `model.joblib` in the separately supplied model ZIP. Extract the bundle beside `forecast.py` or generate it locally with the training command below.

## Model architecture

[Follow a prediction through both models in two GitHub-rendered diagrams](architecture/FITTED_TREES.md).

The fitted daily ensemble has 100 trees with 9 leaves each. The hourly ensemble reuses the same 120 trees with 15 leaves each for all 24 candidate hours. These diagrams show actual split thresholds and leaf scores for a synthetic routine.

![Daily classifier with fitted trees and a worked example](architecture/Model_1_Fitted_Trees.svg)

![Hourly classifier with fitted trees and a worked example](architecture/Model_2_Fitted_Trees.svg)

### Reminder workflow

![Model 1 uses 13 history features to estimate tomorrow's workout probability and decide whether to send a reminder.](architecture/Model_1_Workout_Day.png)

![Model 2 scores 24 hours, selects a three-hour window, and chooses its best hour.](architecture/Model_2_Workout_Time.png)

## Run a forecast

Use Python 3.12. From the extracted model directory run the following commands, replacing PARTICIPANT_ID with a participant ID in your data.

```sh
python -m pip install -r requirements.txt
python verify.py
python forecast.py Body_Copilot_Final_Hourly.parquet Body_Copilot_Final_Hourly.parquet PARTICIPANT_ID 2022-03-26
```

The same file is passed twice because it contains both the original workout and sensor columns. The original routine and sensor parquets can also be passed separately in that order. The loader rebuilds features from original hourly observations and reads only dates before the forecast date. With no prior rows for the ID it returns a cold-start prediction and reports zero history days. The training evaluation covers participants with varying amounts of history. Cold-start performance has not been evaluated separately.

Hours run from 0 to 23 on the dataset's calendar. An output window from 15 to 18 covers 3 p.m. up to 6 p.m. A no-reminder decision leaves the timing fields empty. The workout probability is a tree-model estimate. The release uses the validation-selected cutoff of 0.474199, and does not fit a separate probability calibrator.

## How labels and histories work

The input files match one to one on participant, date, and hour. Together they cover 923,904 hours, 38,496 stored person-days and 96 participants. Every stored day has 24 rows. Calendar gaps stay missing.

* A positive recorded hour makes the day a workout day. A day with 24 observed zero workout hours remains an observed rest day.
* For a day without a positive workout, the model infers rest when at least 12 distinct hours contain an observed heart-rate, watch-step or active-energy value and the day falls inside the person's recorded workout span. A recorded zero sensor value counts as an observation. This three-channel wear measure is derived from the supplied files.
* On an inferred rest day, previously unknown workout hours receive an inferred zero only where wear was observed. Unworn hours stay unknown. A daily rest label is an inference about recorded exercise.
* Training targets may use confirmation through the end of training. Validation targets may use confirmation through the end of validation. Score targets use confirmation through the end of scoring. At forecast time, historical inferred rest days enter the features only when the confirming workout has already happened. Feature generation never uses target-day wear or target-day workouts.
* The final hourly table contains original and revised labels, three sensor channels, hourly wear, daily wear count and an inferred-rest flag. Daily fields repeat across 24 rows. The revised labels are outcomes for evaluation. Use the forecasting code to reconstruct the history available on each date.

| Period | Dates | Stored days | Labeled days | People with labels | Workout days | Original rest days | Inferred rest days |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | Through May 21, 2021 | 28,859 | 23,151 | 94 | 8,937 | 690 | 13,524 |
| Validation | May 22, 2021 to Jan 5, 2022 | 4,812 | 4,113 | 27 | 1,828 | 150 | 2,135 |
| Score | Jan 6 to Sept 11, 2022 | 4,825 | 4,025 | 24 | 1,791 | 335 | 1,899 |

Dongchan reports 3,986 scored days. His README describes a separate daily wear file. This release uses the available three-channel proxy, preserves existing observed labels and evaluates workouts across all 24 hours. A row-by-row match against his final labels has not been verified.

## Model selection

The daily classifier receives 13 weekday and workout-history features. The hourly classifier receives 97 features describing the candidate hour, weekday, previous day's 24 hourly labels and observation flags, and prior hourly rates and counts. Both are histogram gradient-boosted trees. The daily inclusion threshold determines whether the hourly stage recommends a time. The window maximizes the sum of three consecutive hourly scores. Ties go to the earliest start, then the earliest hour within the window.

Both stages were fit with and without eight additional sensor features derived from yesterday's steps and active energy, channel coverage and the preceding 28-day personal mean. Validation workout-day timing hit rates were 67.72% for history and 67.12% with sensors. With the selected timing model, validation timing-adjusted reminder F1 was 51.29% for the history-based daily gate and 50.99% with sensors. The daily sensor model did slightly better on ordinary validation day F1, 70.93% versus 70.44%.

The daily selection objective was twice the number of correctly timed reminders divided by the number of reminders plus the number of actual workout days. It gives equal weight to success per reminder and coverage of workouts. Each gate candidate used its own validation cutoff. The bundle uses history alone for both predictors. Watch observations still determine which past days can count as rest. The choice of objective is a product decision. Validation results for other cutoffs are in `validation_cutoffs.csv`.

## Evaluation

The two policies below were scored on the identical revised outcomes. Earlier project work examined this calendar period. This is a chronological comparison with a frozen model and a previously used evaluation period.

| Measure | Previous pipeline | Final pipeline |
|---|---:|---:|
| Daily workout F1 | 63.6% | 76.4% |
| Daily accuracy | 60.4% | 79.4% |
| Workout days flagged | 1,394 of 1,791 | 1,342 of 1,791 |
| Rest days receiving a reminder | 1,196 of 2,234 | 380 of 2,234 |
| Three-hour hits among correctly flagged workouts | 1,085 / 1,394 (77.8%) | 1,039 / 1,342 (77.4%) |
| Successful windows per reminder sent | 41.9% | 60.3% |
| All workout days successfully timed | 60.6% | 58.0% |
| Successful window or correctly silent rest day | 52.7% | 71.9% |

The final model's exact-hour hit rate was 60.8% among correctly flagged workouts. A personal weekday routine baseline reached 73.1% daily F1 and 53.9% coverage of all workouts on the revised labels. Providing a window every day covered 73.3% of workouts and produced a successful window on 32.6% of all reminders. The final model's daily F1 gain over the previous model was 12.8 percentage points, with a paired participant-bootstrap 95% interval of +6.0 to +20.7 points. These intervals reflect participant variation in this score period and use 10,000 resamples.

## Reproduce the release

```sh
python train.py ROUTINE.parquet SENSORS.parquet retrained
python export_labels.py ROUTINE.parquet SENSORS.parquet Body_Copilot_Final_Hourly.parquet
```

To reproduce the comparison to the previous release, supply its saved three-hour `evaluation/forecasts.csv`. The previous forecasts are optional for training and inference.

```sh
python compare_previous.py ROUTINE.parquet SENSORS.parquet PREVIOUS_FORECASTS.csv retrained
```

The two uploaded files' SHA-256 hashes, fitted feature selections, validation comparisons, confusion counts, baselines and bootstrap intervals are in `metrics.json`. Paired comparisons appear in `previous_comparison.json`. The serialized bundle records the ordered selected feature names. Training also verifies predictions from the reloaded bundle against batch scoring on ten sample dates.
