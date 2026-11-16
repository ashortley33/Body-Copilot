# Four-hour workout-window prediction

This experiment asks: **assuming a nonwalking workout happens tomorrow, which four-hour interval is most likely to contain recorded workout activity?**

It includes the expanded hourly boosted-tree model, a model trained directly for four-hour windows, and two routine baselines. All models use information available through the previous day. This is research code for reproducing chronological daily forecasts, not a deployed recommendation service or a saved production estimator.

## Results

On the same 176 later workout days from 21 people:

| Method | Days with activity inside the window | Coverage |
|---|---:|---:|
| Expanded hourly model, summed into four-hour windows | 103 / 176 | 58.5% |
| Personal usual-hour baseline | 102 / 176 | 58.0% |
| Model trained directly for four-hour windows | 99 / 176 | 56.3% |
| Same 4–8 p.m. window for everyone | 60 / 176 | 34.1% |

![Four-hour comparison](results/direct_four_hour_comparison.png)

Training directly for windows did **not demonstrate improvement**. It corrected 13 previous misses and lost 17 previous successes. The paired participant-bootstrap interval for the difference versus the hourly method is approximately −7.1 to +3.1 percentage points. These dates have been examined during prior development, so the results are exploratory, not untouched final-test evidence.

The conditional score does not measure whether someone will work out. An optional, previously selected weekday-history threshold of 0.42 is reported separately: the new model gives 64 successful workout-window alerts among 197 alerts, covering 64 of the 176 workout days. The previous hourly method gives 65. Missing logs do not prove a person rested.

## Relationship to the team starter

The existing [`Body_Copilot_GitHub_Starter`](../../Body_Copilot_GitHub_Starter/README.md) predicts recorded **activity starts**, uses different features, and reports different evaluation measures. This experiment uses **hourly activity presence** from the original LifeSnaps CSVs. An activity spanning several bins can make several bins positive. These scores are not directly comparable to the starter's average precision or weekly top-three precision. The starter's code, notebook, and saved models are unchanged.

PMData has been audited separately but is not used or trained by this experiment. This repository addition does not claim that any start-time model has achieved the scores above.

## Run from the original data

Use Python 3.12 in a separate environment. The pinned dependencies below are the versions used for this experiment and differ from the team starter's environment.

From this folder:

```bash
python -m pip install -r requirements.txt
python -m unittest test_model -v
python prepare.py --daily /path/to/01_daily_original.csv --hourly /path/to/03_hourly_original.csv --out artifacts/prepared
python run.py --prepared artifacts/prepared --out artifacts/run
python verify_run.py --run artifacts/run
```

Quote paths containing spaces. The two CSVs must be obtained separately; they are not included here. This code expects the original LifeSnaps export schema, not the starter's extracted `recorded_start_features.csv` or PMData. `feature_schema.json` enumerates the numeric measurements. The daily source also needs `id`, `date`, `minutesAsleep`, and `activityType`; the hourly source needs `id`, `date`, `hour`, `bpm`, `steps`, and `activityType`. Activity labels are serialized Python lists, parsed with `ast.literal_eval`.

Preparation builds its own participant mapping and all features from those two original files. It does not require earlier experiment folders or files from the author's computer. Model fitting takes several minutes on a typical laptop and logs progress. Use a new output directory for another run; existing forecast files are not overwritten. Run preparation on a fresh cache directory when inputs change. Cached pickle files should only be loaded from your own trusted preparation run.

Default reproduction dates:

- Earlier evaluation: June 28–September 17, 2021.
- Later evaluation: September 18, 2021–January 21, 2022.
- At each forecast date, refit with **all strictly earlier eligible workout-day examples**. During later evaluation, already elapsed earlier test dates can become training examples. This is daily updating, not one frozen fit.
- Each example's input history remains its own preceding 56 days at most. Older training examples retain their original historical context.

`prepare.py` supports `--first`, `--split`, and `--last` for a different study period. Changing these or the data changes the experiment; the published results only apply to the defaults and original inputs. The fixed common window is chosen from earlier evaluation outcomes only, before reporting later coverage. Both learned models have fixed settings; this script performs no hyperparameter search.

## Definitions and missing data

- A target hour is positive if it contains any activity label other than literal `Walk`, ignoring case and surrounding spaces. Mixed walking/other activity is positive. Hike and Treadmill remain included because the exports do not establish that they are walking.
- An observed hour has positive heart rate and an available step value, or a recorded activity entry. This is a coarse observation proxy, not proof of continuous wear.
- Forecast eligibility requires at least 14 earlier tracked days within 56 days. A tracked day has at least 12 observed hours. Target-day coverage never determines whether a forecast is generated.
- Retrospective scoring and training-day eligibility require at least 22 observed target hours, regardless of the outcome. This leaves 136 earlier and 176 later workout evaluation days. The original sources contain 71 people; the later positive evaluation subset contains 21.
- Candidate windows are `[start, start + 4)` for integer starts 0 through 20. A 2–6 p.m. window includes the 2, 3, 4, and 5 p.m. bins, and excludes 6 p.m. Windows do not cross midnight. Highest score wins; ties select the earliest window.
- The direct model labels a window positive when any observed activity falls inside. A negative requires all four hours observed. Other windows are unknown and excluded from training. It excludes 631 of 8,211 candidate training windows in the original experiment. Overlapping rows are correlated, not additional independent participant-days.
- Missing numerical inputs remain missing with explicit missingness indicators. Missing outcomes are not filled with no-workout labels. Zero activity-minute totals on wholly unobserved daily sensor records are treated as missing, following the established feature preparation.
- Summed hourly scores and direct-window classifier scores are ranking scores, not calibrated probabilities that a workout will occur.

## Features and algorithm

Both learned models have 108 numerical features plus their missingness flags and calendar/time/participant inputs:

- 18 measurements from yesterday, including activity, heart rate, sleep and temperature summaries.
- 54 personal-normal features: median, deviation and observed fraction.
- 27 recent-week features: mean, difference from the recent month and observed fraction.
- 9 causal activity-history features: recent hourly rates, weekday/hour rate, observation fractions, yesterday/last-week flags and time since activity.

The hourly model uses each candidate hour's history. The direct model averages each of the nine history features over the candidate's four hours and represents its midpoint and start. This changes both the target and the history representation; it is not a pure loss-function comparison. Neither model uses age, BMI, HRV/RMSSD, tomorrow's actual sleep, or a work calendar.

Both use `HistGradientBoostingClassifier`: 55 iterations, 10 leaves, learning rate 0.08, minimum leaf size 35, L2 regularization 2, 48 histogram bins, random seed 498, and no early stopping. Hour/window start, weekday and participant are categorical. The models share parameters across people. Performance on entirely new participants has not been established.

## Files and verification

- `prepare.py`: rebuild causal daily and hourly-history features from original sources.
- `model.py`: training, candidate windows, observation-aware labels and window selection.
- `run.py`: chronological daily refits, full local predictions and aggregate comparisons.
- `test_model.py`: synthetic checks for missing observations, positive evidence, interval boundaries and tie-breaking.
- `verify_run.py`: verifies a default-date reproduction against the published counts and strictly earlier fitting dates.
- `feature_schema.json`: exact feature definitions and ordering.
- `results/comparison.csv`: all four methods on both evaluation periods.
- `results/paired_comparison.json`: paired changes and participant-cluster bootstrap intervals from experiment 18.
- `results/verification.json`: original experiment's raw-label and temporal checks.
- `results/export_verification.json`: checks that this portable export reproduces the original preparation and forecasts.

Raw measurements, participant mappings, individual predictions and cached feature tables remain outside GitHub. Aggregate results and the comparison figure are included. `.gitignore` covers the default local artifact paths; keep external data outside the repository when uploading through the browser. The source dataset's existing terms still apply.
