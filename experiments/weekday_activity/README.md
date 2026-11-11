# Body Copilot: weekday routine experiment

This folder is ready to use in Codex or a local Python environment. From the repository root, run:

```sh
python experiments/weekday_activity/unpack_data.py
python -m pip install -r experiments/weekday_activity/requirements.txt
python experiments/weekday_activity/verify_saved_models.py
```

The first command restores the losslessly compressed CSVs and checks their hashes. The second installs the pinned dependencies. The third loads the six trained models and verifies the saved validation predictions without retraining or using final-test data. Read AGENTS.md and CODEX_FIRST_TASK.txt before making further model changes.

This folder contains the trained models, runnable Python code, scoped training/validation inputs, extracted features, and audit/results tables. Keep the participant-level data with the authorized project team. This experiment is separate from the previous recorded-start baseline. No files in that baseline were overwritten.

## What changed

The outcome is now **a recorded activity-session interval overlapping an hour**. The old outcome was a session starting during the hour. A 5:40–6:20 p.m. session makes both the 5–6 and 6–7 hours positive in the new experiment. It does not indicate that the person exercised for every minute of those hours. Recorded walks count at any step total. Unrecorded movement is not captured, so this is still a proxy for activity rather than a complete movement detector.

The same model is shared across people. Its inputs include each person's own earlier routines. We do not train seven separate Monday-through-Sunday models.

| Arm | Features | Question |
| --- | --- | --- |
| A | Hour, weekday, same-hour activity rates over 7/28 days, overall 28-day rate, weekday/weekend-hour rate | Existing timing/history baseline on the new outcome |
| B | A plus same-weekday/hour rate over 56 days and number of observations | Do Monday-versus-Tuesday routines help? |
| C | B plus same-weekday/hour mean steps over 56 days, wearable means over 7/28 days, and variability over 14 days | Do wearable measurements add information beyond routine? |

Wearable families are steps, heart rate, resting heart rate, HRV, and sleep duration. Mean steps in the weekly summaries means average daily steps. The new same-weekday/hour step mean is average steps within that specific hour. Both are historical, not measurements from the hour being predicted.

## How routines are calculated

For an upcoming Monday at 6 p.m., look at covered Mondays at 6 p.m. before the forecast week, within 56 calendar days. There are at most eight observations. The feature is `(recorded-activity hours + 3 * broader routine rate) / (observed hours + 3)`. The broader rate is the person's weekday/weekend pattern at that hour, itself smoothed toward their same-hour pattern across days. This avoids treating one Monday as a reliable estimate. No history becomes a training-median fill; the support count stays zero.

Only source hours ending on or before the forecast-week boundary are used. Historical positives also require the activity session to have ended by then. Earlier validation weeks may become history for later validation forecasts, as in a weekly deployment; the fitted classifiers and medians remain fixed from training. This is a within-person chronological evaluation, not a globally chronological or new-person test.

The data do not provide original ingestion times. We assume a session could be available after it ends; the archive's lastModified field is not treated as its original availability time. This experiment does not establish real-time data availability.

## Label quality and missing data

Coverage requires a finite heart-rate value and finite nonnegative steps, following the corrected baseline cohort. Missing data are not turned into activity=0. Candidate hours remain 6 a.m. through 9 p.m. start times, as in the baseline.

The earlier conflicting-event date exclusions remain. Conflicting copies of a log ID are also flagged wherever their possible intervals overlap. Before fitting, we flagged sessions longer than 12 elapsed hours or with more than two hours of unlocalized pause time. These are transparent quality screens, not physiological or exercise thresholds. Eight distinct additional long/paused records were flagged. The archive does not resolve their true duration. The 12-hour screen deserves review if this becomes the final target.

If only questionable intervals overlap an hour, its label is unknown and is excluded. A separate trusted overlapping session can still establish a positive. This excluded 69 additional candidate hours: 67 training and 2 validation. Shorter sessions may still contain pauses, and session overlap does not establish continuous movement.

The observed-only wearable summaries from the corrected prior analysis are retained. Missing summaries use medians fitted on training participant-weeks, or unique training hour/weekday contexts where appropriate. Numeric scaling is fitted on training data for logistic regression. This experiment uses median fills; the earlier daily interpolation examples and ridge-imputation experiments are preserved separately. Targets are never imputed. Original feature gaps remain in activity_features.csv and are filled only for model input.

## Models and evaluation

Six fixed fits: logistic regression and histogram boosted trees for arms A/B/C. No hyperparameter search. Settings are in experiment_protocol.json and activity_model.py. All comparisons use identical eligible rows. Validation includes 12,785 hours from 62 people across 144 participant-weeks. Training includes 32,139 hours. The final test set is absent.

AP measures ranking across all eligible validation hours; it is not accuracy. Constant-score AP is approximately 0.0800 here. Brier score measures probability error (lower is better). Selected-hour precision checks the top three eligible hours per person-week, at most one per day, with deterministic ties by date/hour. Some weeks have fewer than three eligible dates, so there are 425 selections rather than 432. This check has no calendar, duration/travel constraint, or observed adherence.

Participant-level results and 500 paired participant bootstrap resamples are included. The bootstrap preserves each person's repeated rows, but cannot undo repeated validation use or establish final-test performance. Undefined per-person AP when there are no positives is excluded only from individual AP comparisons, never from pooled evaluation.

## Files to use

- `RESULTS.txt`: concise findings and limitations.
- `results/model_scores.csv`: training and validation metrics for all six models.
- `results/paired_comparisons.csv`, `participant_scores.csv`: whether changes are consistent across people.
- `results/model_comparison.png`: chart of ranking and selected-hour results.
- `results/selected_validation_hours.csv`: actual selected hours, probabilities, and outcomes.
- `activity_features.csv`: observed feature table; train and validation only.
- `activity_model.py`: interval audit, label creation, feature calculation, training, loading and prediction.
- `models/activity_routine_models.joblib`: six trained estimators plus training medians. Load only trusted project model files.
- `inputs/`: scoped exercise intervals, covered hourly source records, observed weekly summaries, prior ambiguous-date exclusions.
- `experiment_protocol.json`: decisions recorded before the six fits.
- `results/*audit*`, `forecast_cutoff_checks.csv`, `feature_verification.json`, `run_manifest.json`: exclusions, time-boundary checks, independent feature checks and exact saved-model reproduction.

## Run locally

Use Python 3.12 and the pinned requirements. Run these from the extracted folder:

```sh
python unpack_data.py
python -m pip install -r requirements.txt
python activity_model.py all
python summarize_results.py
```

`all` rebuilds labels/features from the packaged prepared sources and then trains the six models. To retrain from the existing feature table only, use `python activity_model.py train`. The upstream daily-to-weekly extraction is not rerun: its observed summaries are supplied in inputs/cohort_and_observed_wearables.csv. No full BSON download is needed.

This experiment does not infer actual work/school appointments or preferences. Low step counts do not establish sitting or being unavailable. Hypothetical calendar testing remains a separate planner experiment. First confirm the target and success metric with the professor; then freeze a model before any final-test evaluation.
