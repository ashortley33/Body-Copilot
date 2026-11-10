# Body Copilot — shared recorded-start baseline

This is our working baseline for group development. It contains four saved, trained models and code to reproduce their training. The target is whether a Fitbit-recorded activity **starts** within a candidate one-hour window. It is **not yet** the broader activity-occurrence target discussed with Professor Dong.

## Start here

1. Open `Body_Copilot_Team_Start.ipynb` in Google Colab. You can use Colab's **File → Open notebook → GitHub** tab and paste this repository's URL, or download the notebook and upload it to Colab.
2. Run the setup cell to install the recorded package versions.
3. The notebook asks for this repository's ZIP archive. On GitHub, use **Code → Download ZIP**, then select that downloaded ZIP in Colab.
4. Upload `Body_Copilot_Baseline_Data.zip` when asked. This separate file is shared with the team through Google Drive; it is not part of the GitHub repository.
5. Run the prediction cells. They load the already-trained models and reproduce validation AP. Retraining is optional and uses only training rows.

GitHub stores the files; Colab runs the Python code. Opening the notebook does not automatically update the repository. Save your changes to your own branch and submit a pull request so the group can review them.

## What is included

| File | Purpose |
| --- | --- |
| `Body_Copilot_Team_Start.ipynb` | Beginner-friendly Colab entry point |
| `body_copilot.py` | Training, saving, preprocessing, and prediction functions |
| `models/recorded_start_baselines.joblib` | Four fitted estimators, exact feature lists, and training medians |
| `models/model_info.json` | Model status, environment, row counts, and input provenance |
| `results/model_metrics.csv` | Training and validation results |
| `results/export_verification.json` | Comparison with the previously saved validation predictions |
| `FEATURES.md` | Feature definitions and the time cutoff |
| `requirements.txt` | Exact Python package versions used for this export |

## Four saved models

- `logistic_history`: logistic regression with time and personal activity history.
- `logistic_wearables`: the same model type with wearable summaries added.
- `boosted_history`: boosted trees with time and personal activity history.
- `boosted_wearables`: boosted trees with wearable summaries added.

These are development comparisons, not a finalized model selection. The current export reproduces the corrected recorded-start comparison: 32,206 training hours and 12,787 validation hours. No final-test rows are supplied or scored. The model uses each participant's history but shares learned parameters across participants.

The later corrected feature comparison uses **training-median filling**. The earlier seven-day ridge-imputation experiment is a separate experiment; it is not the imputation method in this export. The saved training medians are calculated on unique participant-week or history-context units, not repeated hourly copies.

## Input and output

The supplied data file is an **extracted feature table before median filling**, not raw Fitbit observations. The model requires the named historical feature columns; a raw daily CSV cannot be passed directly to the model. Values may be missing in the supplied historical summaries; prediction fills them with the saved training medians.

One row represents one participant's eligible candidate hour. Predictions are probabilities of recorded starts. A zero outcome means no start was recorded under the data-coverage rule; it does not prove inactivity. Candidate windows begin at hours 6 through 21 (6 a.m. to 10 p.m. coverage), using the existing local timestamps. `weekday` is Monday=0 through Sunday=6.

The saved baseline does not use real calendars, stated preferences, sleep/wake timestamps, or same-Monday-hour history. Weekday/weekend history is included. Hypothetical calendars belong to the separately shared planner demonstration.

AP measures ranking across the pooled validation hours; it is not percent accuracy. `top3_precision` measures recorded starts among up to three selected hours per participant-week, at most one per day. Those selections do not apply calendar constraints. Validation has been reused during model development; it is not an independent final test.

## Local commands (optional)

Use Python 3.12 (exported with 3.12.14) and install dependencies:

```bash
python -m pip install -r requirements.txt
python body_copilot.py predict --data data/recorded_start_features.csv --output predictions.csv
python body_copilot.py train --data data/recorded_start_features.csv
```

Only load saved joblib files from trusted sources. Model persistence depends on compatible Python/package versions; the notebook installs the recorded package versions. If your environment differs, retrain the four baselines in that environment and check the reproduced validation results.

## Group workflow

Keep this baseline unchanged on the main branch until a reviewed change is ready. For each experiment, record the outcome definition, features, model settings, validation observations, and results. Use the same observations for paired comparisons. Agree on the revised activity-occurrence label before rebuilding routine features for that label. Keep final testing reserved until the choices and evaluation rule are fixed.

Suggested contributions: verify the revised outcome label, develop same-weekday routine features, compare wearable inputs, or extend the planner's calendar scenarios. Each contribution should include runnable code, a small result table/example, and a brief explanation.

Keep the large raw dataset, participant-level feature CSV, and course lectures outside the GitHub repository. Share the feature ZIP with the group through Drive. `.gitignore` helps when using Git locally, but browser uploads must also omit those data files. This starter does not grant a new license to the source dataset.
