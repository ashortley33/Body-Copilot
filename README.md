# Body Copilot

SE 498 project: learn personal activity routines and examine whether wearable measurements improve predictions, then connect predictions to a separate calendar-constrained planner.

## Current experiment

The latest work is in [`experiments/weekday_activity`](experiments/weekday_activity). It predicts whether a recorded activity session overlaps a one-hour window. Its six models compare time/history, added weekday routines, and added wearable measurements.

From the repository root, using Python 3.12 where possible:

```sh
python experiments/weekday_activity/unpack_data.py
python -m pip install -r experiments/weekday_activity/requirements.txt
python experiments/weekday_activity/verify_saved_models.py
```

This verifies saved predictions without retraining. The included data cover training and validation only. No API key is needed. Large CSVs are stored as losslessly compressed `.csv.gz` files; the first command restores and checks their exact contents.

Read [`RESULTS.txt`](experiments/weekday_activity/RESULTS.txt) for the findings. In the fixed validation comparison, weekday routines helped both classifiers. Wearables gave mixed results. AP is a ranking metric, not percent accuracy. The final test remains reserved.

## Use in Codex

Choose this private repository and the `codex/weekday-routine-handoff` branch. Send:

> Read AGENTS.md and experiments/weekday_activity/AGENTS.md. Set up the included experiment and run verify_saved_models.py. Confirm that all six saved validation results reproduce, then explain the target, feature comparisons, and results in plain language. Do not change models or evaluate the final test set yet.

The original recorded-start baseline remains in [`Body_Copilot_GitHub_Starter`](Body_Copilot_GitHub_Starter). It has a different prediction target, so do not directly compare its AP with the new session-overlap AP. Its original notebook may still request its separate baseline data CSV.

Keep project data in this authorized private repository. Do not infer real work/school calendars, sitting states, or preferences from low step counts. Simulated calendar scenarios belong to planner evaluation, not prediction ground truth.
