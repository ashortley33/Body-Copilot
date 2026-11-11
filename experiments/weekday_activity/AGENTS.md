# Body Copilot weekday routine experiment

This is Aidan's SE 498 student project. Explain code changes plainly and preserve the student's ability to understand the work.

## First task

Reproduce the saved validation results before changing features or models. From this directory:

```sh
python unpack_data.py
python -m pip install -r requirements.txt
python verify_saved_models.py
```

Use Python 3.12 where possible. The pinned scikit-learn version is required for the saved trusted joblib models. No API key or paid AI inference is needed.

## Scientific constraints

- This experiment predicts whether a trusted recorded activity-session interval overlaps an hour. It is distinct from the earlier recorded-start baseline elsewhere in the project.
- Include recorded walks without imposing a 500/1000-step activity threshold. Do not describe missing logs as proof of inactivity or infer school/work/sitting from low steps.
- All historical features must use information from before the forecast week. Preserve the original within-person chronological train/validation assignments and common eligible rows across comparisons.
- Fit medians and scaling using training data only. Do not impute targets. The final test set is not included and must remain unscored during development.
- AP is not percent accuracy. Compare features within the same target and cohort. Report failed or unfavorable experiments honestly.
- A uses time and prior activity history; B adds same-weekday/hour routine and support count; C adds historical wearable summaries and same-weekday/hour steps. Keep step counts on the wearable side of this comparison.
- Simulated calendars and preferences belong to a separate planner evaluation. They are not real participant information or ground truth for improving measured prediction accuracy.
- No automatic changes to the target, final model selection, or outcome definition. Propose and explain any such change first.
- Preserve baseline code and saved results. Put new experiments in separate folders and change one clearly specified factor at a time.

## Evidence and commands

Read README.md, RESULTS.txt, experiment_protocol.json, and results/model_scores.csv. The final test set was not scored. Validation has been reused for development, so results are exploratory.

To retrain from the supplied feature table:

```sh
python activity_model.py train
python summarize_results.py
```

To rebuild the interval labels and routines from the included prepared inputs first, use `python activity_model.py all`. This reuses the observed weekly wearable summaries in the inputs; it does not reproduce the upstream raw daily-to-weekly extraction.

Never upload participant data to a public repository. This handoff is intended for the existing authorized private project repository.
