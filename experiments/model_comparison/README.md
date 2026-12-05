# Model exploration and comparison

This study compares the release models in [`final_next_day_workout`](../final_next_day_workout/README.md) with 7 other daily model families plus a retuned HGB, 3 other hourly families plus a retuned HGB, 3 rule baselines, and 3 sequence models trained on raw history. It covers which models were tried, their pros and cons, accuracy distributions and robustness. The release (`model.joblib`, `metrics.json`, existing results) is not modified.

## Main findings

1. **No model clearly beats the release model.** On the daily stage, random forest, k-NN, MLP, SVM, logistic regression and a retuned HGB are within 0.6 points of the release model on timed reminder F1. This holds both in paired rolling CV (mean per-fold difference −0.6 to +0.1; none better in more than 3 of 5 folds) and post-hoc. Every one of their 95% paired-bootstrap intervals includes zero. On the hourly stage no model is better either. Random forest and logistic regression are slightly worse post-hoc (about −0.7 and −0.6, intervals just below zero).
2. **Some models are consistently worse.** Gaussian naive Bayes (−2.7 points in CV, worse in 5/5 folds; −2.7 [−5.6, −0.2] post-hoc), the weekday rules and always-recommend are worse in every CV fold and lower post-hoc. Naive Bayes is also poorly calibrated (Brier 0.25 vs 0.15). The decision tree is only slightly worse: −0.4 in CV, better in 2 of 5 folds, and −0.7 [−1.4, −0.1] post-hoc.
3. **Sequence models on raw history learned the daily decision but not the timing.** Their daily heads are about one point behind on timed F1: −0.6 to −1.2 in CV, never better than the release in CNN or GRU folds, and inside the post-hoc interval. Their hourly heads are much worse: 3-hour window hit on workout days in CV is 38–46% vs 65%. End to end, the best one (the Transformer) is 6.1 points below the release model post-hoc ([−12.0, −1.3]) and 13 points below in CV. With 56 days of history and about 23k training days, the hand-built routine features carry the timing signal that these networks did not learn within the training budget used here (see Limitations).
4. **Robustness is limited by participants, not by the model.** Timed F1 moves by about 3 points (SD) across the 5 CV time blocks for every model. The per-participant spread is much wider: for the release model, daily F1 has a median of 0.66 and an interquartile range of 0.11–0.81 over 21 participants. The same people are hard for every model. Per-person daily F1 has a Spearman correlation of at least 0.92 between any two models, and 4 participants are below F1 0.2 in all 13 models. Per-person F1 also tracks the always-recommend F1 (ρ ≥ 0.92), which is a proxy for how often the person works out.

## Rules this study follows

- **The same labels and features as the release.** `common.py` imports `make_table`, `score`, `choose_cut`, `window_truth`, `bootstrap`, `select_window` and the feature code from the release. Labels are never rewritten. CV folds call the release `outcomes()` with fold-specific split dates, and this is verified to reproduce the release labels exactly. The 13 daily and 97 hourly history features are used.
- **The same decision rule for every model.** The cutoff is the `choose_cut` maximum of timed reminder F1 on the validation split, exactly as in the release. The timing rule is the release's `select_window`. Daily F1 at each model's own max-F1 cutoff is also reported (`max_f1_at_own_cutoff`).
- **Selection uses only data up to 2022-01-05.** The model is fit on dates through 2021-05-21, and configurations and cutoffs are chosen on 2021-05-22 to 2022-01-05. Everything is then frozen in [`frozen.json`](frozen.json): configurations, cutoffs, input SHA-256, model-file SHA-256, package versions and seeds.
- **The score period (2022-01-06 to 2022-09-11) is post-hoc.** `posthoc.py` reads only `frozen.json`. It refuses to run if any input or model hash changed. The period was already viewed in earlier project work, so these results are labeled "post-hoc, already-viewed period".
- **Parity gates.** The release settings reproduce the release validation cutoff (0.474199) and timed F1 (51.29%) exactly. In the score period they reproduce the release confusion counts (tp 1342, fp 380, timed 1039). The weekday-baseline and always-recommend rows also match `metrics.json` exactly.
- **No participant-level data is committed.** Per-person results use shuffled labels (Person 1..N, mapping not saved), without day counts. They are computed only for people with at least 20 labeled days and at least 5 workouts (21 of 24 people in the score period). Data, caches and fitted models live in `data/` (git-ignored).

## Models

Every model gets the same inputs and the same budget: 6 configurations, chosen on the validation split. The sequence models use 2 configurations × 3 seeds.

| Stage | Model | Pros | Cons |
|---|---|---|---|
| Daily (13 features) | **Release HGB (frozen config)** | Best or tied on AP, ROC-AUC and Brier. Fast. Handles missing lags natively. | Not interpretable from a single tree. Has a few hyperparameters. |
| | HGB, retuned | Same family as the release. The tuned learning rate (0.12) changes almost nothing. | Shows that retuning is not worth it. |
| | Random forest | Ties the release. Robust with little tuning. | 257k nodes in about 300 trees, so a large file. 4× slower inference. |
| | Logistic regression | 24 weights, fully explainable, near-tied (−0.6 post-hoc, interval includes 0). | Needs imputation and scaling. Linear, so it misses interactions. |
| | Decision tree | One small tree (157 nodes) that can be drawn in full. | Slightly worse (−0.4 CV, −0.7 [−1.4, −0.1] post-hoc). |
| | k-nearest neighbors | Simple. Ties the release on timed F1. | Stores every training day. About 150× slower inference. Sensitive to scaling. |
| | SVM (RBF) | Ties on timed F1. | Ranks days worse (AP 77 vs 84, ROC-AUC 82 vs 86 post-hoc). 38 s to train. Slowest inference. |
| | Gaussian naive Bayes | Tiny and instant. | Feature-independence assumption breaks (rates and counts are correlated). Worst calibration. Significantly worse. |
| | MLP (2 hidden layers) | Ties the release. | Needs scaling. Less interpretable. One sklearn seed was used, so seed sensitivity was not measured. |
| | Weekday routine rule | No training, easy to explain. | Up to 3.5 points behind on daily F1. |
| | Always recommend | Highest coverage (73%). | Only 33% of reminders succeed. |
| Hourly (97 features, gated by the release daily model) | **Release HGB** | Tied for best CV window hit with the RF and the retuned HGB. Small (3.5k nodes). | 90 ms per 1,000 days to score 24 hours. |
| | Random forest | Ties on CV. | Slightly worse post-hoc (−0.7 [-1.2, -0.2]). 150k nodes. |
| | Logistic regression | 98 weights. Fast. | −0.6 [-1.3, -0.0] post-hoc. |
| | MLP | Ties on timed F1. | Lowest exact-hour hit among the learned models in CV. |
| | Weekday same-hour rule | Transparent. | 7 points lower window hit in CV. |
| End to end, raw 56 × 24 history | 1D-CNN, GRU, Transformer | Learn from raw labels, observed and wear grids with no feature engineering. Daily heads come close to the release. | Timing is far worse. Results vary a lot between seeds (some CNN and GRU seeds collapsed). About 1–3.5 minutes to train each. The Transformer is best of the three but still −6 points. |

## Results

Values are percentages. CV figures are the mean ± SD over 5 rolling-origin folds inside development. The CV Δ is the mean paired per-fold difference in timed F1 against the release model, with the number of folds in which the model was better. The post-hoc Δ is the observed difference, with a 95% interval from the paired participant bootstrap (10,000 resamples, the same draws for every model). Full metric sets are in `results/`: daily F1, AP, ROC-AUC, Brier, balanced accuracy, conditional 3-hour window hit, exact-hour hit, coverage, reminder success and timed F1.

### Model 1, daily (timing from the release hourly model)

| Model | CV daily F1 | CV AP | CV ROC-AUC | CV timed F1 | CV Δ timed F1 vs release (folds better) | Validation timed F1 | Post-hoc timed F1 | Post-hoc Δ vs release [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting (tuned) | 70.9 ± 1.5 | 76.1 ± 1.9 | 80.3 ± 1.5 | 48.8 ± 2.8 | +0.1 (3/5) | 51.5 | 59.1 | −0.0 [-0.8, +1.4] |
| Release HGB (frozen config) | 70.7 ± 1.8 | 76.1 ± 1.9 | 80.3 ± 1.7 | 48.7 ± 2.6 | reference | 51.3 | 59.2 | reference |
| Random forest | 70.7 ± 1.7 | 76.2 ± 2.2 | 80.3 ± 1.7 | 48.6 ± 2.8 | −0.0 (3/5) | 51.6 | 59.6 | +0.4 [-0.3, +1.6] |
| MLP (2 hidden layers) | 70.7 ± 1.4 | 75.8 ± 1.8 | 80.1 ± 1.3 | 48.6 ± 3.2 | −0.0 (2/5) | 51.6 | 59.0 | -0.1 [-1.3, +1.4] |
| SVM (RBF) | 70.7 ± 1.3 | 71.8 ± 1.6 | 77.6 ± 1.0 | 48.5 ± 3.2 | -0.2 (2/5) | 51.8 | 58.9 | -0.3 [-1.0, +0.7] |
| k-nearest neighbors | 70.2 ± 1.5 | 75.6 ± 2.3 | 79.7 ± 1.5 | 48.3 ± 3.2 | -0.4 (2/5) | 51.7 | 59.3 | +0.1 [-0.9, +1.3] |
| Decision tree | 70.3 ± 1.2 | 74.2 ± 1.9 | 79.1 ± 1.8 | 48.2 ± 2.7 | -0.5 (2/5) | 51.5 | 58.4 | -0.7 [-1.4, -0.1] |
| Logistic regression | 70.3 ± 1.4 | 75.8 ± 2.6 | 79.8 ± 2.1 | 48.1 ± 3.0 | -0.6 (1/5) | 51.1 | 58.6 | -0.6 [-2.1, +1.4] |
| Transformer encoder (daily head) | 70.2 ± 1.2 | 74.4 ± 2.6 | 79.5 ± 1.2 | 48.0 ± 3.6 | -0.6 (2/5) | 51.4 | 58.1 | -1.0 [-4.1, +1.8] |
| GRU (daily head) | 69.2 ± 2.3 | 73.7 ± 3.2 | 78.6 ± 2.0 | 47.5 ± 2.7 | -1.1 (0/5) | 50.5 | 58.4 | -0.8 [-3.1, +1.0] |
| 1D-CNN (daily head) | 69.4 ± 1.5 | 71.7 ± 2.5 | 77.7 ± 1.7 | 47.4 ± 3.1 | -1.2 (0/5) | 50.0 | 57.9 | -1.2 [-3.6, +0.9] |
| Gaussian naive Bayes | 68.0 ± 1.6 | 74.6 ± 2.6 | 77.8 ± 2.3 | 46.0 ± 2.6 | -2.7 (0/5) | 49.4 | 56.5 | -2.7 [-5.6, -0.2] |
| Weekday routine rule | 66.2 ± 3.6 | 68.6 ± 2.4 | 74.6 ± 1.8 | 45.0 ± 4.2 | -3.6 (0/5) | 47.8 | 57.9 | -1.3 [-2.7, -0.3] |
| Always recommend | 61.2 ± 2.4 | 44.2 ± 2.4 | 50.0 ± 0.0 | 39.8 ± 3.5 | -8.9 (0/5) | 41.7 | 45.1 | -14.0 [-21.0, -7.3] |

### Model 2, hourly (gated by the release daily model; cutoff re-chosen for each timing model)

| Model | CV 3-h window hit, all workout days | CV exact hour | CV timed F1 | CV Δ timed F1 vs release (folds better) | Validation timed F1 | Post-hoc timed F1 | Post-hoc Δ vs release [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Release HGB (frozen config) | 65.0 ± 4.7 | 48.7 ± 4.0 | 48.7 ± 2.6 | reference | 51.3 | 59.2 | reference |
| HistGradientBoosting (tuned) | 65.2 ± 4.2 | 48.7 ± 4.1 | 48.6 ± 2.3 | -0.1 (2/5) | 51.5 | 58.4 | -0.7 [-1.8, +1.2] |
| Random forest | 65.0 ± 4.1 | 49.2 ± 3.3 | 48.6 ± 2.0 | -0.1 (2/5) | 51.3 | 58.5 | -0.7 [-1.2, -0.2] |
| MLP (2 hidden layers) | 64.5 ± 3.5 | 45.5 ± 3.2 | 48.3 ± 1.9 | -0.4 (1/5) | 50.3 | 59.1 | -0.1 [-2.3, +1.9] |
| Logistic regression | 64.2 ± 3.5 | 48.9 ± 3.3 | 48.0 ± 1.8 | -0.6 (2/5) | 50.8 | 58.5 | -0.6 [-1.3, −0.0] |
| Weekday same-hour rule | 57.5 ± 4.3 | 45.1 ± 3.8 | 45.2 ± 2.8 | -3.5 (0/5) | 47.0 | 57.7 | -1.4 [-3.4, +0.1] |
| Transformer encoder (hourly head) | 45.9 ± 10.1 | 28.3 ± 5.9 | 34.3 ± 7.4 | -14.3 (0/5) | 42.0 | 54.1 | -5.1 [-8.3, -1.9] |
| 1D-CNN (hourly head) | 43.8 ± 5.2 | 27.9 ± 3.7 | 33.1 ± 4.7 | -15.6 (0/5) | 35.4 | 42.4 | -16.7 [-34.7, -3.9] |
| GRU (hourly head) | 37.9 ± 3.3 | 22.9 ± 6.2 | 28.3 ± 2.2 | -20.4 (0/5) | 36.4 | 42.6 | -16.5 [-33.4, -4.4] |

### End to end: the release two-stage model vs. sequence models using their own two heads

| Model | CV daily F1 | CV 3-h window hit, flagged workouts | CV coverage | CV timed F1 | CV Δ timed F1 vs release (folds better) | Validation timed F1 | Post-hoc timed F1 | Post-hoc Δ vs release [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release HGB (frozen config) | 70.7 ± 1.8 | 68.9 ± 4.8 | 52.9 ± 4.5 | 48.7 ± 2.6 | reference | 51.3 | 59.2 | reference |
| Transformer encoder | 69.2 ± 3.8 | 51.3 ± 10.3 | 37.7 ± 8.6 | 35.5 ± 7.1 | -13.2 (0/5) | 43.0 | 53.0 | -6.1 [-12.0, -1.3] |
| 1D-CNN | 67.3 ± 2.9 | 50.1 ± 5.6 | 34.1 ± 4.6 | 33.7 ± 3.5 | -15.0 (0/5) | 36.0 | 42.3 | -16.8 [-34.3, -4.0] |
| GRU | 68.5 ± 2.3 | 42.9 ± 3.9 | 29.6 ± 2.7 | 29.4 ± 2.7 | -19.3 (0/5) | 36.7 | 42.5 | -16.7 [-33.9, -3.7] |

In the post-hoc period, the weekday rule with its own timing ("as in train.py") scores 57.2 (−2.0 [−4.5, −0.5]) and always-recommend scores 45.1. Sequence-model numbers are averages over 3 seeds. The seed SD is in the CSVs.

### Cost

Training time is one fit on the release training split, on an 8-core laptop CPU. Inference is the time to score 1,000 days; hourly models score 24 rows per day.

| Stage | Model | Selected config | Train (s) | Inference (ms / 1,000 days) | Size |
|---|---|---|---:|---:|---|
| daily | Logistic regression | C = 1 | 0.03 | 0.3 | 24 weights |
| daily | Decision tree | depth 8, leaf ≥ 200 | 0.03 | 0.1 | 1 tree, 157 nodes |
| daily | Random forest | sqrt features, leaf ≥ 20 | 0.62 | 6.3 | 300 trees, 256,688 nodes |
| daily | HistGradientBoosting (tuned) | release settings with learning rate 0.12 | 0.23 | 1.4 | 100 trees, 1,700 nodes |
| daily | k-nearest neighbors | k = 200 | 0.01 | 213.3 | 23,151 stored days |
| daily | SVM (RBF) | C = 3, gamma = scale | 37.96 | 348.5 | 11,040 support vectors |
| daily | Gaussian naive Bayes | var_smoothing 1e-9 | 0.01 | 0.5 | 92 means/variances |
| daily | MLP | (64, 32), alpha 1e-4 | 0.57 | 0.5 | 3,649 weights |
| hourly | Logistic regression | C = 0.001 | 1.81 | 11.1 | 98 weights |
| hourly | Random forest | 30% features, leaf ≥ 100 | 23.66 | 35.6 | 100 trees, 150,292 nodes |
| hourly | HistGradientBoosting (tuned) | release settings with learning rate 0.15 | 9.61 | 89.9 | 120 trees, 3,480 nodes |
| hourly | MLP | (64, 32), alpha 1e-3 | 11.72 | 9.5 | 8,385 weights |
| end to end | 1D-CNN | width 64, lr 1e-3 | 196 | 528 | 64,281 weights |
| end to end | GRU | width 32, lr 1e-3 | 50 | 23 | 11,001 weights |
| end to end | Transformer encoder | width 64, lr 1e-3, 2 layers, 4 heads | 200 | 89 | 76,953 weights |

The release daily and hourly HGB settings train in about 0.3 s and 8 s.

## Robustness and distributions

- **Across time:** `results/figures/cv_daily.png`, `cv_hourly.png` and `cv_end_to_end.png` show each fold as a dot with the mean ± SD. The fold blocks are in `results/cv_blocks.csv`. Each block has about 2,700 labeled days and 25–39 people.
- **Across participants (post-hoc):** `results/figures/posthoc_people_*.png` shows one dot per participant. Per-person means are unweighted, so they differ from the pooled numbers above. A person's window hit is shown only when at least 5 of their workout days were flagged. In every model a few participants sit near F1 = 0: low-activity people for whom the gate rarely fires.
- **Paired bootstrap (post-hoc):** `results/figures/posthoc_bootstrap_*.png` and `results/posthoc_bootstrap.csv` resample participants with the same draws for every model. They give the 95% interval of each model's difference from the release model and the share of resamples in which it is better.
- **Across seeds:** for the sequence models, `validation_results.csv` and `posthoc_results.csv` report the SD over 3 seeds, and `validation_grid.csv` lists every seed.

## Limitations

- **Tuning overlaps CV.** Configurations were tuned on the validation split (2021-05-22 to 2022-01-05). That overlaps the test blocks of CV folds 4–5, and folds 1–3 fit on data before it. The CV therefore measures stability over time of already-chosen configurations, not an untouched estimate.
- **The score period is post-hoc.** It was viewed in earlier release work.
- **How CV folds are built.** Fold k fits on dates before block k−1, chooses the cutoff on block k−1, and tests on block k without refitting on block k−1. Each fold refits the release timing model and refits every model with its frozen configuration.
- **Sequence models ran one seed per CV fold** (seed 498), so their fold SD also includes seed luck. Validation and post-hoc use 3 seeds.
- **The sequence models had a limited training budget.** It was 2 configurations × 3 seeds, at most 30 epochs, with early stopping on validation loss. The chosen GRU configuration used all 30 epochs on every seed, so early stopping never fired. Some CNN and GRU seeds stopped at 6–7 epochs and collapsed (about 0.20 validation timed F1). Their weak timing reflects this budget. It is not proof that raw history cannot learn timing. The input is the grid only, with no target weekday; weekly position is implicit in the 56-day layout.
- **The SVM** is fit on every training day (the 30,000-day cap is never reached). Its lower AP and ROC-AUC mean it ranks days worse; Platt scaling is monotone and does not change the ranking.
- **The weekday same-hour rule in Model 2** picks its window from float64 sums. The release `habit()` uses float32, which breaks a few near-ties differently. The end-to-end "as in train.py" row follows the release exactly and matches its counts.
- **Hourly-stage rows share the release daily gate**, so their daily AP, ROC-AUC and Brier are left blank. Use the hourly AP instead.

## Reproduce

Use Python 3.13 with the pinned packages in `../final_next_day_workout/requirements.txt`, plus `pyarrow`, `torch` 2.15 and `matplotlib`. The versions used are recorded in `frozen.json`.

```sh
# 1) development: tuning, rolling CV, freeze (about 1.5 h on CPU; resumable)
python develop.py ROUTINE.parquet SENSORS.parquet
# 2) only after frozen.json exists: post-hoc score period
python posthoc.py ROUTINE.parquet SENSORS.parquet
# optional plumbing check on the already-used validation split
python posthoc.py ROUTINE.parquet SENSORS.parquet --period threshold --out /tmp/dry/results
```

The cache (features, fitted models, finished stages) goes to `../../data/model_comparison_cache/`, which is git-ignored. `MC_SMOKE=1` runs a one-configuration smoke test.

| File | Contents |
|---|---|
| `common.py` | Release imports, table cache, history grid (checked against the release features), fold labels via the release `outcomes()` |
| `models.py` | Model definitions, grids (6 configs each), sequence networks |
| `develop.py` | Validation tuning, rolling-origin CV, `frozen.json` |
| `posthoc.py` | Score-period evaluation, per-participant spread, paired bootstrap |
| `figures.py` | Static PNG figures |
| `results/` | Aggregated CSVs and figures only |
