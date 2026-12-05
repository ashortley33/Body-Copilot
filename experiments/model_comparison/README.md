# Model exploration and comparison

This study asks whether any other model would do better than the release models in [`final_next_day_workout`](../final_next_day_workout/README.md). It compares, under identical conditions, 7 other daily model families plus a retuned HGB, 3 other hourly families plus a retuned HGB, 3 rule baselines, and 3 sequence models trained on raw history. The answer is no: the release model is in the best group, and the reasons are visible in the raw data (section 7). The release itself (`model.joblib`, `metrics.json`, existing results) is not modified.

## 1. The release result is reproduced exactly

The release `train.py` was rerun from the two original parquet files (SHA-256 identical to the hashes recorded in `metrics.json`). Every score-period number matches the stored release metrics, and this study's own harness reproduces them again (see Rules).

| Metric (score period 2022-01-06 to 2022-09-11, 4,025 days) | Stored release `metrics.json` | Independent rerun | Same? |
|---|---:|---:|:---:|
| Daily F1 (workout day right) | 76.4% | 76.4% | yes |
| Accuracy | 79.4% | 79.4% | yes |
| 3-hour window hit (flagged workouts) | 77.4% | 77.4% | yes |
| Exact-hour hit (flagged workouts) | 60.8% | 60.8% | yes |
| Reminder success rate | 60.3% | 60.3% | yes |
| All-workout coverage | 58.0% | 58.0% | yes |
| Timed reminder F1 (day and window right) | 59.2% | 59.2% | yes |
| Confusion counts (tp / fp / tn / fn / timed) | 1342 / 380 / 1854 / 449 / 1039 | 1342 / 380 / 1854 / 449 / 1039 | yes |

## 2. Main findings

1. **No model clearly beats the release model.** On the daily stage, random forest, k-NN, MLP, SVM, logistic regression and a retuned HGB are within 0.6 points of the release model on timed reminder F1. This holds both in paired rolling CV (mean per-fold difference −0.6 to +0.1; none better in more than 3 of 5 folds) and post-hoc. Every one of their 95% paired-bootstrap intervals includes zero. On the hourly stage no model is better either. Random forest and logistic regression are slightly worse post-hoc (about −0.7 and −0.6, intervals just below zero). One edge case: on daily F1 alone (ignoring timing), random forest is +0.6 points in 2022 with an interval just above zero ([+0.04, +1.8]), but it is not ahead in CV (better in 2 of 5 folds, mean difference about 0) or on timed F1.
2. **Some models are consistently worse.** Gaussian naive Bayes (−2.7 points in CV, worse in 5/5 folds; −2.7 [−5.6, −0.2] post-hoc), the weekday rules and always-recommend are worse in every CV fold and lower post-hoc. Naive Bayes is also poorly calibrated (Brier 0.25 vs 0.15). The decision tree is only slightly worse: −0.5 in CV, better in 2 of 5 folds, and −0.7 [−1.4, −0.1] post-hoc.
3. **Sequence models on raw history learned the daily decision but not the timing.** Their daily heads are about one point behind on timed F1: −0.6 to −1.2 in CV, never better than the release in CNN or GRU folds, and inside the post-hoc interval. Their hourly heads are much worse: 3-hour window hit on workout days in CV is 38–46% vs 65%. End to end, the best one (the Transformer) is 6.1 points below the release model post-hoc ([−12.0, −1.3]) and 13 points below in CV. With 56 days of history and about 23k training days, the hand-built routine features carry the timing signal that these networks did not learn within the training budget used here (see Limitations).
4. **Robustness is limited by participants, not by the model.** Timed F1 moves by about 3 points (SD) across the 5 CV time blocks for every model. The per-participant spread is much wider: for the release model, daily F1 has a median of 0.66 and an interquartile range of 0.11–0.81 over 21 participants. The same people are hard for every model. Per-person daily F1 has a Spearman correlation of at least 0.92 between any two models, and 4 participants are below F1 0.2 in all 13 models. Per-person F1 also tracks the always-recommend F1 (ρ ≥ 0.92), which is a proxy for how often the person works out.

### At a glance

![Model comparison at a glance](results/figures/scoreboard.png)

One bar per model, longer is better. Left: did the daily model pick the right days (daily F1). Middle: when a reminder went out on a workout day, was the workout inside the 3-hour window. Right: the whole app, right day **and** right window. The number in brackets is the difference from the current model; "same" means that difference is within noise.

## 3. How to read the scores

The app makes two decisions, so there are two kinds of score:

| Score | Question it answers | Release model |
|---|---|---:|
| Daily F1 | Did we pick the right days to send a reminder? | 76.4% |
| 3-hour window hit | On flagged workout days, did the workout fall inside the suggested 3 hours? | 77.4% |
| **Timed reminder F1** | Both at once: right day **and** right window. This is the release's selection target and the main comparison score here | **59.2%** |

Daily F1 is higher because it ignores timing. All three come from the same model.

## 4. Model 1 (daily): which model decides best whether to send a reminder?

Every model gets the same 13 history features and the same timing model (the release hourly model), so only the daily decision differs.

![Daily overview](results/figures/overview_daily.png)

**Numbers** (percent; CV = 5 rolling folds inside development, post-hoc = 2022 score period; Δ = observed difference with 95% paired participant-bootstrap interval):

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

| Model | Pros | Cons |
|---|---|---|
| **Release HGB (frozen config)** | Best or tied on AP, ROC-AUC and Brier. Fast. Handles missing lags natively. | Not interpretable from a single tree. Has a few hyperparameters. |
| HGB, retuned | Same family as the release. The tuned learning rate (0.12) changes almost nothing. | Shows that retuning is not worth it. |
| Random forest | Ties the release (why: 7A). Robust with little tuning. | 257k nodes in about 300 trees, so a large file. 4× slower inference. |
| Logistic regression | 24 weights, fully explainable, near-tied (−0.6 post-hoc, interval includes 0). | Needs imputation and scaling. Linear, so it misses interactions. |
| Decision tree | One small tree (157 nodes) that can be drawn in full. | Slightly worse (−0.5 CV, −0.7 [−1.4, −0.1] post-hoc). |
| k-nearest neighbors | Simple. Ties the release on timed F1. | Stores every training day. About 150× slower inference. Sensitive to scaling. |
| SVM (RBF) | Ties on timed F1. | Ranks days worse (AP 77 vs 84, ROC-AUC 82 vs 86 post-hoc). 38 s to train. Slowest inference. |
| Gaussian naive Bayes | Tiny and instant. | Overlapping features make it overconfident (worst calibration). A simple per-class Gaussian cannot model interactions. Significantly worse. See 7B and the tests. |
| MLP (2 hidden layers) | Ties the release. | Needs scaling. Less interpretable. One sklearn seed was used, so seed sensitivity was not measured. |
| Weekday routine rule | No training, easy to explain. | Up to 3.5 points behind on daily F1. Misses routine changes (7C). |
| Always recommend | Highest coverage (73%). | Only 33% of reminders succeed. |

More detail: `results/figures/cv_daily.png` (each CV fold), `results/figures/posthoc_bootstrap_daily.png` (paired differences).

## 5. Model 2 (hourly): which model picks the 3-hour window best?

Every model gets the same 97 hourly features, and the reminder decision is always the release daily model, so only the timing differs.

![Hourly overview](results/figures/overview_hourly.png)

**Numbers** (the daily cutoff is re-chosen on validation for each timing model, as in the release):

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

| Model | Pros | Cons |
|---|---|---|
| **Release HGB** | Tied for best CV window hit with the RF and the retuned HGB (why they tie: 7D). Small (3.5k nodes). | 90 ms per 1,000 days to score 24 hours. |
| Random forest | Ties on CV. | Slightly worse post-hoc (−0.7 [-1.2, -0.2]). 150k nodes. |
| Logistic regression | 98 weights. Fast. | −0.6 [-1.3, -0.0] post-hoc. |
| MLP | Ties on timed F1. | Lowest exact-hour hit among the learned models in CV. |
| Weekday same-hour rule | Transparent. | 7 points lower window hit in CV. Misses moved workout times (7E). |

More detail: `results/figures/cv_hourly.png`, `results/figures/posthoc_bootstrap_hourly.png`. Why the timing models score this way: section 7, "Why the timing (Model 2) results look this way".

## 6. End to end: release vs. sequence models that learn from raw history

| Model | CV daily F1 | CV 3-h window hit, flagged workouts | CV coverage | CV timed F1 | CV Δ timed F1 vs release (folds better) | Validation timed F1 | Post-hoc timed F1 | Post-hoc Δ vs release [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Release HGB (frozen config) | 70.7 ± 1.8 | 68.9 ± 4.8 | 52.9 ± 4.5 | 48.7 ± 2.6 | reference | 51.3 | 59.2 | reference |
| Transformer encoder | 69.2 ± 3.8 | 51.3 ± 10.3 | 37.7 ± 8.6 | 35.5 ± 7.1 | -13.2 (0/5) | 43.0 | 53.0 | -6.1 [-12.0, -1.3] |
| 1D-CNN | 67.3 ± 2.9 | 50.1 ± 5.6 | 34.1 ± 4.6 | 33.7 ± 3.5 | -15.0 (0/5) | 36.0 | 42.3 | -16.8 [-34.3, -4.0] |
| GRU | 68.5 ± 2.3 | 42.9 ± 3.9 | 29.6 ± 2.7 | 29.4 ± 2.7 | -19.3 (0/5) | 36.7 | 42.5 | -16.7 [-33.9, -3.7] |

In the post-hoc period, the weekday rule with its own timing ("as in train.py") scores 57.2 (−2.0 [−4.5, −0.5]) and always-recommend scores 45.1. Sequence-model numbers are averages over 3 seeds. The seed SD is in the CSVs.

| Model | Pros | Cons |
|---|---|---|
| 1D-CNN, GRU, Transformer | Learn from raw labels, observed and wear grids with no feature engineering. Daily heads come close to the release. | Timing is far worse. Results vary a lot between seeds (some CNN and GRU seeds collapsed). About 1–3.5 minutes to train each. The Transformer is best of the three but still −6 points. Why: 7D. |

More detail: `results/figures/cv_end_to_end.png`, `results/figures/posthoc_bootstrap_sequence.png`.

## 7. Why the results come out this way, shown on the raw data

Each case below shows an excerpt of the history a model actually receives, followed by the aggregate number that shows the case is typical. Examples are chosen by fixed rules in `explain.py` and anonymized: no participant IDs and no calendar dates; days are counted back from the forecast day (D-1 = yesterday).


### A. Why the good daily models tie: the signal is a simple weekly routine

**Raw history (example person A, 8 weeks before a forecast Fri):** ● workout recorded · ○ observed, no workout · · nothing recorded

| Days before forecast | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| D-1 … D-7 | ● | ○ | ● | ○ | ● | ○ | ● |
| D-8 … D-14 | ● | ● | ● | ● | ● | ○ | ● |
| D-15 … D-21 | ○ | ● | ● | ● | ● | ○ | ● |
| D-22 … D-28 | ○ | ● | ● | ● | ● | ● | ● |
| D-29 … D-35 | ○ | ● | ● | ● | ● | ● | ● |
| D-36 … D-42 | ● | ○ | ● | ○ | ● | ● | ● |
| D-43 … D-49 | ● | ● | ● | ● | ● | ○ | ● |
| D-50 … D-56 | ● | ● | ● | ○ | ● | ● | ● |

**What the models receive for this day (release features):**

| weekday | lag1 | lag7 | rate_7 | rate_28 | rate_56 | rate_weekday | count_weekday |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fri | 0 | 1 | 0.56 | 0.73 | 0.78 | 0.90 | 8 |

**What each model predicts (actual: workout):**

| Model | P(workout) |
|---|---:|
| Gaussian naive Bayes | 1.00 |
| Logistic regression | 0.80 |
| HistGradientBoosting (tuned) | 0.72 |
| Random forest | 0.72 |
| MLP (2 hidden layers) | 0.71 |
| Release HGB (frozen config) | 0.70 |
| k-nearest neighbors | 0.66 |

**Why this matters:** this person worked out on 8 of the last 8 Fridays and on 44 of the last 56 days. The `rate_weekday` (0.90) and `rate_28` (0.73) features already encode that habit, and every reasonable model reads it the same way (0.66 to 0.80 above, naive Bayes aside). Across all validation days, the routine features alone already rank days well: `rate_28` alone reaches AP 0.716 and `rate_weekday` alone 0.693, against 0.766 for the full release model. The remaining signal is small, so random forest, k-NN, MLP and logistic regression all land within about 1 point of each other. Naive Bayes is the exception (B).

### B. Why naive Bayes is worse: it counts overlapping evidence (this explains its overconfidence; see the tests below for the rest)

**One validation day (example person B, actual: rest):**

| rate_7 | rate_28 | rate_56 | rate_weekday | count_7 | count_28 | Naive Bayes P(workout) | Release HGB P(workout) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.44 | 0.30 | 0.28 | 0.10 | 7 | 28 | **0.991** | 0.27 |

Naive Bayes multiplies every column as if each were independent evidence. Here the fully recorded history (`count_7` = 7, `count_28` = 28) and the recent rate each push it up, and together they outweigh `rate_weekday` = 0.10, which says this person almost never trains on this weekday. The result is near-certainty (0.991) on a rest day. But these columns overlap: on validation days the `rate_*` columns correlate 0.55 to 0.91 with each other, and `count_7` with `count_28` 0.79. HGB weighs them jointly (0.27), stays below the cutoff (0.474) and sends no reminder.

**Across all 4,113 validation days:**

| Model | Predictions below 5% or above 95% | Days predicted above 95% | Actual workout rate on those days | Brier (lower is better) |
|---|---:|---:|---:|---:|
| Gaussian naive Bayes | 83% | 1,909 | 68% | 0.281 |
| Release HGB | 4% | 108 | 95% | 0.178 |

When naive Bayes says "above 95%", people actually work out on only about two thirds of those days, so its probabilities cannot be trusted. That is why it trails on AP, Brier and timed F1.

### C. Why the weekday rule is worse: it does not notice a recent change

**Raw history (example person C, forecast day Fri, actual: rest):**

| Days before forecast | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| D-1 … D-7 | ○ | ○ | ○ | ○ | ● | ○ | ○ |
| D-8 … D-14 | ○ | ○ | ● | ○ | ● | ● | ○ |
| D-15 … D-21 | ○ | ● | ○ | ○ | ● | ○ | ○ |
| D-22 … D-28 | ● | ○ | ● | ● | ○ | ● | ○ |
| D-29 … D-35 | ○ | ○ | ● | ● | ● | ○ | ● |
| D-36 … D-42 | ○ | ● | ○ | ● | ○ | ● | ○ |
| D-43 … D-49 | ○ | ○ | ● | ● | ● | ○ | ● |
| D-50 … D-56 | ● | ● | ● | ○ | ● | ● | ● |

| Feature | Value | Meaning |
|---|---:|---|
| `rate_weekday` | 0.70 | Over the last 8 same weekdays this person usually worked out |
| `rate_7` | 0.22 | But few workouts in the last 7 days |
| Weekday rule | **reminder** (≥ 0.56) | Looks only at the weekday history |
| Release HGB P(workout) | **0.467, no reminder** (cutoff 0.474) | Also weighs the last week and the last 28 days |

The rule only knows "this weekday is usually a workout day", so it keeps sending reminders after the routine stops. The learned models combine short and long windows and react within days. On the 202 validation days where the last week and the weekday history disagree strongly (|`rate_7` − `rate_weekday`| > 0.4), the weekday rule makes the right reminder decision on 67% of days and the release model on 71%.

### D. Why the tabular hourly models tie, and why the sequence models miss the time

**Raw hourly history (example person D, last 14 days; █ workout, · observed no workout, blank = not recorded):**

```text
day   weekday  0     6     12    18   23
D-1   Mon      ······ ······ █····· ······
D-2   Sun      ······ ······ ·█···· ······
D-3   Sat      ······ ······ ██···· ······
D-4   Fri      ······ ······ █····· ······
D-5   Thu      ······ ······ ······ ······
D-6   Wed      ······ ······ █····· ······
D-7   Tue      ······ ······ █····· ······
D-8   Mon      ······ ·····█ █····· ······
D-9   Sun      ······ ······ ······ ······
D-10  Sat      ······ ······ ······ ······
D-11  Fri      ······ ······ ······ ······
D-12  Thu      ······ ······ ······ ······
D-13  Wed      ······ ······ ······ ······
D-14  Tue      ······ ······ ······ ······
D0    Tue      ······ ·····█ ······ ······   <- forecast day (actual)
```

![Example person D](results/figures/explain_hourly_routine.png)

| Timing model | Chosen 3-hour window | Contains the actual workout? |
|---|---|---|
| Release HGB | 11:00–14:00 | yes |
| Weekday same-hour rule | uses `weekday_same_rate` | yes |
| GRU (raw grid) | 8:00–11:00 | no |
| Transformer (raw grid) | 8:00–11:00 | no |

**Why:** 100% of this person's workout hours in the last 28 days fall in one 3-hour band. The release feature `weekday_same_rate` already counts "how often did this person work out at this hour on this weekday", so every tabular model (HGB, RF, LR, MLP) sees the peak directly and they tie. The sequence models get only the raw 56 × 24 grid and must discover that counting on their own. On validation workout days only 5.7% of the grid's cells are workouts (a workout day has 2.4 workout hours out of 24 on average), and many cells are blank because nothing was recorded. With about 23,000 training days that signal is too sparse to learn reliably: on validation workout days the GRU puts the window on a workout hour 49% of the time and the Transformer 59%, against 68% for the release model.

### E. Why the weekday same-hour rule is worse: workout times move

**Raw hourly history (example person E, last 14 days):**

```text
day   weekday  0     6     12    18   23
D-1   Sun      ·····█ █····· ·██··· ······
D-2   Sat      ······ ······ ··█··· ··██··
D-3   Fri      ······ ····█· ······ ·█····
D-4   Thu      ·····█ █·██·· ··██·· ··█···
D-5   Wed      ······ █····· █··██· ·█····
D-6   Tue      ······ ··██·· ······ ··█···
D-7   Mon      ······ ······ █····· ··█···
D-8   Sun      ······ ······ ····█· ··█···
D-9   Sat      ······ █····· ······ ······
D-10  Fri      ·····█ █····· ██···· ······
D-11  Thu      ·····█ █····· ···█·· ······
D-12  Wed      ······ ······ ···█·· ······
D-13  Tue      ·····█ █····· ·██··· ··██··
D-14  Mon      ······ █·██·· ···█·█ ·█····
D0    Mon      ·····█ ······ ······ ···█··   <- forecast day (actual)
```

| Timing model | Looks at | Chosen window | Contains the actual workout? |
|---|---|---|---|
| Weekday same-hour rule | the same weekday over 8 weeks (peak at 9:00) | 8:00–11:00 | no |
| Release HGB | also the last 7 and 28 days and neighboring hours (last-week peak at 20:00) | 19:00–22:00 | yes |

The rule keeps the old habit; the learned models also weigh the most recent week. On validation workout days the release model finds the workout where the rule misses on 220 days, and the reverse happens on 80 days.

### F. Why the same people are hard for every model

**Raw history (example person F, the 8 weeks before their last scored day):**

| Days before forecast | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| D-1 … D-7 | ○ | ○ | ○ | ○ | ● | ○ | ○ |
| D-8 … D-14 | ○ | ● | ○ | ○ | ○ | ○ | ○ |
| D-15 … D-21 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| D-22 … D-28 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| D-29 … D-35 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| D-36 … D-42 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| D-43 … D-49 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |
| D-50 … D-56 | ○ | ○ | ○ | ○ | ○ | ○ | ○ |

| | Example person F | Hard for the release model (daily F1 < 0.2, n = 9) | Everyone else (n = 12) |
|---|---:|---:|---:|
| Share of scored days with a workout | 5% | 17% | 68% |
| Highest release P(workout) on any scored day | 0.41 | 0.51 (mean) | 0.87 (mean) |
| Reminders sent (cutoff 0.47) | 0 | 4.9 (mean) | 139.8 (mean) |

Person F has 2 recorded workout days in these 8 weeks. With so few workouts no history feature rises high enough to pass the cutoff. The model stays silent and the person's F1 is close to 0. Every model reads the same sparse history, which is why per-person F1 ranks agree across models (Spearman ≥ 0.92) and 4 people stay below F1 0.2 under all 13 models. Raising the score for these people needs a different product rule (for example a lower personal cutoff or a weekly nudge), not a different classifier. Per-person values use the post-hoc score period.

### Are these the real reasons? Controlled tests

The examples above show what the data looks like. The tests below check each explanation by changing one thing and measuring whether the gap closes. All of them run on the validation split (`diagnose.py`), so the post-hoc period is not used again.

| Explanation | Test | Verdict |
|---|---|---|
| A. Good daily models tie because they read the same signal | They make the same reminder decision as the release model on 92–95% of days. Their probability ranks correlate 0.97–1.00 with the release (SVM 0.87) | **Confirmed** |
| B. Naive Bayes loses because its features overlap | Removing the overlap (PCA whitening) removes the overconfidence: extreme predictions fall from 83% to 17% and Brier from 0.281 to 0.201. But timed F1 only recovers from 49.4 to 50.1 (release 51.3) | **Partly confirmed.** Overlap causes the overconfidence. The remaining gap comes from naive Bayes' simple per-class Gaussian model, which cannot represent interactions between features |
| C. The weekday rule loses because it ignores the last week | Adding `rate_7` to the rule raises timed F1 from 47.8 to 51.0, closing 3.2 of the 3.5-point gap. The release advantage grows with disagreement between the recent week and the weekday history (+2.4 → +4.5 points) | **Confirmed** |
| D. Sequence models miss the time because they learned the average person | Their hourly scores resemble the population average (ρ 0.85–0.87 for GRU and CNN) more than the person's own hours (0.65–0.67). On very regular people the release hits 90.5%, GRU 50.3% and CNN 46.3%. A zero-training "this person's busiest 3 hours" rule (63.9%) beats GRU and CNN | **Confirmed** |
| F. Hard people get no reminders because they rarely work out | Measured in F: 17% workout days vs 68%, mean highest probability 0.51 vs 0.87, about 5 reminders vs 140 | **Measured directly** |

### Test 1. Do the good daily models tie because they make the same decisions?

**Measured:** on each of the 4,113 validation days, does each model send the same reminder / no-reminder decision as the release model (each at its own frozen cutoff)?

| Model | Same decision as release | Days that differ | Rank correlation of probabilities with release | Validation timed F1 |
|---|---:|---:|---:|---:|
| Release HGB | – | – | – | 51.3 |
| HGB, retuned | 92.9% | 290 | 1.00 | 51.5 |
| Random forest | 95.2% | 196 | 0.99 | 51.6 |
| MLP (2 hidden layers) | 93.5% | 268 | 0.98 | 51.6 |
| k-nearest neighbors | 93.6% | 264 | 0.98 | 51.7 |
| Logistic regression | 91.8% | 337 | 0.97 | 51.1 |
| SVM (RBF) | 93.8% | 254 | 0.87 | 51.8 |

All six alternatives agree with the release on the same day for 83% of days. On the 688 days where at least one of them disagrees, the actual workout rate is 41%, against 45% on the days where all agree. So the disagreements fall on near coin-flip days, and wins and losses there cancel out.

**Result:** the models rank the days almost identically (rank correlation shown) and make the same decision on most days, so their scores cannot differ by much. This is a measurement, not an assumption.

### Test 2. Is naive Bayes worse because its features overlap?

**Experiment:** keep naive Bayes and the same data, but remove the overlap between features: (a) rotate the 13 features into uncorrelated components (PCA whitening) or (b) keep only one feature per idea. If correlation is the cause, the score should recover.

| Variant | AP | Brier (lower is better) | Predictions below 5% or above 95% | Validation timed F1 |
|---|---:|---:|---:|---:|
| Naive Bayes, all 13 features (as compared) | 0.747 | 0.281 | 83% | 49.4 |
| Naive Bayes on decorrelated features (PCA whitening, same 13 inputs) | 0.712 | 0.201 | 17% | 50.1 |
| Naive Bayes, one feature per idea (weekday, lag1, rate_7, rate_weekday) | 0.739 | 0.239 | 58% | 50.0 |
| Release HGB (reference) | 0.766 | 0.178 | 4% | 51.3 |

### Test 3. Is the weekday rule worse because it ignores the most recent week?

**Experiment:** split validation days by how much the last 7 days disagree with the 8-week weekday history, and compare reminder decisions (right = reminder on a workout day or no reminder on a rest day). Then give the rule the last week too: score = average of `rate_weekday` and `rate_7`, with its cutoff chosen the same way.

| Validation days | Days | Weekday rule right | Release right | Release advantage |
|---|---:|---:|---:|---:|
| Recent week agrees with weekday history (|rate_7 − rate_weekday| ≤ 0.2) | 2,580 | 70.3% | 72.7% | +2.4 |
| Some disagreement (0.2 to 0.4) | 1,331 | 70.6% | 74.5% | +3.8 |
| Strong disagreement (> 0.4) | 202 | 66.8% | 71.3% | +4.5 |

| Rule | Validation timed F1 |
|---|---:|
| Weekday rule (weekday history only) | 47.8 |
| Same rule plus the last 7 days | 51.0 |
| Release HGB | 51.3 |

### Test 4. Do the sequence models miss the time because they learned the average person?

**Experiment:** on the 1,828 validation workout days, compare each model's 24 hourly scores with (a) **this person's own** past workout hours (counts per clock hour over the 56 days the model sees) and (b) the **population average** (how often each hour is a workout hour across all training days). Also score two models that need no training: "always the population's busiest 3 hours" and "this person's busiest 3 hours in the last 56 days".

| Timing source | 3-hour window hit, all validation workout days | Hit on very regular people (147 days: ≥ 80% of past workout hours in one 3-hour band) | Similarity to the person's own hours (Spearman) | Similarity to the population average (Spearman) |
|---|---:|---:|---:|---:|
| Release HGB | 67.7% | 90.5% | 0.83 | 0.69 |
| GRU | 48.9% | 50.3% | 0.67 | 0.85 |
| 1D-CNN | 47.6% | 46.3% | 0.65 | 0.87 |
| Transformer encoder | 59.1% | 62.6% | 0.74 | 0.76 |
| Population's busiest 3 hours, same for everyone | 28.7% | 37.4% | – | – |
| This person's busiest 3 hours (simple count) | 63.9% | 91.2% | – | – |

### Why the timing (Model 2) results look this way

![Hourly analysis](results/figures/hourly_analysis.png)

**1. Where the timing accuracy comes from.** A zero-training rule, "this person's busiest 3 hours in the last 56 days", already hits 64.0%. The release model hits 67.7%, so machine learning adds about 4 points. Both hit on 1,064 days, only the release on 174 and only the rule on 106. Timing is mostly the person's own usual workout hour.

**2. Model by model:** the tabular models get the same 97 features and pick the same or an adjacent window as the release on 86–96% of days, so they score the same. The weekday same-hour rule sees only 8 same-weekday days and misses moved workout times. The sequence models pick the release's window on only 18–34% of days and lose even to the zero-training rule (Test 4: they learned the average person).

| Timing model | 3-hour window hit | Same window as release | Window within 1 hour of release's |
|---|---:|---:|---:|
| HistGradientBoosting (tuned) | 67.8% | 88.5% | 96.4% |
| Random forest | 67.8% | 83.2% | 93.7% |
| Release HGB (frozen config) | 67.7% | – | – |
| MLP (2 hidden layers) | 66.6% | 67.9% | 85.8% |
| Logistic regression | 66.5% | 77.5% | 91.9% |
| Person's busiest 3 hours (no training) | 64.0% | 55.2% | 79.1% |
| Weekday same-hour rule | 60.1% | 46.4% | 76.4% |
| Transformer encoder | 59.1% | 33.8% | 67.1% |
| GRU | 48.9% | 17.5% | 46.3% |
| 1D-CNN | 47.6% | 16.5% | 44.4% |

**3. Accuracy depends on the person, not only the model.** The tabular models rise steeply with routine regularity; the sequence models stay roughly flat because they do not use the person's own hours. The release model's edge over the zero-training rule is on irregular people (+8.8 points on very irregular ones); on very regular people a simple count is already as good. Rows use people with at least 10 past workout hours.

| How regular the person's workout time is (share of past workout hours in their busiest 3-hour band) | Days | Release HGB (frozen config) | Person's busiest 3 hours (no training) | Weekday same-hour rule | Transformer encoder | GRU |
|---|---:|---:|---:|---:|---:|---:|
| Very irregular (< 40%) | 558 | 59.5% | 50.7% | 52.0% | 50.9% | 44.8% |
| Irregular (40–60%) | 739 | 66.2% | 65.0% | 58.6% | 62.9% | 51.7% |
| Regular (60–80%) | 321 | 79.4% | 78.2% | 76.0% | 67.3% | 52.6% |
| Very regular (≥ 80%) | 147 | 90.5% | 91.2% | 81.6% | 62.6% | 50.3% |

| Past workout hours in the last 56 days | Days | Release hit |
|---|---:|---:|
| 0 | 9 | 22.2% |
| 1–9 | 54 | 50.0% |
| 10–29 | 288 | 62.2% |
| 30 or more | 1,477 | 69.7% |

**4. Why the release still misses 32% of workout days (590 days).** Most misses are days that are hard for any history-based model: irregular workout times, near misses caused by the fixed 3-hour width, and workouts at hours never seen in the person's history.

| Why the release model misses (one day can fall in several rows) | Share of the release's misses |
|---|---:|
| The person's workout time is irregular (< 60% of past workout hours in one 3-hour band) | 81% |
| Just outside: the nearest workout hour is within 3 hours of the window's centre | 39% |
| The workout happened only at hours this person never worked out at in the last 56 days | 15% (vs 0.6% of hits) |
| Little history (fewer than 10 past workout hours) | 6% |

Regularity is measured on the same 56-day history the models see. "Never seen" looks back 56 days only.

## 8. Cost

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

## 9. Robustness and distributions

- **Across time:** `results/figures/cv_daily.png`, `cv_hourly.png` and `cv_end_to_end.png` show each fold as a dot with the mean ± SD. The fold blocks are in `results/cv_blocks.csv`. Each block has about 2,700 labeled days and 25–39 people.
- **Across participants (post-hoc):** `results/figures/posthoc_people_*.png` shows one dot per participant. Per-person means are unweighted, so they differ from the pooled numbers above. A person's window hit is shown only when at least 5 of their workout days were flagged. In every model a few participants sit near F1 = 0: low-activity people for whom the gate rarely fires.
- **Paired bootstrap (post-hoc):** `results/figures/posthoc_bootstrap_*.png` and `results/posthoc_bootstrap.csv` resample participants with the same draws for every model. They give the 95% interval of each model's difference from the release model and the share of resamples in which it is better.
- **Across seeds:** for the sequence models, `validation_results.csv` and `posthoc_results.csv` report the SD over 3 seeds, and `validation_grid.csv` lists every seed.

## 10. Rules this study follows

- **The same labels and features as the release.** `common.py` imports `make_table`, `score`, `choose_cut`, `window_truth`, `bootstrap`, `select_window` and the feature code from the release. Labels are never rewritten. CV folds call the release `outcomes()` with fold-specific split dates, and this is verified to reproduce the release labels exactly. The 13 daily and 97 hourly history features are used.
- **The same decision rule for every model.** The cutoff is the `choose_cut` maximum of timed reminder F1 on the validation split, exactly as in the release. The timing rule is the release's `select_window`. Daily F1 at each model's own max-F1 cutoff is also reported (`max_f1_at_own_cutoff`).
- **Selection uses only data up to 2022-01-05.** The model is fit on dates through 2021-05-21, and configurations and cutoffs are chosen on 2021-05-22 to 2022-01-05. Everything is then frozen in [`frozen.json`](frozen.json): configurations, cutoffs, input SHA-256, model-file SHA-256, package versions and seeds.
- **The score period (2022-01-06 to 2022-09-11) is post-hoc.** `posthoc.py` reads only `frozen.json`. It refuses to run if any input or model hash changed. The period was already viewed in earlier project work, so these results are labeled "post-hoc, already-viewed period".
- **Parity gates.** The release settings reproduce the release validation cutoff (0.474199) and timed F1 (51.29%) exactly. In the score period they reproduce the release confusion counts (tp 1342, fp 380, timed 1039). The weekday-baseline and always-recommend rows also match `metrics.json` exactly.
- **No participant-level data is committed.** Per-person results use shuffled labels (Person 1..N, mapping not saved), without day counts. They are computed only for people with at least 20 labeled days and at least 5 workouts (21 of 24 people in the score period). Data, caches and fitted models live in `data/` (git-ignored).

## 11. Limitations

- **Tuning overlaps CV.** Configurations were tuned on the validation split (2021-05-22 to 2022-01-05). That overlaps the test blocks of CV folds 4–5, and folds 1–3 fit on data before it. The CV therefore measures stability over time of already-chosen configurations, not an untouched estimate.
- **The score period is post-hoc.** It was viewed in earlier release work.
- **How CV folds are built.** Fold k fits on dates before block k−1, chooses the cutoff on block k−1, and tests on block k without refitting on block k−1. Each fold refits the release timing model and refits every model with its frozen configuration.
- **Sequence models ran one seed per CV fold** (seed 498), so their fold SD also includes seed luck. Validation and post-hoc use 3 seeds.
- **The sequence models had a limited training budget.** It was 2 configurations × 3 seeds, at most 30 epochs, with early stopping on validation loss. The chosen GRU configuration used all 30 epochs on every seed, so early stopping never fired. Some CNN and GRU seeds stopped at 6–7 epochs and collapsed (about 0.20 validation timed F1). Their weak timing reflects this budget. It is not proof that raw history cannot learn timing. The input is the grid only, with no target weekday; weekly position is implicit in the 56-day layout.
- **The SVM** is fit on every training day (the 30,000-day cap is never reached). Its lower AP and ROC-AUC mean it ranks days worse; Platt scaling is monotone and does not change the ranking.
- **The weekday same-hour rule in Model 2** picks its window from float64 sums. The release `habit()` uses float32, which breaks a few near-ties differently. The end-to-end "as in train.py" row follows the release exactly and matches its counts.
- **Hourly-stage rows share the release daily gate**, so their daily AP, ROC-AUC and Brier are left blank. Use the hourly AP instead.

## 12. Reproduce

Use Python 3.13 with the pinned packages in `../final_next_day_workout/requirements.txt`, plus `pyarrow`, `torch` 2.15 and `matplotlib`. The versions used are recorded in `frozen.json`.

```sh
# 1) development: tuning, rolling CV, freeze (about 1.5 h on CPU; resumable)
python develop.py ROUTINE.parquet SENSORS.parquet
# 2) only after frozen.json exists: post-hoc score period
python posthoc.py ROUTINE.parquet SENSORS.parquet
# 3) raw-data explanations and overview charts (reads the cache and frozen models)
python explain.py
python diagnose.py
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
| `diagnose.py` | Controlled tests of each explanation and the timing analysis, on the validation split (`results/diagnostics.md`, `results/hourly_analysis.md`) |
| `explain.py` | Raw-data examples for section 7 (`results/explain_examples.md`, `explain_*.png`) and the overview charts |
| `results/` | Aggregated CSVs and figures only |
