# Model comparison: is the current model the right choice?

**Scope.** 14 models and rules for the two stages of the app: Model 1 decides *whether* to remind tomorrow, Model 2 picks *which* 3-hour window. Same data, features, labels, tuning budget and decision rule for every model. Release files are untouched; its result is reproduced exactly ([details](#appendix)).

## TL;DR

- **Keep the current model (HGB).** No alternative is meaningfully better on either stage; it is the most calibrated and among the smallest and fastest.
- **Daily (Model 1): most models tie (±1 pt)** because they make the same decision on 92–95% of days. The signal is a simple habit (`rate_28` alone gets AP 0.72 vs 0.77).
- **Timing (Model 2): deep sequence models lose 6–22 pts** because they learned the *average* person's workout time, not each person's. A no-training "person's busiest 3 hours" rule already beats GRU and CNN.
- **The ceiling is the data, not the model.** Every model drops from ~85% to 66–69% right on coin-flip histories (Model 1), and 81% of Model 2 misses are people with irregular workout times.

## Results at a glance

![Model report card](results/figures/scoreboard.png)

<details>
<summary><b>Same results as a table, with a one-line takeaway per model</b></summary>

| Model | Model 1: daily F1 | Model 2: 3-hour window hit | Whole app: timed F1 | Takeaway |
|---|---:|---:|---:|---|
| **Release HGB (current)** | **76.4** | **77.4** | **59.2** | Keep: top on both stages, best calibrated, small and fast |
| HGB, retuned | 76.6 ≈ | 76.0 ↓ | – | Tie; retuning adds nothing |
| Random forest | 77.0 ↑ | 76.5 ↓ | – | Tie (↑ in 2022 only, not in CV); ~150× more nodes |
| MLP | 76.6 ≈ | 77.3 ≈ | – | Tie; harder to explain |
| Logistic regression | 76.1 ≈ | 76.6 ↓ | – | Daily tie; timing slightly worse |
| k-NN | 76.2 ≈ | – | – | Tie; ~150× slower inference |
| SVM (RBF) | 75.9 ≈ | – | – | Tie; worst ranking (AP) |
| Decision tree | 75.6 ↓ | – | – | Slightly worse |
| Gaussian naive Bayes | 73.8 ↓ | – | – | Worse; overconfident |
| Weekday rules | 73.1 ↓ | 75.6 ≈ | 57.2 ↓ | Worse; ignore recent changes |
| Always recommend | 61.6 ↓ | – | 45.1 ↓ | Worse; 2 of 3 reminders wasted |
| Transformer (raw history) | 75.7 ≈ | 70.9 ↓ | 53.0 ↓ | Daily tie; timing much worse |
| GRU (raw history) | 76.0 ≈ | 55.7 ↓ | 42.5 ↓ | Daily tie; timing much worse |
| 1D-CNN (raw history) | 75.6 ≈ | 55.4 ↓ | 42.3 ↓ | Daily tie; timing much worse |

2022 score period (post-hoc). ↓ / ≈ / ↑ = worse / no real difference / better than the current model (95% paired participant bootstrap). "–" = not applicable.

</details>

<details>
<summary><b>Report figures</b> (<code>results/neurips/</code>, PNG + PDF)</summary>

| Figure | Shows |
|---|---|
| [`model_comparison_main`](results/neurips/model_comparison_main.png) | Both stages across 5 rolling CV folds, plus per-participant F1 |
| [`model_robustness`](results/neurips/model_robustness.png) | F1 per fold and rank stability |
| [`model1_comparison`](results/neurips/model1_comparison.png) / [`model2_comparison`](results/neurips/model2_comparison.png) | Each stage on its own |
| [`model_comparison_table`](results/neurips/model_comparison_table.png) | Summary table ([`.tex`](results/neurips/model_comparison_table.tex), [`.csv`](results/neurips/model_comparison_table.csv)) |

</details>

## Model 1 (daily): why the scores look this way

![Daily analysis](results/figures/daily_analysis.png)

Share of days with the right reminder decision, by the person's recent activity (validation split, 2021-05 to 2022-01; scores here are lower than the 2022 numbers above because the periods differ):

| Workout share in the last 28 days | Days | Actual workout rate | Release HGB (frozen config) | Logistic regression | Gaussian naive Bayes | Weekday routine rule | GRU (daily head) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rarely (< 20%) | 361 | 15% | 85.3% | 84.5% | 85.3% | 83.9% | 85.0% |
| Sometimes (20–40%) | 1,058 | 29% | 72.5% | 69.5% | 67.3% | 70.3% | 71.6% |
| Half the days (40–60%) | 1,216 | 34% | 68.3% | 67.4% | 68.8% | 65.8% | 66.6% |
| Often (60–80%) | 950 | 66% | 70.1% | 70.5% | 69.1% | 65.5% | 69.8% |
| Almost daily (≥ 80%) | 528 | 83% | 83.3% | 83.7% | 84.1% | 79.7% | 83.7% |

- **Easy days are easy for everyone.** People who rarely or almost always work out: 83–85% right for every learned model.
- **Coin-flip histories are hard for everyone.** At 40–60% recent activity every learned model drops to 66–69%. No model fixes this; it is the data.
- **What separates models is small:** weekday rule loses where the last week matters (adding `rate_7` closes 3.2 of its 3.5-pt gap); naive Bayes is overconfident (83% of predictions are <5% or >95%).

<details>
<summary><b>Model 1 tables: every model, and where the release model is wrong</b></summary>

| Daily model | Daily F1 | Right decision (remind on workout day / silent on rest day) | Same decision as release |
|---|---:|---:|---:|
| HistGradientBoosting (tuned) | 71.9 | 72.5% | 92.9% |
| k-nearest neighbors | 71.0 | 73.5% | 93.6% |
| Random forest | 71.0 | 72.6% | 95.2% |
| MLP (2 hidden layers) | 71.0 | 72.8% | 93.5% |
| Logistic regression | 70.9 | 72.3% | 91.8% |
| Decision tree | 70.9 | 72.8% | 95.0% |
| SVM (RBF) | 70.8 | 73.1% | 93.8% |
| Release HGB (frozen config) | 70.4 | 73.2% | – |
| GRU (daily head) | 69.8 | 72.4% | 87.7% |
| Gaussian naive Bayes | 69.3 | 71.9% | 86.0% |
| Weekday routine rule | 65.8 | 70.3% | 88.0% |
| Always recommend | 61.5 | 44.4% | 46.2% |

| Why the release model is wrong (one day can fall in several rows) | Share of wrong days |
|---|---:|
| Coin-flip history: the person worked out on 40–60% of the last 28 days | 35% (these days are 30% of all days) |
| The last week differs from the weekday habit (\|rate_7 − rate_weekday\| > 0.3) | 16% (vs 18% of right days; not a cause here) |
| Thin history: fewer than 10 of the last 28 days recorded | 5% (vs 13% of right days; not a cause) |
| Type of error | 587 reminders on rest days, 515 missed workout days |

</details>

## Model 2 (timing): why the scores look this way

![Hourly analysis](results/figures/hourly_analysis.png)

3-hour window hit by how regular the person's workout time is (validation workout days; people with ≥ 10 past workout hours):

| How regular the person's workout time is (share of past workout hours in their busiest 3-hour band) | Days | Release HGB (frozen config) | Person's busiest 3 hours (no training) | Weekday same-hour rule | Transformer encoder | GRU |
|---|---:|---:|---:|---:|---:|---:|
| Very irregular (< 40%) | 558 | 59.5% | 50.7% | 52.0% | 50.9% | 44.8% |
| Irregular (40–60%) | 739 | 66.2% | 65.0% | 58.6% | 62.9% | 51.7% |
| Regular (60–80%) | 321 | 79.4% | 78.2% | 76.0% | 67.3% | 52.6% |
| Very regular (≥ 80%) | 147 | 90.5% | 91.2% | 81.6% | 62.6% | 50.3% |

- **Timing ≈ the person's usual hour.** "Busiest 3 hours in the last 56 days" (no training) hits 64.0%; the model adds ~4 pts, mostly for irregular people (+8.8 pts).
- **Regular people are solved** (≈90% for HGB and the simple rule). **Sequence models stay flat** (GRU ~50%, Transformer ≤ 67%): they do not use personal history.
- **Why the current model still misses 32%:** irregular workout times (81% of misses), near misses within 3 h (39%), hours never seen in the last 56 days (15%).

<details>
<summary><b>Model 2 tables: every timing model, history size, and miss breakdown</b></summary>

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

| Past workout hours in the last 56 days | Days | Release hit |
|---|---:|---:|
| 0 | 9 | 22.2% |
| 1–9 | 54 | 50.0% |
| 10–29 | 288 | 62.2% |
| 30 or more | 1,477 | 69.7% |

| Why the release model misses (one day can fall in several rows) | Share of the release's misses |
|---|---:|
| The person's workout time is irregular (< 60% of past workout hours in one 3-hour band) | 81% |
| Just outside: the nearest workout hour is within 3 hours of the window's centre | 39% |
| The workout happened only at hours this person never worked out at in the last 56 days | 15% (vs 0.6% of hits) |
| Little history (fewer than 10 past workout hours) | 6% |

</details>

## Root causes (verified by controlled tests)

| Observation | Test (validation split) | Verdict |
|---|---|---|
| Good models tie | Same decision as release on 92–95% of days; rank correlation 0.97–1.00 | ✅ Confirmed |
| Naive Bayes loses | Decorrelating features removes overconfidence (83% → 17% extreme) but recovers only 0.7 of 1.9 pts | ⚠️ Partly: overlap + its simple Gaussian model |
| Weekday rule loses | Adding the last 7 days closes 3.2 of 3.5 pts | ✅ Confirmed |
| Sequence models miss the time | Scores match the population average (ρ 0.85) more than the person (0.65); 50% vs 90% on very regular people | ✅ Confirmed |
| Some people get F1 ≈ 0 | 17% workout days vs 68%; ~5 reminders vs ~140 | ✅ Measured |

## Data limitations, seen in the real data

Snapshots of the actual data (no participant IDs; personal panels use relative day numbers). Generated by `snapshots.py`.

**1. Most of each timeline is missing or inferred.** Every row is one participant, every column one day. 55% of the days inside each person's recorded period have no data at all. Only 3% of stored days are rest days the person actually logged; 46% are rest days *inferred* from watch wear. Participants drop out over time, so the 2022 period has about 24 people.

![Coverage of the real dataset](results/figures/snapshot_coverage.png)

**2. One real participant over 10 weeks.** Workouts move between morning and evening (hard for Model 2), a full week is missing, and the first two weeks have no label even though the watch was worn, because they come before this person's first recorded workout.

![One participant, 10 weeks](results/figures/snapshot_person.png)

**3. "Rested" and "not recorded" look alike.** Same person, real hourly heart rate and steps. Day 20 and Day 1 look the same, but Day 20 is labeled *rest* (inside the workout span) and Day 1 *unknown* (before the first workout). On other days nothing is recorded at all, so rest cannot be told apart from not wearing the watch. Labels therefore depend on rules, and their error rate cannot be measured.

![Four real days](results/figures/snapshot_days.png)

| What the data shows | Measured |
|---|---|
| Unknown days are mostly *outside the workout span*, not low wear | 55% after the last workout, 26% before the first, 14% no sensor data, 6% unconfirmed |
| The wear proxy counts zero step/energy values as "worn" | 97% of stored hours count as worn, but only 76% have a heart rate |
| Inferred rest days are still backed by heart rate | median 18 heart-rate hours; only 4% have fewer than 12 |

## Data limitations (summary)

| Limitation | Measured | Impact |
|---|---|---|
| Rest labels are mostly inferred from watch wear | 47–58% of rest labels | An unlogged workout becomes a "rest" day; true error rate unknown |
| Sparse history | Previous-day label unknown on 68% of days | Favors models that handle missing values (trees) |
| Few evaluation people | 27 (validation), 24 (2022); 23 of 24 also in training | Wide intervals; new-user performance untested |
| Drift over time | Workout rate 38.6% (train) → 44.4% (later) | Older data is less representative |
| Person differences dominate | Release per-person daily F1 IQR 0.11–0.81 | Gains need a product change (e.g., personal cutoff), not a new model |
| Evaluation caveats | 2022 period already viewed; tuning split overlaps CV folds 4–5 | Treat 2022 numbers as post-hoc |

<a id="appendix"></a>
## Appendix

<details>
<summary><b>Reproduction check: release metrics match exactly</b></summary>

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

</details>

<details>
<summary><b>Full numbers: Model 1 (CV, validation, post-hoc) and pros/cons</b></summary>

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

</details>

<details>
<summary><b>Full numbers: Model 2 and pros/cons</b></summary>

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

</details>

<details>
<summary><b>Full numbers: end to end vs sequence models</b></summary>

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

</details>

<details>
<summary><b>Raw-data examples (anonymized excerpts) behind each explanation</b></summary>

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

</details>

<details>
<summary><b>Controlled tests: full tables</b></summary>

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

</details>

<details>
<summary><b>Cost: training time, inference time, model size</b></summary>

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

</details>

<details>
<summary><b>Robustness and distributions (CV folds, per participant, bootstrap)</b></summary>

- **Across time:** `results/figures/cv_daily.png`, `cv_hourly.png` and `cv_end_to_end.png` show each fold as a dot with the mean ± SD. The fold blocks are in `results/cv_blocks.csv`. Each block has about 2,700 labeled days and 25–39 people.
- **Across participants (post-hoc):** `results/figures/posthoc_people_*.png` shows one dot per participant. Per-person means are unweighted, so they differ from the pooled numbers above. A person's window hit is shown only when at least 5 of their workout days were flagged. In every model a few participants sit near F1 = 0: low-activity people for whom the gate rarely fires.
- **Paired bootstrap (post-hoc):** `results/figures/posthoc_bootstrap_*.png` and `results/posthoc_bootstrap.csv` resample participants with the same draws for every model. They give the 95% interval of each model's difference from the release model and the share of resamples in which it is better.
- **Across seeds:** for the sequence models, `validation_results.csv` and `posthoc_results.csv` report the SD over 3 seeds, and `validation_grid.csv` lists every seed.

</details>

<details>
<summary><b>Study rules (labels, selection, freezing, parity gates, privacy)</b></summary>

- **The same labels and features as the release.** `common.py` imports `make_table`, `score`, `choose_cut`, `window_truth`, `bootstrap`, `select_window` and the feature code from the release. Labels are never rewritten. CV folds call the release `outcomes()` with fold-specific split dates, and this is verified to reproduce the release labels exactly. The 13 daily and 97 hourly history features are used.
- **The same decision rule for every model.** The cutoff is the `choose_cut` maximum of timed reminder F1 on the validation split, exactly as in the release. The timing rule is the release's `select_window`. Daily F1 at each model's own max-F1 cutoff is also reported (`max_f1_at_own_cutoff`).
- **Selection uses only data up to 2022-01-05.** The model is fit on dates through 2021-05-21, and configurations and cutoffs are chosen on 2021-05-22 to 2022-01-05. Everything is then frozen in [`frozen.json`](frozen.json): configurations, cutoffs, input SHA-256, model-file SHA-256, package versions and seeds.
- **The score period (2022-01-06 to 2022-09-11) is post-hoc.** `posthoc.py` reads only `frozen.json`. It refuses to run if any input or model hash changed. The period was already viewed in earlier project work, so these results are labeled "post-hoc, already-viewed period".
- **Parity gates.** The release settings reproduce the release validation cutoff (0.474199) and timed F1 (51.29%) exactly. In the score period they reproduce the release confusion counts (tp 1342, fp 380, timed 1039). The weekday-baseline and always-recommend rows also match `metrics.json` exactly.
- **No participant-level data is committed.** Per-person results use shuffled labels (Person 1..N, mapping not saved), without day counts. They are computed only for people with at least 20 labeled days and at least 5 workouts (21 of 24 people in the score period). Data, caches and fitted models live in `data/` (git-ignored).

</details>

<details>
<summary><b>Limitations (full)</b></summary>

- **Tuning overlaps CV.** Configurations were tuned on the validation split (2021-05-22 to 2022-01-05). That overlaps the test blocks of CV folds 4–5, and folds 1–3 fit on data before it. The CV therefore measures stability over time of already-chosen configurations, not an untouched estimate.
- **The score period is post-hoc.** It was viewed in earlier release work.
- **How CV folds are built.** Fold k fits on dates before block k−1, chooses the cutoff on block k−1, and tests on block k without refitting on block k−1. Each fold refits the release timing model and refits every model with its frozen configuration.
- **Sequence models ran one seed per CV fold** (seed 498), so their fold SD also includes seed luck. Validation and post-hoc use 3 seeds.
- **The sequence models had a limited training budget.** It was 2 configurations × 3 seeds, at most 30 epochs, with early stopping on validation loss. The chosen GRU configuration used all 30 epochs on every seed, so early stopping never fired. Some CNN and GRU seeds stopped at 6–7 epochs and collapsed (about 0.20 validation timed F1). Their weak timing reflects this budget. It is not proof that raw history cannot learn timing. The input is the grid only, with no target weekday; weekly position is implicit in the 56-day layout.
- **The SVM** is fit on every training day (the 30,000-day cap is never reached). Its lower AP and ROC-AUC mean it ranks days worse; Platt scaling is monotone and does not change the ranking.
- **The weekday same-hour rule in Model 2** picks its window from float64 sums. The release `habit()` uses float32, which breaks a few near-ties differently. The end-to-end "as in train.py" row follows the release exactly and matches its counts.
- **Hourly-stage rows share the release daily gate**, so their daily AP, ROC-AUC and Brier are left blank. Use the hourly AP instead.

</details>

<details>
<summary><b>Reproduce</b></summary>

Use Python 3.13 and `pip install -r requirements.txt`. The versions used are recorded in `frozen.json`.

```sh
# 1) development: tuning, rolling CV, freeze (about 1.5 h on CPU; resumable)
python develop.py ROUTINE.parquet SENSORS.parquet
# 2) only after frozen.json exists: post-hoc score period
python posthoc.py ROUTINE.parquet SENSORS.parquet
# 3) raw-data explanations and overview charts (reads the cache and frozen models)
python explain.py
python diagnose.py   # controlled tests + Model 1/2 analyses
python snapshots.py ROUTINE.parquet SENSORS.parquet   # real-data snapshots
# 4) report figures in results/neurips/ (inference only, nothing retuned)
python neurips_data.py && python neurips_figures.py && python stage_figures.py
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
| `snapshots.py` | Real-data snapshots of the limitations (`snapshot_*.png`) |
| `diagnose.py` | Controlled tests of each explanation and the timing analysis, on the validation split (`results/diagnostics.md`, `results/hourly_analysis.md`) |
| `explain.py` | Raw-data examples for section 7 (`results/explain_examples.md`, `explain_*.png`) and the overview charts |
| `results/` | Aggregated CSVs and figures only |

</details>
