# Body Copilot

**Next-day workout reminders from wearable history.** Body Copilot decides *whether* to remind someone to work out tomorrow, and if so, *which three-hour window* to suggest. The prediction uses only data recorded before that day.

`UIUC SE 498` · `Python 3.12+` · `scikit-learn HistGradientBoosting` · `OpenMHC-XS (96 participants, 923,904 hours)`

---

## How it works

| Stage 1: Remind tomorrow? | Stage 2: When? |
|:---:|:---:|
| ![Model 1](experiments/final_next_day_workout/architecture/Model_1_Workout_Day.png) | ![Model 2](experiments/final_next_day_workout/architecture/Model_2_Workout_Time.png) |
| 13 weekday and workout-history features → workout probability → remind if ≥ 0.474 | 97 hour-level features → 24 hourly scores → best 3-hour window and preferred hour |

## Results

Held-out score period (Jan 6 to Sep 11, 2022; 4,025 labeled days; 24 participants). The model was frozen before scoring.

| Metric | Previous pipeline | **Final model** |
|---|---:|---:|
| Daily workout F1 | 63.6% | **76.4%** |
| Daily accuracy | 60.4% | **79.4%** |
| Rest days that got a reminder | 1,196 / 2,234 | **380 / 2,234** |
| Successful windows per reminder sent | 41.9% | **60.3%** |
| 3-hour window hit, correctly flagged days | 77.8% | 77.4% |

The daily F1 gain is **+12.8 pts** (paired participant bootstrap, 95% CI +6.0 to +20.7).

### Is HGB the right model? We tested 14 alternatives.

![Model comparison](experiments/model_comparison/results/neurips/model_comparison_main.png)

- **Daily stage:** the classical models tie within about 1 pt, because the signal is a simple weekly habit.
- **Timing stage:** deep sequence models lose 6 to 22 pts, because they learn the *average* person's schedule instead of each individual's.
- **What limits accuracy is the data, not the model choice.** Most misses come from people whose workout times are irregular.

→ [Full comparison report](experiments/model_comparison/README.md)

## Repository map

| | Folder | What's inside |
|:---:|---|---|
| ⭐ | [`experiments/final_next_day_workout`](experiments/final_next_day_workout/README.md) | **Final model:** training, forecasting, evaluation, architecture diagrams |
| ⭐ | [`experiments/model_comparison`](experiments/model_comparison/README.md) | **Model selection study:** 14 models, rolling CV, controlled diagnostics, report figures |
| | [`experiments/next_day_workout`](experiments/next_day_workout/README.md) | Earlier iteration: three-hour forecast and class presentation |
| | [`experiments/four_hour_windows`](experiments/four_hour_windows/README.md) | Earlier iteration: four-hour window algorithms |
| | [`Copy_of_OpenMHC_DataSet_Preprocessing.ipynb`](Copy_of_OpenMHC_DataSet_Preprocessing.ipynb) | OpenMHC preprocessing (Colab notebook) |

<details>
<summary><b>Project timeline</b></summary>

`Preprocessing` → `4-hour windows` → `3-hour next-day forecast` → **`Final two-stage model`** → **`Model comparison`**

</details>

## Quickstart

```sh
cd experiments/final_next_day_workout
python -m pip install -r requirements.txt
python verify.py                                   # check the bundled model
python forecast.py DATA.parquet DATA.parquet PARTICIPANT_ID 2022-03-26
```

Each folder's README lists its own commands for training and for reproducing its results.

## Data

Raw OpenMHC data and participant-level tables are **not** stored in this repository; they are shared separately with the team. Put them in a local `data/` folder (excluded by `.gitignore`). Only aggregate results and figures are committed.
