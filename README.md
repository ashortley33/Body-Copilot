<div align="center">

<br>

# Body Copilot

### Forecasting tomorrow's workout window from wearable workout history

<br>

**Aidan Shortley** &nbsp;·&nbsp; **Jai Gupta** &nbsp;·&nbsp; **Dongchan Kim**

University of Illinois Urbana-Champaign &nbsp;|&nbsp; SE 498, Fall 2026

<br>

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/body_copilot_paper.pdf)
&nbsp;
[![Slides](https://img.shields.io/badge/Slides-PPTX-d24726?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white)](https://raw.githubusercontent.com/ashortley33/Body-Copilot/main/paper/body_copilot_slides.pptx)
&nbsp;
[![Results](https://img.shields.io/badge/Results-test_set-1f4e79?style=for-the-badge)](#results-test-set-4025-days)
&nbsp;
[![Quickstart](https://img.shields.io/badge/Quickstart-run-2e7d32?style=for-the-badge&logo=python&logoColor=white)](#quickstart)

<br>
<br>

<img src="docs/stats.png" alt="Daily F1 76.4% · 3-hour window hit 77.4% · Rest-day reminders 380 vs 2,234" width="860">

<br>

<sub>Python 3.12 &nbsp;·&nbsp; scikit-learn HistGradientBoosting &nbsp;·&nbsp; OpenMHC-XS</sub>

<br>

</div>

<br>

## Overview

Insufficiently active adults often skip exercise because planning it takes time. Body Copilot reads a person's own Apple Watch workout history and, the night before, answers two questions:

1. **Should we remind them to work out tomorrow?** (Model 1)
2. **If so, when?** It returns a three-hour window and one best hour inside it. (Model 2)

The system needs no stated preferences and no extra sensors. Every feature for day *t* comes only from days before *t*.

![Body Copilot pipeline](docs/pipeline.png)

<sub>A real forecast for Friday, Jan 7, 2022. ① Body Copilot reads the last four weeks of workouts. ② Model 1 gives 64.6%, above the 47.4% cutoff, so a reminder is sent. ③ Model 2 scores all 24 hours and picks the three-hour window with the largest total. ④ The reminder suggests 2–5 PM, best time 3 PM, and the person worked out at 3 and 4 PM.</sub>

<br>

## How it works

| Step | What happens |
|---|---|
| **Sensing** | An Apple Watch records workouts, heart rate, steps and active energy. |
| **Pre-processing** | Hourly records become three-value labels: workout, no workout, unknown. Heart rate, steps and energy are used only to tell whether the watch was worn, which lets us label likely rest days. |
| **Model 1** | A gradient-boosted classifier (100 trees) uses 13 routine features from the previous 56 days to estimate the chance of a workout tomorrow. Below the cutoff τ = 0.474, no reminder is sent. |
| **Model 2** | One gradient-boosted classifier (120 trees) scores each of the 24 hours using 97 hour-level features. |
| **Output** | The hourly scores are summed over every three consecutive hours. The window with the largest total is recommended, together with its highest-scoring hour. |

<br>

## Data

[OpenMHC-XS](https://arxiv.org/abs/2607.16235) hourly Apple Watch data: **96 participants, 38,496 person-days, 923,904 person-hours**.

- **Labels.** The dataset stores 0 both for "no workout" and for "no data". We separate the two: a day with no logged workout counts as a **likely rest day** if the watch was worn for at least 12 hours and the day falls within that person's recorded workout span. This adds **17,558** rest days.
- **No leakage.** We changed a target-day label and confirmed that the model's inputs for that day did not change.
- **Chronological split.** 23,151 training days, 4,113 validation days, and 4,025 test days (Jan 6 to Sep 11, 2022; 24 people).

### Dataset Access

This project uses the OpenMHC-XS dataset, available through
Harvard Dataverse. Each researcher must obtain access
individually and agree to the applicable Data Use Agreement.

[Official OpenMHC Dataset Access Instructions](https://github.com/AshleyLab/OpenMHC/blob/main/DATASET.md)

To reproduce the preprocessing, obtain the
`daily_hourly_hf_xs.tar.gz` file and run
`notebooks/preprocessing.ipynb` in Google Colab.

The two files used by the final model are:

- `routine_hourly_development.parquet`
- `openmhc_hourly_sensor_values_development.parquet`

<br>

## Results (test set: 4,025 days)

| | Body Copilot | Weekday rule | Always remind |
|---|---:|---:|---:|
| **Daily F1** (Model 1) | **76.4%** | 73.1% | 61.6% |
| Daily accuracy | **79.4%** | 77.4% | 44.5% |
| Reminders sent on rest days | **380 / 2,234** | – | 2,234 / 2,234 |
| Workout days with a correctly timed window | **58.0%** | 53.9% | – |
| Test days correct overall (rest predicted, or workout inside the window) | **71.9%** | – | – |

On the workout days Model 1 flagged correctly, Model 2's **three-hour window contained the workout 77.4%** of the time. Its **single best hour was correct 60.8%** of the time.

**Ablation.** Adding heart-rate, step and energy features to Model 2 lowered the validation window hit rate from 67.72% to 67.12%. The final model therefore uses workout history alone.

**Limitations.** A workout counts only if the watch logged it, so some inferred rest days may hide unrecorded workouts. People who exercise in short bursts, or whose schedule changes for one-off events, are harder to predict from their history alone.

<br>

## Repository

| Folder | Contents |
|---|---|
| [`experiments/final_next_day_workout`](experiments/final_next_day_workout/README.md) | **Final model:** training, forecasting and evaluation |
| [`notebooks/preprocessing.ipynb`](notebooks/preprocessing.ipynb) | OpenMHC-XS preprocessing |
| [`paper`](paper/README.md) | Final paper ([PDF](paper/body_copilot_paper.pdf)) and presentation slides ([PPTX](https://raw.githubusercontent.com/ashortley33/Body-Copilot/main/paper/body_copilot_slides.pptx)) |
| [`experiments/model_comparison`](experiments/model_comparison/README.md) | Model comparison (paper Table 1): why gradient boosting |
| [`experiments/next_day_workout`](experiments/next_day_workout/README.md), [`experiments/four_hour_windows`](experiments/four_hour_windows/README.md) | Earlier iterations |

<br>

## Quickstart

```sh
cd experiments/final_next_day_workout
python -m pip install -r requirements.txt
python train.py ROUTINE.parquet SENSORS.parquet retrained
python forecast.py ROUTINE.parquet SENSORS.parquet PARTICIPANT_ID 2022-03-26 --bundle retrained/model.joblib
```

Raw data and participant-level tables are not stored in this repository. Put them in a local `data/` folder, which `.gitignore` excludes.

<br>

## Citation

```bibtex
@inproceedings{shortley2026bodycopilot,
  title     = {Body Copilot: Forecasting Tomorrow's Workout Window from Wearable Workout History},
  author    = {Shortley, Aidan and Gupta, Jai and Kim, Dongchan},
  booktitle = {SE 498 '26},
  address   = {Urbana, IL, USA},
  year      = {2026}
}
```
