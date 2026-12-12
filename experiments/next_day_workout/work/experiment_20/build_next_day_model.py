"""Train and compare next-calendar-day workout-hour forecasts on OpenMHC."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "dataset_input" / "routine_hourly_development.parquet"
OUT = ROOT / "outputs" / "experiment_20"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "recorded_workout_hour"
KEYS = ["user_id", "date", "hour"]
DAY_FEATURES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ROLLING_CONTEXT = [
    "same_hour_7d_rate", "same_hour_7d_count",
    "all_hours_7d_rate", "all_hours_7d_count",
    "same_hour_28d_rate", "same_hour_28d_count",
    "all_hours_28d_rate", "all_hours_28d_count",
    "same_weekday_hour_56d_rate", "same_weekday_hour_56d_count",
    "nearby_hour_7d_rate", "nearby_hour_7d_count",
    "nearby_hour_28d_rate", "nearby_hour_28d_count",
    "same_weekday_nearby_56d_rate", "same_weekday_nearby_56d_count",
    "lag_7d", "lag_7d_known",
]


def build_table() -> tuple[pd.DataFrame, list[str], list[str]]:
    data = pd.read_parquet(INPUT)
    data["date"] = pd.to_datetime(data["date"])
    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate user/date/hour rows found.")
    if not set(data[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Expected binary workout-hour labels.")

    daily = data.pivot(index=["user_id", "date"], columns="hour", values=TARGET)
    daily = daily.reindex(columns=range(24))
    prior = daily.copy()
    prior.index = pd.MultiIndex.from_arrays(
        [prior.index.get_level_values("user_id"),
         prior.index.get_level_values("date") + pd.Timedelta(days=1)],
        names=["user_id", "date"],
    )
    prior.columns = [f"previous_day_hour_{h:02d}" for h in range(24)]
    prior_known = prior.notna().astype("float32")
    prior_known.columns = [f"previous_day_known_{h:02d}" for h in range(24)]
    prior_values = prior.fillna(0).astype("float32")

    rows = data.copy()
    rows = rows.join(prior_values, on=["user_id", "date"])
    rows = rows.join(prior_known, on=["user_id", "date"])

    # The same-hour element of our 24-hour previous-day vector must equal the
    # dataset's precomputed causal lag_1d wherever that lag is known.
    hour_positions = rows["hour"].to_numpy(dtype="int64")
    previous_matrix = rows[
        [f"previous_day_hour_{h:02d}" for h in range(24)]
    ].to_numpy()
    same_hour_yesterday = previous_matrix[np.arange(len(rows)), hour_positions]
    lag_known = rows["lag_1d_known"].eq(1).to_numpy()
    if not np.array_equal(rows.loc[lag_known, "lag_1d"].to_numpy(),
                          same_hour_yesterday[lag_known]):
        raise ValueError("Previous-day vector does not match causal lag_1d.")

    # Target-hour and tomorrow-weekday indicators make the previous-day model
    # capable of learning when yesterday's pattern transfers to tomorrow.
    for h in range(24):
        rows[f"target_hour_{h:02d}"] = (rows["hour"] == h).astype("float32")

    baseline_features = (
        [f"previous_day_hour_{h:02d}" for h in range(24)]
        + [f"previous_day_known_{h:02d}" for h in range(24)]
        + [f"target_hour_{h:02d}" for h in range(24)]
        + DAY_FEATURES
    )
    context_features = baseline_features + ROLLING_CONTEXT
    # Keep prediction rows even if all previous-day hours were unavailable;
    # the known flags tell the model that the previous day was unobserved.
    rows[baseline_features + ROLLING_CONTEXT] = rows[
        baseline_features + ROLLING_CONTEXT
    ].replace([np.inf, -np.inf], np.nan).fillna(0)
    return rows, baseline_features, context_features


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=120,
        max_leaf_nodes=15,
        min_samples_leaf=75,
        l2_regularization=2.0,
        max_bins=64,
        random_state=498,
    )


def predict_next_day_from_previous_day(
    model: HistGradientBoostingClassifier,
    previous_day_labels: list[float | int | None],
    next_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Return 24 hourly workout probabilities from one prior day's labels.

    `previous_day_labels[h]` is 1 for a recorded workout, 0 for a known
    no-workout hour, and None/NaN if that hour was not observed.
    """
    prior = np.asarray(
        [np.nan if value is None else value for value in previous_day_labels],
        dtype=float,
    )
    if prior.shape != (24,):
        raise ValueError("previous_day_labels must contain exactly 24 hourly values.")
    known = np.isfinite(prior)
    if not np.isin(prior[known], [0, 1]).all():
        raise ValueError("Known previous-day labels must be 0 or 1.")
    date = pd.Timestamp(next_date)
    features: dict[str, np.ndarray] = {}
    for h in range(24):
        features[f"previous_day_hour_{h:02d}"] = np.full(24, prior[h] if known[h] else 0, dtype="float32")
    for h in range(24):
        features[f"previous_day_known_{h:02d}"] = np.full(24, float(known[h]), dtype="float32")
    for h in range(24):
        features[f"target_hour_{h:02d}"] = (np.arange(24) == h).astype("float32")
    for day_idx, day_name in enumerate(DAY_FEATURES):
        features[day_name] = np.full(24, float(date.dayofweek == day_idx), dtype="float32")
    probabilities = model.predict_proba(pd.DataFrame(features))[:, 1]
    return pd.DataFrame({
        "date": date.normalize(),
        "hour": np.arange(24),
        "workout_probability": probabilities,
    })


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "n_hour_labels": int(len(y)),
        "positive_hours": int(y.sum()),
        "positive_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
    }


def main() -> None:
    rows, base_features, context_features = build_table()
    train = rows[rows["split"].eq("train") & rows[TARGET].notna()].copy()
    score_all = rows[rows["split"].eq("score")].copy()
    score_known = score_all[score_all[TARGET].notna()].copy()
    y_train = train[TARGET].astype("int8").to_numpy()
    y_score = score_known[TARGET].astype("int8").to_numpy()

    results = []
    prediction_frame = score_all[KEYS + [TARGET, "split"]].copy()
    for name, features in [
        ("previous_day_only", base_features),
        ("previous_day_plus_routine_context", context_features),
    ]:
        model = make_model()
        model.fit(train[features], y_train)
        p_all = model.predict_proba(score_all[features])[:, 1]
        p_known = p_all[score_all[TARGET].notna().to_numpy()]
        score = metrics(y_score, p_known)
        score["model"] = name
        score["features"] = len(features)
        score["score_participants"] = int(score_known["user_id"].nunique())
        score["score_dates"] = int(score_known[["user_id", "date"]].drop_duplicates().shape[0])
        results.append(score)
        prediction_frame[f"p_{name}"] = p_all
        joblib.dump(model, OUT / f"{name}.joblib")

    comparison = pd.DataFrame(results)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    prediction_frame.to_parquet(OUT / "score_predictions.parquet", index=False)

    person_rows = []
    for user_id, group in prediction_frame[
        prediction_frame[TARGET].notna()
    ].groupby("user_id"):
        y = group[TARGET].astype("int8").to_numpy()
        if y.min() == y.max():
            continue
        person_rows.append({
            "user_id": user_id,
            "known_hour_labels": int(len(y)),
            "positive_hours": int(y.sum()),
            "ap_previous_day_only": float(average_precision_score(
                y, group["p_previous_day_only"].to_numpy()
            )),
            "ap_previous_day_plus_routine_context": float(average_precision_score(
                y, group["p_previous_day_plus_routine_context"].to_numpy()
            )),
            "brier_previous_day_only": float(brier_score_loss(
                y, group["p_previous_day_only"].to_numpy()
            )),
            "brier_previous_day_plus_routine_context": float(brier_score_loss(
                y, group["p_previous_day_plus_routine_context"].to_numpy()
            )),
        })
    person_metrics = pd.DataFrame(person_rows)
    person_metrics.to_csv(OUT / "participant_metrics.csv", index=False)
    ap_delta = (
        person_metrics["ap_previous_day_plus_routine_context"]
        - person_metrics["ap_previous_day_only"]
    ).to_numpy()
    brier_delta = (
        person_metrics["brier_previous_day_plus_routine_context"]
        - person_metrics["brier_previous_day_only"]
    ).to_numpy()
    rng = np.random.default_rng(498)
    sampled = rng.integers(0, len(ap_delta), size=(10_000, len(ap_delta)))
    boot_ap = ap_delta[sampled].mean(axis=1)
    bootstrap = {
        "participants_with_both_classes": int(len(person_metrics)),
        "mean_participant_ap_previous_day_only": float(person_metrics["ap_previous_day_only"].mean()),
        "mean_participant_ap_plus_context": float(person_metrics["ap_previous_day_plus_routine_context"].mean()),
        "mean_participant_ap_delta": float(ap_delta.mean()),
        "participant_bootstrap_95pct_ci_ap_delta": [
            float(np.quantile(boot_ap, 0.025)), float(np.quantile(boot_ap, 0.975))
        ],
        "participants_with_higher_ap_after_context": int((ap_delta > 0).sum()),
        "mean_participant_brier_previous_day_only": float(person_metrics["brier_previous_day_only"].mean()),
        "mean_participant_brier_plus_context": float(person_metrics["brier_previous_day_plus_routine_context"].mean()),
        "participants_with_lower_brier_after_context": int((brier_delta < 0).sum()),
        "bootstrap_resamples": 10_000,
        "bootstrap_unit": "participant",
        "bootstrap_seed": 498,
    }
    (OUT / "participant_bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2), encoding="utf-8"
    )

    unique_days = rows[["user_id", "date", "split"]].drop_duplicates()
    known_daily = rows.groupby(["user_id", "date"])[TARGET].agg(
        known_hours=lambda s: int(s.notna().sum()),
        positive_hours=lambda s: int(s.eq(1).sum()),
    ).reset_index()
    stats = {
        "input_rows": int(len(rows)),
        "participants": int(rows.user_id.nunique()),
        "person_days": int(len(unique_days)),
        "target_label_counts": {str(k): int(v) for k, v in rows[TARGET].value_counts(dropna=False).items()},
        "split_known_target_rows": {
            str(k): int(v) for k, v in rows.groupby("split")[TARGET].count().items()
        },
        "score_person_days_with_any_previous_day_hour_observed": int(
            score_all.groupby(["user_id", "date"])[
                [f"previous_day_known_{h:02d}" for h in range(24)]
            ].max().max(axis=1).sum()
        ),
        "target_hour_coverage_score": {
            "score_person_days": int(
                unique_days[unique_days.split.eq("score")].shape[0]
            ),
            "all_24_hours_known": int(
                known_daily.merge(unique_days[unique_days.split.eq("score")][["user_id", "date"]],
                                  on=["user_id", "date"], how="inner")["known_hours"].eq(24).sum()
            ),
            "mean_known_hours_per_day": float(
                known_daily.merge(unique_days[unique_days.split.eq("score")][["user_id", "date"]],
                                  on=["user_id", "date"], how="inner")["known_hours"].mean()
            ),
        },
        "model_settings": {
            "estimator": "HistGradientBoostingClassifier",
            "learning_rate": 0.08,
            "max_iter": 120,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 75,
            "l2_regularization": 2.0,
            "max_bins": 64,
            "random_state": 498,
        },
        "baseline_feature_count": len(base_features),
        "context_feature_count": len(context_features),
        "context_features_added": ROLLING_CONTEXT,
        "previous_day_lag_alignment_rows_checked": int(rows["lag_1d_known"].eq(1).sum()),
        "target_source_alignment": "predictions retain the source target on the same user/date/hour key",
        "train_dates": [str(train.date.min().date()), str(train.date.max().date())],
        "score_dates": [str(score_all.date.min().date()), str(score_all.date.max().date())],
        "score_participants_with_training_period_labels": int(
            len(set(score_known.user_id) & set(train.user_id))
        ),
    }
    (OUT / "run_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    verification = {
        "unique_user_date_hour_keys": bool(not rows.duplicated(KEYS).any()),
        "previous_day_vector_matches_lag_1d": True,
        "previous_day_lag_alignment_rows_checked": int(rows["lag_1d_known"].eq(1).sum()),
        "target_labels_used_without_shifting_hour_or_date": True,
        "score_rows": int(len(prediction_frame)),
        "all_model_probabilities_in_unit_interval": bool(
            prediction_frame[["p_previous_day_only", "p_previous_day_plus_routine_context"]]
            .apply(lambda s: s.between(0, 1).all()).all()
        ),
        "score_target_observed_rows": int(prediction_frame[TARGET].notna().sum()),
        "score_target_positive_hours": int(prediction_frame[TARGET].eq(1).sum()),
    }
    (OUT / "verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )

    base = comparison.set_index("model").loc["previous_day_only"]
    rich = comparison.set_index("model").loc["previous_day_plus_routine_context"]
    relative_ap = rich.average_precision / base.average_precision - 1
    report = f"""# OpenMHC next-day workout-hour model

## Question and setup

This is a first-pass forecast of whether a workout is recorded in each hour of the next calendar day. It uses the previous day's 24 hourly labels and the next day's weekday/hour. The comparison model adds the dataset's historical routine summaries (7, 28, and 56 days). Both models use the same estimator and chronological train/score split.

The score period is {stats['score_dates'][0]} through {stats['score_dates'][1]}, with {int(base.score_participants)} participants and {int(base.score_dates)} participant-days represented among known hourly labels. Training uses {stats['train_dates'][0]} through {stats['train_dates'][1]}. The score period was not used to fit the models. This is a chronological split: {stats['score_participants_with_training_period_labels']} of the {int(base.score_participants)} scored participants also have training-period labels, so it mainly measures forecasting for people with prior history rather than cold-start performance on new people.

## Held-out score

| Model | Hourly average precision | ROC AUC | Brier score | Known hourly labels | Positive hours |
|---|---:|---:|---:|---:|---:|
| Previous day only | {base.average_precision:.4f} | {base.roc_auc:.4f} | {base.brier_score:.4f} | {int(base.n_hour_labels):,} | {int(base.positive_hours):,} |
| Previous day + routine history | {rich.average_precision:.4f} | {rich.roc_auc:.4f} | {rich.brier_score:.4f} | {int(rich.n_hour_labels):,} | {int(rich.positive_hours):,} |

Routine history changed average precision by {relative_ap:+.1%} relative to the previous-day model. Lower Brier score is better calibrated in the aggregate; higher average precision is more useful for ranking likely workout hours when positives are sparse. This is an exploratory comparison on one chronological score period, not proof of a reliable population-wide gain.

Giving each participant equal weight, mean average precision was {bootstrap['mean_participant_ap_previous_day_only']:.3f} with the previous-day model and {bootstrap['mean_participant_ap_plus_context']:.3f} with routine history. The context model had higher average precision for {bootstrap['participants_with_higher_ap_after_context']} of {bootstrap['participants_with_both_classes']} participants. The participant-bootstrap 95% interval for the mean AP change was [{bootstrap['participant_bootstrap_95pct_ci_ap_delta'][0]:+.3f}, {bootstrap['participant_bootstrap_95pct_ci_ap_delta'][1]:+.3f}].

## What the data can say about context

The processed file contains workout/no-workout/unknown labels by hour, weekday, and workout-history rates/counts. It does not contain same-day steps, heart rate, sleep, schedule, location, weather, mood, or stated availability. This comparison can test whether routine and calendar context helps; it cannot test whether situational context helps.

Only hours with known labels are scored. Unknown workout hours are excluded rather than treated as rest. Across {stats['target_hour_coverage_score']['score_person_days']:,} score-period participant-days, mean known coverage was {stats['target_hour_coverage_score']['mean_known_hours_per_day']:.1f} of 24 hours; {stats['target_hour_coverage_score']['all_24_hours_known']:,} participant-days had all 24 hours observed. Results may shift if missingness is related to exercise or device wear.

## Next step

If routine history improves ranking and/or calibration, keep those features for the next iteration. To test situational context, we need time-aligned daily or hourly signals such as sleep, recent activity, heart rate, schedule availability, or a short self-report. Add one source at a time and evaluate on a later held-out period using the same person-days.
"""
    (OUT / "next_day_model_report.md").write_text(report, encoding="utf-8")
    print(comparison.to_string(index=False))
    print(f"\\nSaved results and models under {OUT}")


if __name__ == "__main__":
    main()
