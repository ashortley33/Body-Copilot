"""Summarize the six fixed validation comparisons and check derived features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score
from activity_model import TARGET, HISTORY, ROUTINE, ARMS, read_csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'


def check_features():
    data = read_csv(ROOT / 'activity_features.csv', ['date', 'plan_date'])
    hourly = read_csv(OUT / 'hourly_labels.csv', ['date', 'hour_end', 'label_available_at'])
    sample = data.iloc[np.linspace(0, len(data) - 1, 30, dtype=int)]
    diffs = []
    for r in sample.itertuples():
        past = hourly.loc[hourly.id.eq(r.id) & hourly.date.ge(r.plan_date - pd.Timedelta(days=56)) & hourly.hour_end.le(r.plan_date)]
        known = past.loc[past[TARGET].notna() & past.label_available_at.le(r.plan_date)]
        same = known.loc[known.hour.eq(r.hour)]
        ph = same[TARGET].mean() if len(same) else known[TARGET].mean()
        broad = same.loc[same.daytype.eq(int(r.weekday >= 5))]
        broad_rate = (broad[TARGET].sum() + 3 * ph) / (len(broad) + 3)
        exact = same.loc[same.weekday.eq(r.weekday)]
        expected = (exact[TARGET].sum() + 3 * broad_rate) / (len(exact) + 3)
        actual = r.same_weekday_hour_rate_56d
        assert (pd.isna(expected) and pd.isna(actual)) or np.isclose(expected, actual, rtol=0, atol=1e-15)
        assert len(exact) == r.same_weekday_hour_observations_56d
        steps = past.loc[past.hour.eq(r.hour) & past.weekday.eq(r.weekday), 'steps']
        expected_steps = steps.mean() if len(steps) >= 3 else np.nan
        actual_steps = r.same_weekday_hour_mean_steps_56d
        assert (pd.isna(expected_steps) and pd.isna(actual_steps)) or np.isclose(expected_steps, actual_steps, rtol=0, atol=1e-10)
        diffs.append(abs(expected - actual) if pd.notna(expected) else 0)
    for col in HISTORY + ROUTINE[:1]:
        assert data[col].dropna().between(0, 1).all()
    assert data.same_weekday_hour_observations_56d.between(0, 8).all()
    checks = read_csv(OUT / 'forecast_cutoff_checks.csv', ['plan_date', 'max_source_hour_end', 'max_positive_available_at'])
    assert (checks.max_source_hour_end.isna() | checks.max_source_hour_end.le(checks.plan_date)).all()
    assert (checks.max_positive_available_at.isna() | checks.max_positive_available_at.le(checks.plan_date)).all()
    result = {'manual_formula_rows': len(sample), 'max_rate_formula_difference': max(diffs),
              'source_cutoff_checks_passed': len(checks), 'maximum_same_weekday_hour_observations': int(data.same_weekday_hour_observations_56d.max()),
              'unfinished_session_history_hours_excluded_across_forecasts': int(checks.unfinished_positive_hours_excluded.sum())}
    (OUT / 'feature_verification.json').write_text(json.dumps(result, indent=2))
    return data


def paired_comparisons(predictions):
    participant = read_csv(OUT / 'participant_scores.csv')
    scores = read_csv(OUT / 'model_scores.csv').query("split == 'validation'").set_index('model')
    y = predictions[TARGET].to_numpy()
    people, inverse = np.unique(predictions.id.to_numpy(), return_inverse=True)
    rng = np.random.default_rng(42)
    counts = np.array([np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)) for _ in range(500)])
    bootstrap = {}
    for model in scores.index:
        p = predictions[model].to_numpy()
        bootstrap[model] = np.array([average_precision_score(y, p, sample_weight=count[inverse]) for count in counts])
    rows = []
    for algorithm in ['LR', 'HGB']:
        for before, after, question in [('A', 'B', 'Added weekday routine'), ('B', 'C', 'Added wearables')]:
            first, second = algorithm + '_' + before, algorithm + '_' + after
            delta = bootstrap[second] - bootstrap[first]
            lo, hi = np.quantile(delta, [.025, .975])
            a = participant.loc[participant.model.eq(first)].set_index('id')
            b = participant.loc[participant.model.eq(second)].set_index('id')
            per = (b.average_precision - a.average_precision).dropna()
            rows.append({'algorithm': algorithm, 'comparison': question, 'before': first, 'after': second,
                         'AP_change': scores.loc[second, 'average_precision'] - scores.loc[first, 'average_precision'],
                         'AP_change_bootstrap_2.5pct': lo, 'AP_change_bootstrap_97.5pct': hi,
                         'participants_AP_higher': int(per.gt(1e-12).sum()), 'participants_AP_lower': int(per.lt(-1e-12).sum()),
                         'participants_AP_tied': int(per.abs().le(1e-12).sum()), 'participants_AP_undefined': len(people) - len(per),
                         'top3_hit_change': int(scores.loc[second, 'top3_hits'] - scores.loc[first, 'top3_hits'])})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / 'paired_comparisons.csv', index=False)
    (OUT / 'bootstrap_method.txt').write_text('500 paired participant-cluster bootstrap resamples, seed 42. Each draw resamples whole people with replacement, preserving their repeated hours/weeks. Percentile interval for the pooled AP difference. Descriptive validation uncertainty only: reused validation, no multiplicity adjustment, no independent final-test confirmation. Participants with no positives have undefined individual AP and are excluded only from per-person AP comparisons, never from pooled metrics.\n')
    return result


def draw_comparison(scores):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    colors = {'LR': '#2474A6', 'HGB': '#E98532'}
    for alg, shift, label in [('LR', -.18, 'Logistic regression'), ('HGB', .18, 'Boosted trees')]:
        z = scores.loc[scores.algorithm.eq(alg)].set_index('arm').loc[['A', 'B', 'C']]
        for ax, metric in zip(axes, ['average_precision', 'top3_precision']):
            bars = ax.bar(np.arange(3) + shift, z[metric], width=.34, color=colors[alg], label=label)
            texts = [f'{x:.3f}' for x in z[metric]] if metric == 'average_precision' else [f'{x:.1%}' for x in z[metric]]
            ax.bar_label(bars, labels=texts, padding=4, fontsize=10)
    for ax in axes:
        ax.set_xticks(range(3), ['Time + history', '+ Weekday routine', '+ Wearables'], fontsize=10)
        ax.set_xlabel('Input features', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.2, .35))
    axes[0].set_title('Ranking all eligible hours', fontsize=13)
    axes[0].set_ylabel('Average precision (higher is better)', fontsize=11)
    axes[0].axhline(scores.prevalence.iloc[0], color='#555555', ls=':', lw=1.5, label='Constant-score AP')
    axes[0].legend(loc='upper left', frameon=False, fontsize=9)
    axes[1].set_title('Three selected hours per week', fontsize=13)
    axes[1].set_ylabel('Selected hours containing recorded activity (%)', fontsize=11)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Recorded activity during the hour: validation results', fontsize=15)
    fig.savefig(OUT / 'model_comparison.png', dpi=180)
    plt.close(fig)


def main():
    data = check_features()
    scores = read_csv(OUT / 'model_scores.csv').query("split == 'validation'")
    predictions = read_csv(OUT / 'validation_predictions.csv')
    comparisons = paired_comparisons(predictions)
    draw_comparison(scores)
    print(scores[['model', 'rows', 'positive_hours', 'prevalence', 'average_precision', 'brier_score', 'top3_hits', 'top3_slots', 'top3_precision']].to_string(index=False))
    print(comparisons.to_string(index=False))
    print('Feature verification passed.')


if __name__ == '__main__':
    main()
