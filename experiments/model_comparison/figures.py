"""Static figures for slides. Aggregated results only; no participant IDs."""
import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RELEASE = "Release HGB (frozen config)"
SEQ = {"1D-CNN", "GRU", "Transformer encoder"}
BASE = {"Always recommend", "Weekday routine rule", "Weekday same-hour rule"}
# Three categorical slots (validated all-pairs in the reference palette) plus neutral gray.
KIND = {"Baseline rule": "#9c9c9c", "Classical model": "#257de0", "Release model": "#f47230",
        "Sequence model (raw history)": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = dict(f1="Daily F1", average_precision="Average precision", roc_auc="ROC-AUC",
              timed_reminder_f1="Timed reminder F1", workout_day_window="3-hour window hit (workout days)",
              conditional_window="3-hour window hit (flagged workouts)", conditional_hour="Exact-hour hit",
              all_workout_coverage="All-workout coverage", reminder_hit="Reminder success rate",
              brier="Brier score (lower is better)", balanced_accuracy="Balanced accuracy")


def kind(model):
    return ("Release model" if model == RELEASE else "Sequence model (raw history)" if model in SEQ
            else "Baseline rule" if model in BASE or " rule" in model else "Classical model")


def style(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def legend(fig):
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=7, label=k) for k, c in KIND.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK)


def dots(frame, metrics, title, path, note):
    """One row per model: faint dot per fold/seed/person, solid dot = mean, line = +/- 1 SD."""
    order = frame.groupby("model")[metrics[-1]].mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics) + 1.6, .36 * len(order) + 1.6),
                             sharey=True, squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for y, model in enumerate(order):
            v = frame.loc[frame.model == model, metric].dropna().to_numpy()
            if not len(v):
                continue
            c = KIND[kind(model)]
            ax.scatter(v, np.full(len(v), y) + np.random.default_rng(y).uniform(-.12, .12, len(v)),
                       s=12, color=c, alpha=.45, linewidths=0)
            ax.plot([v.mean() - v.std(), v.mean() + v.std()], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.scatter([v.mean()], [y], s=48, color=c, edgecolors="white", linewidths=1.5, zorder=3)
        ax.set_title(LABELS.get(metric, metric), fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0][0].set_yticks(range(len(order)), order, fontsize=8, color=INK)
    fig.suptitle(title, x=.01, ha="left", fontsize=11, color=INK)
    fig.text(.01, .955 - .25 / (.36 * len(order) + 1.6), note, fontsize=8, color=INK2)
    legend(fig)
    fig.tight_layout(rect=(0, .06, 1, .9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def development(out):
    folds = pd.read_csv(out / "cv_folds.csv")
    fig = out / "figures"
    note = "Rolling-origin CV, 5 forward folds inside development (<= 2022-01-05). Faint dots = folds; solid = mean; line = ±1 SD."
    dots(folds[folds.stage == "daily"], ["f1", "average_precision", "timed_reminder_f1"],
         "Model 1 (daily): every model uses the release hourly timing", fig / "cv_daily.png", note)
    dots(folds[folds.stage == "hourly"], ["workout_day_window", "conditional_hour", "timed_reminder_f1"],
         "Model 2 (hourly): every model is gated by the release daily model", fig / "cv_hourly.png", note)
    pipes = folds[folds.stage == "sequence (own two stages)"]
    dots(pipes, ["f1", "all_workout_coverage", "timed_reminder_f1"],
         "End to end: release two-stage HGB vs. sequence models on raw 56-day history",
         fig / "cv_end_to_end.png", note)


def posthoc(out, people, boot):
    fig = out / "figures"
    note = ("POST-HOC, already-viewed score period (2022-01-06 to 2022-09-11). One faint dot per participant "
            "(no IDs); solid = mean; line = ±1 SD.")
    for stage, metrics, title in [
            ("daily", ["f1", "timed_reminder_f1"], "Per-participant spread, Model 1 (daily)"),
            ("hourly", ["conditional_window", "timed_reminder_f1"], "Per-participant spread, Model 2 (hourly)"),
            ("sequence (own two stages)", ["f1", "conditional_window", "timed_reminder_f1"],
             "Per-participant spread, end to end: release vs. sequence models")]:
        dots(people[people.stage == stage], metrics, title, fig / f"posthoc_people_{stage.split()[0]}.png", note)
    # Paired bootstrap: difference to the release model, 95% interval.
    for stage in boot.stage.unique():
        b = boot[boot.stage == stage]
        metrics = list(dict.fromkeys(b.metric))
        order = b[b.metric == "timed_reminder_f1"].sort_values("mean_diff").model.tolist()
        f, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics) + 1.6, .36 * len(order) + 1.6),
                               sharey=True, squeeze=False)
        for ax, metric in zip(axes[0], metrics):
            for y, model in enumerate(order):
                r = b[(b.metric == metric) & (b.model == model)].iloc[0]
                c = KIND[kind(model)]
                ax.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2, solid_capstyle="round")
                ax.scatter([r.observed_diff], [y], s=40, color=c, edgecolors="white", linewidths=1.5, zorder=3)
            ax.axvline(0, color=INK2, lw=1)
            ax.set_title(LABELS.get(metric, metric) + " − release", fontsize=9, color=INK, loc="left")
            style(ax)
        axes[0][0].set_yticks(range(len(order)), order, fontsize=8, color=INK)
        f.suptitle(f"Paired participant bootstrap (10,000) vs. release, {stage} stage", x=.01, ha="left", fontsize=11, color=INK)
        f.text(.01, .955 - .25 / (.36 * len(order) + 1.6),
               "POST-HOC score period. Dot = observed difference; line = 95% bootstrap interval. Left of 0 = worse than release.",
               fontsize=8, color=INK2)
        legend(f)
        f.tight_layout(rect=(0, .06, 1, .9))
        f.savefig(fig / f"posthoc_bootstrap_{stage.split()[0]}.png", dpi=200)
        plt.close(f)
