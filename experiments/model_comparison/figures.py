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


def overview(out):
    """One chart per stage: post-hoc timed F1 with its 95% bootstrap interval, plus the CV mean."""
    post = pd.read_csv(out / "posthoc_results.csv")
    cv = pd.read_csv(out / "cv_summary.csv")
    for stage, title in [("daily", "Model 1 (daily): which model decides best whether to remind?"),
                         ("hourly", "Model 2 (hourly): which model picks the 3-hour window best?")]:
        p = post[post.stage == stage].sort_values("timed_reminder_f1")
        f, ax = plt.subplots(figsize=(8.6, .38 * len(p) + 1.9))
        for y, r in enumerate(p.itertuples()):
            c = KIND[kind(r.model)]
            post_v = 100 * r.timed_reminder_f1
            m = cv[(cv.stage == stage) & (cv.model == r.model)]
            cv_v = 100 * m.timed_reminder_f1_mean.iloc[0] if len(m) else np.nan
            if len(m):
                ax.plot([cv_v, post_v], [y, y], color=c, lw=1, alpha=.35)
                ax.scatter([cv_v], [y], s=40, marker="D", facecolors="white", edgecolors=c, linewidths=1.5, zorder=3)
            ax.scatter([post_v], [y], s=52, color=c, edgecolors="white", linewidths=1.5, zorder=3)
            ax.text(post_v + .5, y, f"{post_v:.1f}", va="center", fontsize=8, color=INK)
        rel = 100 * p[p.model == RELEASE].timed_reminder_f1.iloc[0]
        ax.axvline(rel, color=KIND["Release model"], lw=1, ls=":")
        ax.set_yticks(range(len(p)), p.model, fontsize=8, color=INK)
        ax.set_xlabel("Timed reminder F1 (%): reminder decision and 3-hour window both right", fontsize=8, color=INK2)
        style(ax)
        f.suptitle(title, x=.01, ha="left", fontsize=11, color=INK)
        f.text(.01, .9 - .1 / (.38 * len(p) + 1.9),
               "● post-hoc score period (2022)   ◇ mean of 5 CV folds (development, harder period)   dotted = release.\n"
               "Paired differences with 95% intervals: posthoc_bootstrap_*.png", fontsize=7.5, color=INK2)
        legend(f)
        f.tight_layout(rect=(0, .06, 1, .86))
        f.savefig(out / "figures" / f"overview_{stage}.png", dpi=200)
        plt.close(f)


SHORT = {RELEASE: "Release HGB (current model)", "HistGradientBoosting (tuned)": "HGB, retuned",
         "MLP (2 hidden layers)": "MLP (small neural net)", "Weekday routine rule (as in train.py)": "Weekday routine rule",
         "Transformer encoder": "Transformer"}


def scoreboard(out):
    """Report card: one row per model, one column per stage; colour = verdict against the current model."""
    from matplotlib.patches import FancyBboxPatch
    post = pd.read_csv(out / "posthoc_results.csv")
    boot = pd.read_csv(out / "posthoc_bootstrap.csv")
    cols = [("daily", "f1", "Model 1\nPicks the right days\n(daily F1)"),
            ("hourly", "conditional_window", "Model 2\nWorkout inside the 3-hour window\n(window hit)"),
            ("sequence (own two stages)", "timed_reminder_f1", "Whole app\nRight day AND right window\n(timed F1)")]
    rows = [(RELEASE, RELEASE, RELEASE, RELEASE), ("HGB, retuned", "HistGradientBoosting (tuned)", "HistGradientBoosting (tuned)", None),
            ("Random forest", "Random forest", "Random forest", None), ("MLP (small neural net)", "MLP (2 hidden layers)", "MLP (2 hidden layers)", None),
            ("Logistic regression", "Logistic regression", "Logistic regression", None), ("k-nearest neighbors", "k-nearest neighbors", None, None),
            ("SVM (RBF)", "SVM (RBF)", None, None), ("Decision tree", "Decision tree", None, None),
            ("Gaussian naive Bayes", "Gaussian naive Bayes", None, None),
            ("Weekday routine rules", "Weekday routine rule", "Weekday same-hour rule", "Weekday routine rule (as in train.py)"),
            ("Always recommend", "Always recommend", None, "Always recommend"),
            ("Transformer (raw history)", "Transformer encoder", "Transformer encoder", "Transformer encoder"),
            ("GRU (raw history)", "GRU", "GRU", "GRU"), ("1D-CNN (raw history)", "1D-CNN", "1D-CNN", "1D-CNN")]
    worse = matplotlib.colors.LinearSegmentedColormap.from_list("w", ["#fbe3e3", "#ec4647", "#a51d1e"])
    fig, ax = plt.subplots(figsize=(11.5, .52 * len(rows) + 2.6))
    ax.set_xlim(0, 4.3)
    ax.set_ylim(len(rows) + .1, -1.7)
    ax.axis("off")
    for j, (_, _, title) in enumerate(cols):
        ax.text(1.65 + j * .9, -.95, title, ha="center", va="center", fontsize=8.5, color=INK, linespacing=1.3)
    for i, (label, *names) in enumerate(rows):
        is_rel = names[0] == RELEASE
        ax.text(1.12, i, "Current model (Release HGB)" if is_rel else label, ha="right", va="center", fontsize=9.5,
                color=INK, fontweight="bold" if is_rel else None)
        for j, ((stage, metric, _), name) in enumerate(zip(cols, names)):
            x = 1.25 + j * .9
            if name is None:
                ax.text(x + .4, i, "–", ha="center", va="center", fontsize=9, color="#c4c4c4")
                continue
            v = 100 * post[(post.stage == stage) & (post.model == name)][metric].iloc[0]
            if is_rel:
                face, text, sub = "#f47230", "white", "current"
            else:
                b = boot[(boot.stage == stage) & (boot.model == name) & (boot.metric == metric)].iloc[0]
                d = 100 * b.observed_diff
                if b.ci_high < 0:
                    face, verdict = worse(min(1.0, abs(d) / 15.0)), "worse"  # float: an int indexes the colour table
                elif b.ci_low > 0:
                    face, verdict = "#257de0", "better"
                else:
                    face, verdict = "#e6e6e6", "same"
                text = "white" if verdict != "same" and (verdict == "better" or abs(d) > 6) else INK
                sub = f"{d:+.1f} · {verdict}" + ("*" if verdict == "better" else "")
            ax.add_patch(FancyBboxPatch((x + .03, i - .4), .74, .8, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=face, edgecolor="white", linewidth=2))
            ax.text(x + .4, i - .1, f"{v:.1f}", ha="center", va="center", fontsize=10.5, color=text, fontweight="bold")
            ax.text(x + .4, i + .2, sub, ha="center", va="center", fontsize=7, color=text)
        if is_rel:
            ax.plot([0, 4.0], [i + .55, i + .55], color="#c4c4c4", lw=1)
    fig.suptitle("Model report card: is any model better than the current one?", x=.02, ha="left", fontsize=13, color=INK)
    fig.text(.02, .935, "2022 score period (post-hoc). Each cell: score (%) and difference from the current model.", fontsize=8.5, color=INK2)
    handles = [matplotlib.patches.Patch(facecolor=c, label=l) for c, l in
               [("#f47230", "current model"), ("#e6e6e6", "same (no real difference)"), ("#ec4647", "worse (darker = bigger gap)"),
                ("#257de0", "better")]]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.text(.5, .045, "'same' / 'worse' / 'better' = 95% paired participant-bootstrap interval of the difference includes 0 / is below 0 / is above 0. "
             "'–' = model not built for that stage.  *2022 only: not ahead in cross-validation (2 of 5 folds).", ha="center", fontsize=7, color=INK2)
    fig.subplots_adjust(left=.01, right=.99, top=.9, bottom=.09)
    fig.savefig(out / "figures" / "scoreboard.png", dpi=200)
    plt.close(fig)
