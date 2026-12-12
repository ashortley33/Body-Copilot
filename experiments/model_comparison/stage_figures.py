"""Model comparison split by stage: model1_comparison.png (daily decision) and model2_comparison.png (hour).
Reads only the CSVs neurips_data.py wrote to results/neurips/; same style as neurips_figures.py; prints every number shown."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "neurips"
OURS, US = "HGB (ours)", "Body Copilot (HGB)"
COLOR = {"ours": "#006D62", "classical": "#175A86", "deep": "#112C3D", "baseline": "#91A9B5"}
GRID, INK, MUTED = "#e3e3e3", "#1a1a1a", "#5c6f78"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.linewidth": .8, "xtick.major.width": .8,
                     "xtick.major.size": 3, "ytick.major.size": 0, "axes.edgecolor": INK, "xtick.labelsize": 9,
                     "ytick.labelsize": 9.5, "pdf.fonttype": 42})

name = lambda m: US if m == OURS else m
cv, people, post, cost, val = (pd.read_csv(OUT / f).assign(model=lambda d: d.model.map(name))
                               for f in ["cv_scores.csv", "val_people.csv", "posthoc_2022.csv", "cost.csv", "val_summary.csv"])
fam = dict(zip(val.model, val.family))
# in the CSVs the timing-stage weekday baseline is stored as "Weekday rule"
for d in (cv, people, post, cost):
    d.loc[(d.stage == "timing") & (d.model == "Weekday rule"), "model"] = "Weekday-hour rule"
fam["Weekday-hour rule"] = "baseline"

M1 = [US, "Random forest", "Logistic regression", "SVM (RBF)", "MLP", "Transformer", "Weekday rule", "Random"]
M2 = [US, "Random forest", "Logistic regression", "Transformer", "1D-CNN", "GRU", "Weekday-hour rule",
      "Busiest-past-hours rule", "Random"]
WIN = "conditional_window"
PROS = {US: "Among the best, small, handles gaps", "Random forest": "Robust, handles gaps natively",
        "Logistic regression": "Interpretable, fastest to train", "SVM (RBF)": "Flexible nonlinear boundary",
        "MLP": "Flexible nonlinear fit", "Transformer": "Learns from raw history",
        "1D-CNN": "Learns local patterns in history", "GRU": "Models sequence order directly",
        "Weekday rule": "No training, transparent", "Weekday-hour rule": "No training, transparent",
        "Busiest-past-hours rule": "No training, personal", "Random": "Chance-level reference"}
CONS = {US: "Less transparent than linear", "Random forest": "~100× more nodes than ours",
        "Logistic regression": "Linear only, needs imputation", "SVM (RBF)": "Slowest classical model to train",
        "MLP": "Hard to explain, needs scaling", "Weekday rule": "Ignores recent changes",
        "Weekday-hour rule": "Uses same weekday only", "Busiest-past-hours rule": "Misses shifts in routine",
        "Random": "No signal by design", "1D-CNN": "Learns population-average hour", "GRU": "Learns population-average hour"}
CONS_BY_STAGE = {("daily", "Transformer"): "Slow, no gain over trees", ("timing", "Transformer"): "Learns population-average hour",
                 ("daily", "Random forest"): "~150× more nodes than ours", ("timing", "Random forest"): "~40× more nodes than ours"}
for d in (PROS, CONS):
    assert all(len(v.split()) <= 6 for v in d.values())


def color(m):
    return COLOR[fam[m]]


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)


def letter(ax, s, title):
    ax.text(-0.02, 1.03, s, transform=ax.transAxes, weight="bold", fontsize=10.5, ha="right", va="bottom")
    ax.text(0.0, 1.03, title, transform=ax.transAxes, fontsize=10, ha="left", va="bottom")


def ylabels(ax, order, show):
    ax.set_yticks(range(len(order)), order if show else [])
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(color(m) if fam[m] != "baseline" else MUTED)
        t.set_weight("bold" if m == US else "normal")
    ax.set_ylim(len(order) - .4, -.6)   # first model on top


def dotrange(ax, stage, metric, order, xlabel, show=True):
    g = cv[cv.stage == stage].groupby("model")[metric].agg(["mean", "min", "max"]).mul(100).loc[order]
    g["post"] = post[post.stage == stage].set_index("model").loc[order, "f1" if stage == "daily" else metric] * 100
    best = {k: g[k].round(1).max() for k in ["mean", "post"]}
    for yi, (m, r) in enumerate(g.iterrows()):
        c = color(m)
        ax.plot([r["min"], r["max"]], [yi, yi], color=c, lw=2.4, alpha=.4, solid_capstyle="round")
        ax.plot(r["mean"], yi, "D" if m == US else "o", ms=7.5 if m == US else 6.5, color=c, mec="white", mew=.6, zorder=3)
        for k, pt in [("mean", 10), ("post", 52)]:
            ax.text(1, yi, f"{r[k]:.1f}", transform=offset_copy(ax.get_yaxis_transform(), ax.figure, x=pt, units="points"), ha="left", va="center", fontsize=9.5,
                    color=c if fam[m] != "baseline" else MUTED, weight="bold" if round(r[k], 1) == best[k] else "normal")
    for k, pt in [("CV", 10), ("2022*", 52)]:
        ax.text(1, -.85, k, transform=offset_copy(ax.get_yaxis_transform(), ax.figure, x=pt, units="points"), ha="left", va="bottom", fontsize=8.5, color=MUTED)
    ax.axvline(g.loc[US, "mean"], color=COLOR["ours"], ls="--", lw=.9, zorder=1)
    ax.set_xlim(20, 80); ax.set_xlabel(xlabel)
    ylabels(ax, order, show); clean(ax)
    return g


def boxstrip(ax, order, show=False):
    p = people[people.stage == "daily"]
    rng, meds = np.random.default_rng(0), {}
    for yi, m in enumerate(order):
        v = p.loc[p.model == m, "value"].dropna().to_numpy() * 100
        c, med = color(m), np.median(v)
        meds[m] = (med, len(v))
        ax.boxplot(v, positions=[yi], vert=False, widths=.62, showfliers=False, patch_artist=True, zorder=2,
                   boxprops=dict(fc=c, alpha=.4 if m == US else .25, ec="none"), medianprops=dict(lw=0),
                   whiskerprops=dict(color=c, lw=1), capprops=dict(lw=0))
        ax.plot([med, med], [yi - .31, yi + .31], color=c, lw=3, solid_capstyle="butt", zorder=4)
        ax.scatter(v, yi + rng.uniform(-.2, .2, len(v)), s=8, color=c, alpha=.5, lw=0, zorder=3)
        ax.text(103, yi, f"{med:.0f}", va="center", ha="left", fontsize=9, color=c, weight="bold" if m == US else "normal")
        if m == US:
            ax.axvline(med, color=COLOR["ours"], ls="--", lw=.9, zorder=1)
    ax.text(103, -.75, "median", ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.set_xlim(-2, 100)
    ax.set_xlabel(f"Daily F1 per participant (%), n = {'/'.join(map(str, sorted({n for _, n in meds.values()})))} each")
    ylabels(ax, order, show); clean(ax)
    return meds


def rankplot(ax, stage, metric, order, show=False):
    r = cv[cv.stage == stage].pivot(index="fold", columns="model", values=metric)[order].rank(axis=1, ascending=False, method="min")
    rng = np.random.default_rng(1)
    for yi, m in enumerate(order):
        c, v = color(m), r[m].to_numpy()
        ax.plot([v.min(), v.max()], [yi, yi], color=c, lw=2.2, alpha=.35, solid_capstyle="round")
        ax.scatter(v, yi + rng.uniform(-.14, .14, len(v)), s=13, color=c, alpha=.6, lw=0, zorder=3)
        ax.plot(v.mean(), yi, "D" if m == US else "o", ms=7.5 if m == US else 6.5, color=c, mec="white", mew=.6, zorder=4)
        ax.text(len(order) + .5, yi, f"{v.mean():.1f}", va="center", ha="left", fontsize=9, color=c,
                weight="bold" if m == US else "normal")
    ax.text(len(order) + .5, -.75, "mean", ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xlim(.5, len(order) + .4)
    ax.set_xlabel("Rank in each CV fold (1 = best)")
    ylabels(ax, order, show); clean(ax)
    return r


def secs(x):
    return "0" if x == 0 else f"{x:.2f}" if x < 1 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def size(s):
    s = str(s)
    if s == "rule":
        return "rule"
    n, unit = s.split(",")[0].split(" ", 1) if "trees" in s else s.split(" ", 1)
    return f"{n} {'trees' if 'trees' in unit else 'SVs' if 'support' in unit else 'params'}"


def table(fig, rect, stage, order, g, metric_post, head):
    c = cost[cost.stage == stage].set_index("model")
    p = post[post.stage == stage].set_index("model")
    rows = []
    for m in order:
        rows.append([m, f"{g.loc[m, 'mean']:.1f} ({g.loc[m, 'min']:.1f}–{g.loc[m, 'max']:.1f})",
                     f"{100 * p.loc[m, metric_post]:.1f}", secs(c.loc[m, "train_seconds"]), size(c.loc[m, "size"]),
                     PROS[m], CONS_BY_STAGE.get((stage, m), CONS.get(m, ""))])
    ax = fig.add_axes(rect); ax.axis("off")
    widths = np.array([1.9, 1.75, 1.05, .95, 1.25, 2.75, 2.75])
    x = np.concatenate([[0], np.cumsum(widths)]) / widths.sum()
    right = {1, 2, 3}
    h = 1 / (len(rows) + 1.8)   # header row is 1.8 rows tall (two-line labels)
    for j, t in enumerate(head):
        ax.text(x[j + 1] - .005 if j in right else x[j] + .005, 1 - .9 * h, t, ha="right" if j in right else "left",
                va="center", fontsize=8.8, weight="bold", linespacing=1.15)
    ax.plot([0, 1], [1, 1], color=INK, lw=1); ax.plot([0, 1], [1 - 1.8 * h, 1 - 1.8 * h], color=INK, lw=.6)
    for k, row in enumerate(rows):
        y = 1 - h * (k + 2.3)
        m = row[0]
        if m == US:
            ax.add_patch(plt.Rectangle((0, y - h / 2), 1, h, fc="#e2f1ee", ec="none", zorder=0))
        for j, s in enumerate(row):
            ax.text(x[j + 1] - .005 if j in right else x[j] + .005, y, s, ha="right" if j in right else "left", va="center",
                    fontsize=8.8, weight="bold" if m == US and j == 0 else "normal",
                    color=(color(m) if fam[m] != "baseline" else MUTED) if j == 0 else (MUTED if j >= 5 else INK))
    ax.plot([0, 1], [0, 0], color=INK, lw=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return pd.DataFrame(rows, columns=[h.replace("\n", " ") for h in head])


_OLD_NOTE = ("* Post-hoc, already-viewed 2022 period; selection used train and validation only.  "
        "Dashed line = Body Copilot.  Train time = one fit on the train split.")


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300); fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
    print(OUT / f"{stem}.png")


def why(fig, text):
    fig.text(.012, .915, text, fontsize=10, color=INK, ha="left", va="center")


NOTE = ("CV = mean over 5 rolling CV folds (bar = min–max).  * Post-hoc, already-viewed 2022 period; "
        "selection used train and validation only.  Bold = best in column.  Dashed line = Body Copilot.")

# ---------------------------------------------------------------- Figure A: Model 1
fig = plt.figure(figsize=(13.33, 5.6))
fig.text(.012, .965, "Model 1: which classifier for the daily decision?", fontsize=13, weight="bold", va="center")
gs = fig.add_gridspec(1, 3, left=.125, right=.965, top=.80, bottom=.17, wspace=.55, width_ratios=[1, 1, .9])
a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
g1 = dotrange(a, "daily", "f1", M1, "Daily F1 (%)")
letter(a, "(a)", "Daily F1")
meds = boxstrip(b, M1)
letter(b, "(b)", "Daily F1 per participant (validation)")
r1 = rankplot(c, "daily", "f1", M1)
letter(c, "(c)", "Daily F1 rank per CV fold")
learned = g1[[fam[m] != "baseline" for m in g1.index]]
why(fig, f"The six learned classifiers tie within {learned['mean'].max() - learned['mean'].min():.1f} pts on CV "
         f"({learned['mean'].min():.1f}–{learned['mean'].max():.1f}%) and all beat the weekday rule by ≥ "
         f"{learned['mean'].min() - g1.loc['Weekday rule', 'mean']:.1f} pts.  Body Copilot: {g1.loc[US, 'mean']:.1f}% CV, "
         f"{g1.loc[US, 'post']:.1f}% in 2022*, with the smallest tree model ({size(cost.set_index(['stage', 'model']).loc[('daily', US), 'size'])}).")
fig.text(.012, .02, NOTE, fontsize=8.5, color=MUTED)
save(fig, "model1_comparison")

# ---------------------------------------------------------------- Figure B: Model 2
fig = plt.figure(figsize=(13.33, 5.6))
fig.text(.012, .965, "Model 2: which model picks the hour?", fontsize=13, weight="bold", va="center")
gs = fig.add_gridspec(1, 2, left=.155, right=.965, top=.80, bottom=.17, wspace=.38)
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
g2 = dotrange(a, "timing", WIN, M2, "3-hour window hit (%)")
letter(a, "(a)", "3-hour window hit")
r2 = rankplot(b, "timing", WIN, M2)
letter(b, "(b)", "Window hit rank per CV fold")
deep = g2.loc[["Transformer", "1D-CNN", "GRU"], "mean"]
worst_rank = int(r2[US].max())
why(fig, f"Body Copilot has the highest CV window hit ({g2.loc[US, 'mean']:.1f}%) and 2022* ({g2.loc[US, 'post']:.1f}%), "
         f"ranks top {worst_rank} in every fold, and beats the deep sequence models by "
         f"{g2.loc[US, 'mean'] - deep.max():.0f}–{g2.loc[US, 'mean'] - deep.min():.0f} pts.")
fig.text(.012, .02, NOTE + "\nWindow hit = reminded workout days whose 3-hour window holds the workout; "
         "all timing models sit behind Body Copilot's daily gate.", fontsize=8.5, color=MUTED, linespacing=1.4)
save(fig, "model2_comparison")

# ---------------------------------------------------------------- every number shown
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print("\n=== Figure A (a) daily F1 (%): CV mean, min, max, 2022* ===\n", g1.round(2).to_string())
print("\n=== Figure A (b) per-participant daily F1 medians (validation, %) ===")
print("\n".join(f"  {m:<22} median {v:.1f}  n = {n}" for m, (v, n) in meds.items()))
print("\n=== Figure A (c) daily F1 rank per fold ===\n", r1.T.assign(mean=r1.mean()).to_string())
print("\n=== Figure B (a) window hit (%): CV mean, min, max, 2022* ===\n", g2.round(2).to_string())
print("\n=== Figure B (b) window hit rank per fold ===\n", r2.T.assign(mean=r2.mean()).to_string())
