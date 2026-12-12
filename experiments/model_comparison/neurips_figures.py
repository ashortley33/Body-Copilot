"""NeurIPS-style comparison figures and table (step 2 of 2). Reads only the CSVs that neurips_data.py
wrote to results/neurips/ (plus the saved results/posthoc_bootstrap.csv for the printout); computes nothing new."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "neurips"
OURS = "HGB (ours)"
ORDER = [OURS, "Logistic regression", "Random forest", "Transformer", "Weekday rule", "Random"]
# the same 6 models in every figure and the table; each panel sorts them by its own score.
# In the timing stage "Weekday rule" is the weekday same-hour rule.
COLOR = {"ours": "#006D62", "classical": "#175A86", "deep": "#112C3D", "baseline": "#91A9B5"}
FAMILY = {"ours": "Ours", "classical": "Classical ML", "deep": "Deep (raw history)", "baseline": "Baseline rule"}
GRID, INK = "#e3e3e3", "#1a1a1a"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.linewidth": .8, "xtick.major.width": .8,
                     "ytick.major.width": .8, "xtick.major.size": 3, "ytick.major.size": 0, "axes.edgecolor": INK,
                     "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 10, "legend.fontsize": 9.5,
                     "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300})

cv = pd.read_csv(OUT / "cv_scores.csv")
val = pd.read_csv(OUT / "val_summary.csv")
people = pd.read_csv(OUT / "val_people.csv")
boot = pd.read_csv(OUT / "val_bootstrap.csv")
post = pd.read_csv(OUT / "posthoc_2022.csv")
cost = pd.read_csv(OUT / "cost.csv")
fam = dict(zip(val.model, val.family))
cv, val, people, boot, post, cost = (f[f.model.isin(ORDER)] for f in (cv, val, people, boot, post, cost))
WIN = "conditional_window"   # 3-hour window hit on workout days our daily model reminded (README / slide metric)


def clean(ax, grid="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.6)
    ax.set_axisbelow(True)


def letter(ax, s, title=None):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, weight="bold", fontsize=11, ha="right", va="bottom")
    if title:
        ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=10, ha="left", va="bottom")


def cv_stats(stage, metric):
    g = cv[cv.stage == stage].groupby("model")[metric].agg(["mean", "min", "max"]).mul(100)
    g["family"] = g.index.map(fam)
    return g.sort_values("mean")   # y runs bottom -> top: best on top


def dotrange(ax, g, xlabel):
    y = np.arange(len(g))
    for yi, (m, r) in zip(y, g.iterrows()):
        c = COLOR[r.family]
        ax.plot([r["min"], r["max"]], [yi, yi], color=c, lw=2.2, alpha=.45, solid_capstyle="round")
        ax.plot(r["mean"], yi, "o", color=c, ms=6.5, mec="white", mew=.6, zorder=3)
    ax.axvline(g.loc[OURS, "mean"], color=COLOR["ours"], ls="--", lw=.9, zorder=1)
    ax.set_yticks(y, [f"{m}" for m in g.index])
    for t, m in zip(ax.get_yticklabels(), g.index):
        t.set_color(COLOR[g.loc[m, "family"]] if g.loc[m, "family"] != "baseline" else "#5c6f78")
        t.set_weight("bold" if m == OURS else "normal")
    ax.set_xlabel(xlabel)
    ax.set_xlim(20, 80)
    ax.set_ylim(-.6, len(g) - .4)
    clean(ax)


def boxstrip(ax, order):
    p = people[people.stage == "daily"]
    rng = np.random.default_rng(0)
    ns = set()
    for yi, m in enumerate(order):
        v = p.loc[p.model == m, "value"].dropna().to_numpy() * 100
        ns.add(len(v))
        c, med = COLOR[fam[m]], np.median(v)
        ax.boxplot(v, positions=[yi], vert=False, widths=.62, showfliers=False, patch_artist=True, zorder=2,
                   boxprops=dict(fc=c, alpha=.28 if m != OURS else .4, ec="none"), medianprops=dict(color=c, lw=0),
                   whiskerprops=dict(color=c, lw=1.1), capprops=dict(color=c, lw=0))
        ax.plot([med, med], [yi - .31, yi + .31], color=c, lw=3.2, solid_capstyle="butt", zorder=4)
        ax.scatter(v, yi + rng.uniform(-.2, .2, len(v)), s=10, color=c, alpha=.5, lw=0, zorder=3)
        ax.text(103, yi, f"{med:.0f}", va="center", ha="left", fontsize=10, color=c,
                weight="bold" if m == OURS else "normal")
        if m == OURS:
            ax.axvline(med, color=COLOR["ours"], ls="--", lw=.9, zorder=1)
    ax.text(103, len(order) - .45, "median", ha="left", va="bottom", fontsize=8.5, color="#5c6f78")
    ax.set_yticks(range(len(order)), order)
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(COLOR[fam[m]] if fam[m] != "baseline" else "#5c6f78")
        t.set_weight("bold" if m == OURS else "normal")
    ax.set_xlim(-2, 100); ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel(f"Daily F1 per participant (%), n = {'/'.join(map(str, sorted(ns)))} each")
    clean(ax)


def legend_families(fig, y=0.0, ncol=4):
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6.5, label=FAMILY[k]) for k, c in COLOR.items()]
    h.append(plt.Line2D([], [], color="#777777", lw=2.2, alpha=.45, label="min–max across 5 CV folds"))
    fig.legend(handles=h, loc="lower center", ncol=ncol + 1, bbox_to_anchor=(0.5, y))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300); fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(OUT / f"{name}.png")


# ---------------------------------------------------------------- Fig 1
gd, gt = cv_stats("daily", "f1"), cv_stats("timing", WIN)
order_daily = list(gd.index)


def fig1(wide):
    if wide:
        fig, ax = plt.subplots(1, 3, figsize=(13.33, 5.6), gridspec_kw=dict(wspace=.72))
        fig.subplots_adjust(left=.115, right=.95, top=.92, bottom=.2)
    else:
        fig, ax = plt.subplots(3, 1, figsize=(6.75, 9.6), gridspec_kw=dict(hspace=.55, height_ratios=[7, 8, 7]))
        fig.subplots_adjust(left=.3, right=.9, top=.965, bottom=.12)
    dotrange(ax[0], gd, "Daily F1 (%), 5 rolling CV folds")
    letter(ax[0], "(a)", "Daily stage: remind tomorrow?")
    dotrange(ax[1], gt, "3-hour window hit (%), 5 rolling CV folds")
    letter(ax[1], "(b)", "Timing stage, gated by our daily model")
    med = people[people.stage == "daily"].groupby("model").value.median()
    boxstrip(ax[2], list(med.sort_values().index))
    letter(ax[2], "(c)", "Daily F1 per participant (validation)")
    legend_families(fig, 0.0, 4 if wide else 2)
    return fig


save(fig1(True), "model_comparison_main")
save(fig1(False), "model_comparison_main_report")

# ---------------------------------------------------------------- Fig 2
STYLE = {OURS: ("-", "o"), "Logistic regression": ("-", "s"), "Random forest": ("--", "^"), "SVM (RBF)": (":", "D"),
         "MLP": ("-.", "v"), "Transformer": ("-.", "v"), "Weekday rule": ("-", "P"), "Always recommend": ("--", "X"),
         "Random": ("--", "X")}


def lines(ax):
    d = cv[cv.stage == "daily"]
    months = pd.to_datetime(d.drop_duplicates("fold").sort_values("fold").test_start).dt.strftime("%b %Y").tolist()
    for m in reversed(order_daily):
        r = d[d.model == m].sort_values("fold")
        ls, mk = STYLE[m]
        ax.plot(r.fold, r.f1 * 100, ls=ls, marker=mk, color=COLOR[fam[m]], lw=2.2 if m == OURS else 1.1,
                ms=5.5 if m == OURS else 4.5, label=m, zorder=4 if m == OURS else 3,
                mfc=COLOR[fam[m]], mec="white", mew=.5)
    ax.set_xticks(range(1, 6), months)
    ax.set_xlabel("CV fold (start of test block)")
    ax.set_ylabel("Daily F1 (%)")
    clean(ax)


def forest(ax, stage, metric, xlabel, title, show_labels=True):
    b = boot[(boot.stage == stage) & (boot.metric == metric)].copy()
    ours = pd.DataFrame([dict(model=OURS, diff=0.0, ci_low=0.0, ci_high=0.0)])   # the reference row: Δ = 0 by definition
    b = pd.concat([b, ours]).set_index("model").reindex([m for m in reversed(ORDER) if m in set(b.model) | {OURS}]).reset_index()
    y = np.arange(len(b))
    for yi, (_, r) in zip(y, b.iterrows()):
        c = COLOR[fam[r.model]]
        if r.model == OURS:
            ax.plot(0, yi, "D", ms=7, color=c, zorder=4)
            ax.text(0, yi + .32, "reference", ha="center", va="bottom", fontsize=8.5, color=c)
            continue
        tied = r.ci_low <= 0 <= r.ci_high
        ax.plot([r.ci_low * 100, r.ci_high * 100], [yi, yi], color=c, lw=1.4)
        ax.plot(r["diff"] * 100, yi, "o", ms=6, color=c, mfc="white" if tied else c, mew=1.3, zorder=3)
    ax.axvline(0, color=COLOR["ours"], lw=.9, ls="--")
    ax.set_yticks(y, b.model)
    for t, m in zip(ax.get_yticklabels(), b.model):
        t.set_color(COLOR[fam[m]] if fam[m] != "baseline" else "#5c6f78")
        t.set_weight("bold" if m == OURS else "normal")
    ax.set_xlabel(xlabel)
    ax.set_ylim(-.6, len(b) - .4)
    ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
    clean(ax)


SHARED = ORDER


def rankplot(ax, stage, metric, title, labels=True):
    """Rank among the SHARED models in each of the 5 CV folds (1 = best; ties share the best rank).
    In the timing stage the weekday baseline is the weekday-hour rule."""
    d = cv[cv.stage == stage].pivot(index="fold", columns="model", values=metric)
    d = d[SHARED]
    r = d.rank(axis=1, ascending=False, method="min")
    r.stack().rename("rank").reset_index().assign(stage=stage, metric=metric).to_csv(OUT / f"cv_ranks_{stage}.csv", index=False)
    order = sorted(SHARED, key=lambda m: -r[m].mean())   # bottom -> top: best mean rank on top
    rng = np.random.default_rng(1)
    for yi, m in enumerate(order):
        c, v = COLOR[fam[m]], r[m].to_numpy()
        ax.plot([v.min(), v.max()], [yi, yi], color=c, lw=2.2, alpha=.35, solid_capstyle="round")
        ax.scatter(v, yi + rng.uniform(-.13, .13, len(v)), s=16, color=c, alpha=.6, lw=0, zorder=3)
        ax.plot(v.mean(), yi, "D" if m == OURS else "o", ms=8 if m == OURS else 7, color=c, mec="white", mew=.7, zorder=4)
        ax.text(len(r.columns) + .45, yi, f"{v.mean():.1f}", va="center", ha="left", fontsize=9.5, color=c,
                weight="bold" if m == OURS else "normal")
    ax.text(len(r.columns) + .45, len(order) - .45, "mean", ha="left", va="bottom", fontsize=8.5, color="#5c6f78")
    ax.set_yticks(range(len(order)), order if labels else [])
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(COLOR[fam[m]] if fam[m] != "baseline" else "#5c6f78")
        t.set_weight("bold" if m == OURS else "normal")
    ax.set_xticks(range(1, len(r.columns) + 1))
    ax.set_xlim(.5, len(r.columns) + .4); ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel("Rank in each CV fold (1 = best)")
    ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=10, ha="left", va="bottom")
    clean(ax)


def fig2(wide):
    if wide:
        fig = plt.figure(figsize=(13.33, 5.6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=.75, left=.055, right=.955, top=.92, bottom=.24)
        a, b1, b2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    else:
        fig = plt.figure(figsize=(6.75, 9.8))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.5, .75, .75], hspace=.8, left=.31, right=.92, top=.965, bottom=.1)
        a, b1, b2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    lines(a)
    letter(a, "(a)", "Daily F1 per CV fold")
    h, l = a.get_legend_handles_labels()
    top = sorted(range(len(l)), key=lambda i: (l[i] != OURS, fam[l[i]] == "baseline"))
    a.legend([h[i] for i in top], [l[i] for i in top], loc="upper left", bbox_to_anchor=(-0.12, -0.15),
             ncol=4 if wide else 3, handlelength=2.2, columnspacing=.9, fontsize=9)
    rankplot(b1, "daily", "f1", "Daily F1 rank")
    rankplot(b2, "timing", WIN, "Window hit rank")   # each panel sorts by its own rank, so both need labels
    letter(b1, "(b)")
    note = ("Rank among these 6 models in each of the 5 rolling CV folds (small dots); large marker = mean rank; "
            "bar = best to worst. Weekday rule = weekday-hour rule in the timing stage.")
    if wide:
        fig.text(0.985, 0.012, note, ha="right", fontsize=8.5, color="#5c6f78")
    else:
        fig.text(0.5, 0.012, note.replace(" bar =", "\nbar ="), ha="center", fontsize=8.5, color="#5c6f78")
    return fig


save(fig2(True), "model_robustness")
save(fig2(False), "model_robustness_report")

# ---------------------------------------------------------------- table
PROS_CONS = {
    OURS: ("Top on both stages, small", "Less transparent than linear"),
    "Logistic regression": ("Interpretable, fast", "Linear only, needs imputation"),
    "Random forest": ("Robust, no imputation", "Large: ~100× more nodes"),
    "SVM (RBF)": ("Flexible nonlinear boundary", "Slowest to train"),
    "MLP": ("Flexible nonlinear fit", "Hard to explain, needs scaling"),
    "1D-CNN": ("Learns from raw history", "Learns population-average time"),
    "GRU": ("Learns from raw history", "Learns population-average time"),
    "Transformer": ("Learns from raw history", "Slowest, weaker personal timing"),
    "Weekday rule": ("No training, transparent", "Ignores recent changes"),
    "Weekday-hour rule": ("No training, transparent", "Uses same weekday only"),
    "Busiest-past-hours rule": ("No training, personal", "Misses shifts in routine"),
    "Always recommend": ("Never misses a workout day", "Many wasted reminders"),
    "Random": ("Chance-level reference", "No signal by design"),
}
MISSING = {OURS: "Native", "Random forest": "Native", "Logistic regression": "Imputed + flag", "SVM (RBF)": "Imputed + flag",
           "MLP": "Imputed + flag", "1D-CNN": "Mask channel", "GRU": "Mask channel", "Transformer": "Mask channel",
           "Weekday rule": "By design", "Weekday-hour rule": "By design", "Busiest-past-hours rule": "By design",
           "Always recommend": "Not needed", "Random": "Not needed"}


def short_size(s):
    s = str(s)
    if s == "rule":
        return "rule"
    n, unit = s.split(",")[0].split(" ", 1) if "trees" in s else s.split(" ", 1)
    return f"{n} {'trees' if 'trees' in unit else 'SVs' if 'support' in unit else 'params'}"


def secs(x):
    return "0" if x == 0 else f"{x:.2f}" if x < 1 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def join_size(parts):
    """['100 trees', '120 trees'] -> '100 + 120 trees'."""
    if len(parts) == 1 or parts[0] == "rule":
        return parts[0]
    (n1, u1), (n2, u2) = (p.split(" ", 1) for p in parts)
    return f"{n1} + {n2} {u1}" if u1 == u2 else " + ".join(parts)


rows = []
cvd = cv[cv.stage == "daily"].groupby("model").f1.agg(["mean", "min", "max"])
for m in ORDER:
    v = val.set_index(["stage", "model"])
    p = post.set_index(["stage", "model"])
    c = cost.set_index(["stage", "model"])
    has_d, has_t = ("daily", m) in v.index, ("timing", m) in v.index
    stages = [s for s, ok in [("daily", has_d), ("timing", has_t)] if ok]
    rows.append({
        "Model": m, "Family": {"deep": "Deep", "baseline": "Baseline"}.get(fam[m], FAMILY[fam[m]]),
        "cv_mean": cvd.loc[m, "mean"] * 100 if has_d else np.nan,
        "cv_min": cvd.loc[m, "min"] * 100 if has_d else np.nan, "cv_max": cvd.loc[m, "max"] * 100 if has_d else np.nan,
        "win_val": v.loc[("timing", m), "val_" + WIN] * 100 if has_t else np.nan,
        "f1_2022": p.loc[("daily", m), "f1"] * 100 if has_d else np.nan,
        "win_2022": p.loc[("timing", m), WIN] * 100 if has_t else np.nan,
        "same_call": v.loc[("daily", m), "same_call_as_ours"] * 100 if has_d else np.nan,
        "train_s": " + ".join(dict.fromkeys(secs(c.loc[(s, m), "train_seconds"]) for s in stages)),   # one shared net -> once
        "size": join_size(list(dict.fromkeys(short_size(c.loc[(s, m), "size"]) for s in stages))),
        "Handles missing values": MISSING[m], "Pros": PROS_CONS[m][0], "Cons": PROS_CONS[m][1]})
tab = pd.DataFrame(rows).sort_values(["cv_mean"], ascending=False, na_position="last").reset_index(drop=True)
LAST_LEARNED = tab[tab.Family != "Baseline"].Model.iloc[-1]   # rule drawn under the last learned model
tab.to_csv(OUT / "model_comparison_table.csv", index=False)

RANKED = ["cv_mean", "win_val", "f1_2022", "win_2022"]


def marks(col):
    """Best -> 'b', second -> 'u' (by the displayed 1-decimal value; ties share the mark)."""
    r = tab[col].round(1)
    vals = sorted(r.dropna().unique(), reverse=True)
    return {i: ("b" if x == vals[0] else "u" if len(vals) > 1 and x == vals[1] else "") for i, x in r.items() if np.isfinite(x)}


MK = {c: marks(c) for c in RANKED}
HEAD = ["Model", "Family", "Daily F1 CV mean (min–max)", "Window hit val", "Daily F1 2022*", "Window hit 2022*",
        "Same daily call as ours (%)", "Train time (s)", "Size (trees or params)", "Handles missing values", "Pros", "Cons"]


def cell(i, col):
    r = tab.loc[i]
    if col == "cv_mean":
        return "–" if np.isnan(r.cv_mean) else f"{r.cv_mean:.1f} ({r.cv_min:.1f}–{r.cv_max:.1f})"
    x = r[col]
    return "–" if isinstance(x, float) and np.isnan(x) else (f"{x:.1f}" if isinstance(x, float) else str(x))


COLS = ["Model", "Family", "cv_mean", "win_val", "f1_2022", "win_2022", "same_call", "train_s", "size",
        "Handles missing values", "Pros", "Cons"]
text = [[cell(i, c) for c in COLS] for i in tab.index]

# LaTeX (booktabs)
tex = lambda s: s.replace("–", "--").replace("%", r"\%").replace("~", r"$\sim$").replace("×", r"$\times$").replace("&", r"\&")
lines_tex = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Model comparison. Selection used train and validation only. Window hit = share of reminded "
             r"workout days whose 3-hour window contains the workout (timing models gated by our daily model). "
             r"Bold = best, underline = second best per accuracy column. $^{*}$Post-hoc, already-viewed period "
             r"(2022-01-06 to 2022-09-11); never used for any choice.}",
             r"\label{tab:model-comparison}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{ll" + "r" * 7 + "lll}", r"\toprule",
             " & ".join(tex(h).replace("*", r"$^{*}$") for h in HEAD) + r" \\", r"\midrule"]
for k, i in enumerate(tab.index):
    cells = []
    for c, s in zip(COLS, text[k]):
        s = tex(s)
        mark = MK.get(c, {}).get(i, "")
        s = rf"\textbf{{{s}}}" if mark == "b" else rf"\underline{{{s}}}" if mark == "u" else s
        cells.append(s)
    lines_tex.append(" & ".join(cells) + r" \\")
    if tab.loc[i, "Model"] == LAST_LEARNED:
        lines_tex.append(r"\midrule")
lines_tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
(OUT / "model_comparison_table.tex").write_text("\n".join(lines_tex) + "\n")

# PNG render, 16:9: slide version keeps only the accuracy columns, cost and pros/cons (full set in .csv/.tex)
SLIDE = [("Model", "Model"), ("cv_mean", "Daily F1, CV\nmean (min–max)"), ("win_val", "Window hit\nval"),
         ("f1_2022", "Daily F1\n2022*"), ("win_2022", "Window hit\n2022*"), ("train_s", "Train\ntime (s)"),
         ("Pros", "Pros"), ("Cons", "Cons")]
fig = plt.figure(figsize=(13.33, 7.5))
ax = fig.add_axes([0.012, 0.08, 0.976, 0.9]); ax.axis("off")
widths = np.array([2.1, 2.0, 1.1, .95, 1.1, 1.0, 2.45, 2.7])
x = np.concatenate([[0], np.cumsum(widths)]) / widths.sum()
nr = len(text) + 1
rowh = 1 / (nr + .3)
fs = 11
right = {1, 2, 3, 4, 5}
fig.canvas.draw()
for j, (_, h) in enumerate(SLIDE):
    ax.text(x[j + 1] - .005 if j in right else x[j] + .005, 1 - rowh * .5, h, ha="right" if j in right else "left",
            va="center", fontsize=fs, weight="bold", linespacing=1.15)
ax.plot([0, 1], [1, 1], color=INK, lw=1.2); ax.plot([0, 1], [1 - rowh, 1 - rowh], color=INK, lw=.7)
for k, i in enumerate(tab.index):
    yy = 1 - rowh * (k + 1.5)
    m = tab.loc[i, "Model"]
    if m == OURS:
        ax.add_patch(plt.Rectangle((0, yy - rowh / 2), 1, rowh, fc="#e2f1ee", ec="none", zorder=0))
    for j, (c, _) in enumerate(SLIDE):
        s = text[k][COLS.index(c)]
        mark = MK.get(c, {}).get(i, "")
        color = COLOR[fam[m]] if (c == "Model" and fam[m] != "baseline") else ("#5c6f78" if c in ("Pros", "Cons") else INK)
        t = ax.text(x[j + 1] - .005 if j in right else x[j] + .005, yy, s, ha="right" if j in right else "left",
                    va="center", fontsize=fs, color=color,
                    weight="bold" if mark == "b" or (c == "Model" and m == OURS) else "normal")
        if mark == "u":
            bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
            ax.plot([bb.x0, bb.x1], [bb.y0 - .003, bb.y0 - .003], color=INK, lw=.8)
    if m == LAST_LEARNED:
        ax.plot([0, 1], [yy - rowh / 2, yy - rowh / 2], color=INK, lw=.5)
ax.plot([0, 1], [1 - rowh * nr, 1 - rowh * nr], color=INK, lw=1.2)
ax.set_ylim(1 - rowh * (nr + .1), 1.005)
fig.text(0.012, 0.03, "Bold = best, underline = second.  Window hit = reminded workout days whose 3-hour window contains the workout.  "
         "* Post-hoc, already-viewed 2022 period; never used for any choice.", fontsize=9.5, color="#5c6f78")
save(fig, "model_comparison_table")

# ---------------------------------------------------------------- printout
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
print("\n=== TABLE (model_comparison_table.csv) ===")
print(tab.round(2).to_string(index=False))
print("\n=== Fig 1 numbers (CV, %) ===")
print("daily F1:\n", gd.round(2).to_string()); print("window hit (conditional):\n", gt.round(2).to_string())
print("\n=== Fig 1(c) per-participant daily F1, validation (%) ===")
print(people[people.stage == "daily"].groupby("model").value.describe()[["count", "25%", "50%", "75%"]].mul([1, 100, 100, 100]).round(1).to_string())
print("\n=== Fig 2(a) daily F1 per fold (%) ===")
print(cv[cv.stage == "daily"].pivot(index="model", columns="test_start", values="f1").mul(100).round(1).to_string())
print("\n=== Fig 2(b) 95% CIs, paired participant bootstrap, VALIDATION (pts vs ours) ===")
print(boot.assign(**{k: boot[k] * 100 for k in ["observed", "diff", "ci_low", "ci_high"]}).round(2).to_string(index=False))
ph = pd.read_csv(HERE / "results" / "posthoc_bootstrap.csv")
names = {"Release HGB (frozen config)": OURS, "MLP (2 hidden layers)": "MLP", "Weekday routine rule": "Weekday rule",
         "Transformer encoder": "Transformer", "Weekday same-hour rule": "Weekday-hour rule"}
ph = ph.assign(model=ph.model.replace(names))
ph = ph[((ph.stage == "daily") & (ph.metric == "f1") & ph.model.isin(val[val.stage == "daily"].model)) |
        ((ph.stage == "hourly") & (ph.metric == WIN) & ph.model.isin(val[val.stage == "timing"].model))]
ph = ph[ph.model != OURS]
print("\n=== same CIs on the 2022 period (POST-HOC, already viewed; for comparison only) ===")
print(ph[["stage", "model", "metric", "observed_diff", "ci_low", "ci_high"]].assign(
    observed_diff=ph.observed_diff * 100, ci_low=ph.ci_low * 100, ci_high=ph.ci_high * 100).round(2).to_string(index=False))

# answers, derived from the CSVs
d = boot[(boot.stage == "daily") & (boot.metric == "f1")]
tied = d[(d.ci_low <= 0) & (d.ci_high >= 0)].model.tolist()
better = d[d.ci_low > 0].model.tolist()
worse = d[d.ci_high < 0].model.tolist()
t = boot[(boot.stage == "timing") & (boot.metric == WIN)]
tw = t[t.ci_high < 0].sort_values("diff")
pf = cv[cv.stage == "daily"].pivot(index="fold", columns="model", values="f1")
learned = [m for m in pf if fam[m] != "baseline"]
gap = (pf[learned].max(axis=1) - pf[OURS]) * 100
rank = pf[learned].rank(axis=1, ascending=False)[OURS].astype(int)
pt = cv[cv.stage == "timing"].pivot(index="fold", columns="model", values=WIN)
tgap = (pt.max(axis=1) - pt[OURS]) * 100
print("\n=== ANSWERS ===")
print(f"1. On validation, {', '.join(tied)} are statistically tied with ours on daily F1 (95% CI includes 0)"
      + (f"; {', '.join(better)} is slightly better (CI excludes 0, +{100 * d.set_index('model').loc[better[0], 'diff']:.1f} pts)" if better else "")
      + f"; {', '.join(worse)} are worse.")
print("2. Clearly worse on timing (window hit, CI below 0): "
      + "; ".join(f"{r.model} {100 * r['diff']:+.1f} pts [{100 * r.ci_low:.1f}, {100 * r.ci_high:.1f}]" for _, r in tw.iterrows()) + ".")
print(f"3. Daily: ours ranks {', '.join(map(str, rank.tolist()))} of {len(learned)} learned models in folds 1–5, "
      f"at most {gap.max():.1f} pts below the fold's best; timing: at most {tgap.max():.1f} pts below the fold's best "
      f"(ranks {', '.join(map(str, pt.rank(axis=1, ascending=False)[OURS].astype(int).tolist()))} of {pt.shape[1]}).")
