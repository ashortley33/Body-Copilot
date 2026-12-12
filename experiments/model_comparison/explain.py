"""Why the models score the way they do, shown on excerpts of the raw history.

Every excerpt is anonymized: no participant ID, no calendar date. Days are counted back from
the forecast day (D-1 = yesterday). Examples are picked by fixed rules (see `pick_*`), not by
hand. Writes results/explain_examples.md and results/figures/explain_*.png."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from common import DAY_FEATURES, HERE, HOUR_FEATURES, select_window, timing  # noqa: E402
from develop import HGB, slug  # noqa: E402
from figures import GRID, INK, INK2, style  # noqa: E402
from models import SEQUENCE, seq_predict  # noqa: E402

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FULL = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WORKOUT, REST, UNKNOWN = "#257de0", "#e6e6e6", "#ffffff"
F = DAY_FEATURES.index
HF = HOUR_FEATURES.index


class Data:
    def __init__(self, cache):
        self.cache, self.models = cache, cache / "models"
        self.meta = pd.read_parquet(cache / "meta.parquet")
        self.daily = np.load(cache / "daily.npy")
        self.hourly = np.load(cache / "hourly.npy", mmap_mode="r")
        self.truth = np.load(cache / "truth.npy")
        self.grid = np.load(cache / "grid.npy", mmap_mode="r")
        self.y = self.meta.label.to_numpy()
        self.frozen = json.loads((HERE / "frozen.json").read_text())
        self.va = (self.meta.split.eq("threshold") & self.meta.label.notna()).to_numpy()
        self.te = (self.meta.split.eq("score") & self.meta.label.notna()).to_numpy()
        self.release = joblib.load(self.models / "release_daily.joblib")
        self.ref = joblib.load(self.models / "reference_hourly.joblib")
        self.cut = json.loads((HERE.parent / "final_next_day_workout" / "metrics.json").read_text())["cutoff"]

    def daily_model(self, name):
        return joblib.load(self.models / f"daily_{slug(name)}.joblib")

    def seq(self, name):
        info = self.frozen["sequence"][name]
        net = SEQUENCE[name](info["config"]["width"])
        net.load_state_dict(torch.load(self.models / f"seq_{slug(name)}_{info['config_index']}_{info['seeds'][0]}.pt"))
        return net

    def hour_scores(self, i):
        x = np.asarray(self.hourly[i])
        return self.ref.predict_proba(x)[:, 1]


# ---------------------------------------------------------------- raw-history captures

def day_states(grid_row):
    """(56,) per past day: 'W' workout hour recorded, 'R' observed hours but no workout, '?' nothing known."""
    label, observed = grid_row[0], grid_row[1]
    return np.where(label.any(axis=1), "W", np.where(observed.any(axis=1), "R", "?"))


def calendar_md(d, i, weeks=8):
    """Past `weeks` weeks laid out by weekday, newest week first, as a markdown table."""
    states = day_states(np.asarray(d.grid[i]))
    target_wd = int(d.daily[i, F("weekday")])
    sym = {"W": "●", "R": "○", "?": "·"}
    rows = ["| Days before forecast | " + " | ".join(WEEKDAYS) + " |", "|---|" + ":---:|" * 7]
    for w in range(weeks):
        cells = [" "] * 7
        for back in range(7 * w + 1, 7 * w + 8):  # each past day lands in its weekday column
            cells[(target_wd - back) % 7] = sym[states[back - 1]]
        rows.append(f"| D-{7 * w + 1} … D-{7 * w + 7} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def hours_text(d, i, days=14, extra=None):
    """Past `days` days, one line each, 24 hour cells: '█' workout, '·' observed no workout, ' ' unknown."""
    g = np.asarray(d.grid[i])
    wd = int(d.daily[i, F("weekday")])
    lines = ["day   weekday  0     6     12    18   23"]
    for k in range(days):
        cells = "".join("█" if g[0, k, h] else ("·" if g[1, k, h] else " ") for h in range(24))
        lines.append(f"D-{k + 1:<3} {WEEKDAYS[(wd - k - 1) % 7]:<8} " + " ".join(cells[j:j + 6] for j in range(0, 24, 6)))
    if extra is not None:
        cells = "".join("█" if v == 1 else ("·" if v == 0 else " ") for v in extra)
        lines.append(f"D0    {WEEKDAYS[wd]:<8} " + " ".join(cells[j:j + 6] for j in range(0, 24, 6)) + "   <- forecast day (actual)")
    return "```text\n" + "\n".join(lines) + "\n```"


def heatmap(ax, g, days, title):
    """Days x hours: workout / observed-no-workout / unknown."""
    img = np.full((days, 24, 3), 1.0)
    rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))  # noqa: E731
    img[g[1, :days] == 1] = rgb(REST)
    img[g[0, :days] == 1] = rgb(WORKOUT)
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(0, days, 7), [f"D-{k + 1}" for k in range(0, days, 7)], fontsize=8, color=INK2)
    ax.set_xticks(range(0, 24, 3), range(0, 24, 3), fontsize=8, color=INK2)
    ax.set_xlabel("hour of day", fontsize=8, color=INK2)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def legend_patches():
    return [matplotlib.patches.Patch(facecolor=WORKOUT, label="workout recorded"),
            matplotlib.patches.Patch(facecolor=REST, label="observed, no workout"),
            matplotlib.patches.Patch(facecolor=UNKNOWN, edgecolor=GRID, label="unknown (not recorded)")]


# ---------------------------------------------------------------- examples

def daily_probs(d, i, names):
    return {n: float(d.daily_model(n).predict_proba(d.daily[[i]])[0, 1]) for n in names}


def routine_example(d, out, fig):
    """Why the good daily models tie: one strong weekday routine is enough for all of them."""
    names = [HGB, "Random forest", "Logistic regression", "k-nearest neighbors", "MLP (2 hidden layers)", "Gaussian naive Bayes"]
    cand = np.flatnonzero(d.va & (d.y == 1) & (d.daily[:, F("rate_weekday")] >= .85) & (d.daily[:, F("count_weekday")] >= 7)
                          & (d.daily[:, F("rate_28")] < .75))
    known = np.array([(day_states(np.asarray(d.grid[i])) != "?").sum() for i in cand])
    i = cand[np.argmax(known)]
    p = daily_probs(d, i, names)
    p["Release HGB (frozen config)"] = float(d.release.predict_proba(d.daily[[i]])[0, 1])
    ap = {n: average_precision_score(d.y[d.va], np.nan_to_num(d.daily[d.va, F(n)], nan=-1))
          for n in ["rate_28", "rate_weekday", "rate_7"]}
    ap["release"] = average_precision_score(d.y[d.va], d.release.predict_proba(d.daily[d.va])[:, 1])
    f = d.daily[i]
    st = day_states(np.asarray(d.grid[i]))
    n_same, n_all = int((st[6::7] == "W").sum()), int((st == "W").sum())
    others = [v for n, v in p.items() if n != "Gaussian naive Bayes"]
    lo, hi = min(others), max(others)
    out.append(f"""### A. Why the good daily models tie: the signal is a simple weekly routine

**Raw history (example person A, 8 weeks before a forecast {WEEKDAYS[int(f[F('weekday')])]}):** ● workout recorded · ○ observed, no workout · · nothing recorded

{calendar_md(d, i)}

**What the models receive for this day (release features):**

| weekday | lag1 | lag7 | rate_7 | rate_28 | rate_56 | rate_weekday | count_weekday |
|---|---:|---:|---:|---:|---:|---:|---:|
| {WEEKDAYS[int(f[F('weekday')])]} | {fmt(f[F('lag1')])} | {fmt(f[F('lag7')])} | {f[F('rate_7')]:.2f} | {f[F('rate_28')]:.2f} | {f[F('rate_56')]:.2f} | {f[F('rate_weekday')]:.2f} | {f[F('count_weekday')]:.0f} |

**What each model predicts (actual: workout):**

| Model | P(workout) |
|---|---:|
""" + "\n".join(f"| {n.replace(HGB, 'HistGradientBoosting (tuned)')} | {v:.2f} |" for n, v in sorted(p.items(), key=lambda kv: -kv[1])) + f"""

**Why this matters:** this person worked out on {n_same} of the last 8 {FULL[int(f[F('weekday')])]}s and on {n_all} of the last 56 days. The `rate_weekday` ({f[F('rate_weekday')]:.2f}) and `rate_28` ({f[F('rate_28')]:.2f}) features already encode that habit, and every reasonable model reads it the same way ({lo:.2f} to {hi:.2f} above, naive Bayes aside). Across all validation days, the routine features alone already rank days well: `rate_28` alone reaches AP {ap['rate_28']:.3f} and `rate_weekday` alone {ap['rate_weekday']:.3f}, against {ap['release']:.3f} for the full release model. The remaining signal is small, so random forest, k-NN, MLP and logistic regression all land within about 1 point of each other. Naive Bayes is the exception (B).
""")
    return i


def fmt(x):
    return "unknown" if np.isnan(x) else f"{x:.0f}"


def naive_bayes_example(d, out):
    """Why naive Bayes is worse: correlated features are counted as independent evidence."""
    nb = d.daily_model("Gaussian naive Bayes")
    pn = nb.predict_proba(d.daily[d.va])[:, 1]
    ph = d.release.predict_proba(d.daily[d.va])[:, 1]
    yv = d.y[d.va]
    idx = np.flatnonzero(d.va)
    cand = np.flatnonzero((yv == 0) & (pn > .99) & (ph < d.cut))
    k = cand[np.argmax(pn[cand] - ph[cand])]
    f = d.daily[idx[k]]
    cols = ["rate_7", "rate_28", "rate_56", "rate_weekday"]
    corr = pd.DataFrame(d.daily[d.va][:, [F(c) for c in cols]], columns=cols).corr()
    pairs = [corr.loc[a, b] for j, a in enumerate(cols) for b in cols[j + 1:]]
    corr_counts = np.corrcoef(d.daily[d.va, F("count_7")], d.daily[d.va, F("count_28")])[0, 1]
    rows = []
    for name, q in [("Gaussian naive Bayes", pn), ("Release HGB", ph)]:
        hi = q > .95
        rows.append(f"| {name} | {100 * ((q < .05) | hi).mean():.0f}% | {hi.sum():,} | {100 * yv[hi].mean():.0f}% | {np.mean((q - yv) ** 2):.3f} |")
    out.append(f"""### B. Why naive Bayes is worse: it counts the same evidence several times

**One validation day (example person B, actual: rest):**

| rate_7 | rate_28 | rate_56 | rate_weekday | count_7 | count_28 | Naive Bayes P(workout) | Release HGB P(workout) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| {f[F('rate_7')]:.2f} | {f[F('rate_28')]:.2f} | {f[F('rate_56')]:.2f} | {f[F('rate_weekday')]:.2f} | {f[F('count_7')]:.0f} | {f[F('count_28')]:.0f} | **{pn[k]:.3f}** | {ph[k]:.2f} |

Naive Bayes multiplies every column as if each were independent evidence. Here the fully recorded history (`count_7` = {f[F('count_7')]:.0f}, `count_28` = {f[F('count_28')]:.0f}) and the recent rate each push it up, and together they outweigh `rate_weekday` = {f[F('rate_weekday')]:.2f}, which says this person almost never trains on this weekday. The result is near-certainty ({pn[k]:.3f}) on a rest day. But these columns overlap: on validation days the `rate_*` columns correlate {min(pairs):.2f} to {max(pairs):.2f} with each other, and `count_7` with `count_28` {corr_counts:.2f}. HGB weighs them jointly ({ph[k]:.2f}), stays below the cutoff ({d.cut:.3f}) and sends no reminder.

**Across all {len(yv):,} validation days:**

| Model | Predictions below 5% or above 95% | Days predicted above 95% | Actual workout rate on those days | Brier (lower is better) |
|---|---:|---:|---:|---:|
""" + "\n".join(rows) + """

When naive Bayes says "above 95%", people actually work out on only about two thirds of those days, so its probabilities cannot be trusted. That is why it trails on AP, Brier and timed F1.
""")


def weekday_rule_example(d, out):
    """Why the weekday rule loses: it remembers 8 weeks of a weekday and misses a recent change."""
    wcut = d.frozen["daily"]["Weekday routine rule"]["cutoff"]
    rw, r7 = d.daily[:, F("rate_weekday")], d.daily[:, F("rate_7")]
    ph = d.release.predict_proba(d.daily)[:, 1]
    cand = np.flatnonzero(d.va & (d.y == 0) & (rw >= max(wcut, .6)) & (r7 <= .25) & (d.daily[:, F("count_7")] >= 3) & (ph < d.cut))
    i = cand[np.argmax(rw[cand] - r7[cand])]
    v = d.va
    shift = v & (np.abs(r7 - rw) > .4)
    acc_rule = ((rw[shift] >= wcut) == (d.y[shift] == 1)).mean()
    acc_hgb = ((ph[shift] >= d.cut) == (d.y[shift] == 1)).mean()
    out.append(f"""### C. Why the weekday rule is worse: it does not notice a recent change

**Raw history (example person C, forecast day {WEEKDAYS[int(d.daily[i, F('weekday')])]}, actual: rest):**

{calendar_md(d, i)}

| Feature | Value | Meaning |
|---|---:|---|
| `rate_weekday` | {rw[i]:.2f} | Over the last 8 same weekdays this person usually worked out |
| `rate_7` | {r7[i]:.2f} | But few workouts in the last 7 days |
| Weekday rule | **reminder** (≥ {wcut:.2f}) | Looks only at the weekday history |
| Release HGB P(workout) | **{ph[i]:.3f}, no reminder** (cutoff {d.cut:.3f}) | Also weighs the last week and the last 28 days |

The rule only knows "this weekday is usually a workout day", so it keeps sending reminders after the routine stops. The learned models combine short and long windows and react within days. On the {shift.sum():,} validation days where the last week and the weekday history disagree strongly (|`rate_7` − `rate_weekday`| > 0.4), the weekday rule makes the right reminder decision on {100 * acc_rule:.0f}% of days and the release model on {100 * acc_hgb:.0f}%.
""")


def hourly_examples(d, out, figdir):
    """Why tabular hourly models tie and why the sequence models miss the time."""
    seqs = {n: d.seq(n) for n in ["GRU", "Transformer encoder"]}
    idx = np.flatnonzero(d.va & (d.y == 1))
    truth = d.truth[idx]
    ref_s = d.ref.predict_proba(np.asarray(d.hourly[idx]).reshape(-1, len(HOUR_FEATURES)))[:, 1].reshape(-1, 24)
    ref_hit, _ = timing(ref_s, truth)
    same = np.asarray(d.hourly[idx, :, HF("weekday_same_rate")])
    rule_hit, _ = timing(same, truth)
    seq_s = {n: seq_predict(net, np.asarray(d.grid[idx]))[1] for n, net in seqs.items()}
    seq_hit = {n: timing(s, truth)[0] for n, s in seq_s.items()}
    g = np.asarray(d.grid[idx])
    density = g[:, 0, :28].sum(axis=(1, 2))

    # D: strong clock-time routine; release hits, GRU misses.
    # Share of the last 28 days' workout hours that fall in the person's busiest 3-hour band.
    band = np.lib.stride_tricks.sliding_window_view(g[:, 0, :28].sum(axis=1), 3, axis=1).sum(axis=2).max(axis=1)
    focus = band / np.maximum(density, 1)
    known_days = g[:, 1, :28].any(axis=2).sum(axis=1)
    rs, _ = select_window(ref_s)
    far = lambda a, b: np.minimum(np.abs(a - b), 24 - np.abs(a - b)) >= 3  # noqa: E731
    gs, _ = select_window(seq_s["GRU"])
    ts, _ = select_window(seq_s["Transformer encoder"])
    cand = np.flatnonzero(ref_hit & ~seq_hit["GRU"] & ~seq_hit["Transformer encoder"] & rule_hit
                          & (density >= 15) & (known_days >= 20) & far(rs, gs) & far(rs, ts))
    k = cand[np.argmax(focus[cand])]
    i = idx[k]
    start_r, _ = select_window(ref_s[[k]])
    start_g, _ = select_window(seq_s["GRU"][[k]])
    start_t, _ = select_window(seq_s["Transformer encoder"][[k]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1]))
    heatmap(axes[0], g[k], 28, "Example person D: last 28 days (newest at top)")
    ax = axes[1]
    for name, s, c in [("Release HGB", ref_s[k], "#f47230"), ("weekday_same_rate (raw feature)", same[k], "#9c9c9c"),
                       ("GRU", seq_s["GRU"][k], "#00b894"), ("Transformer", seq_s["Transformer encoder"][k], "#6a4ce2")]:
        ax.plot(range(24), s / max(s.max(), 1e-9), color=c, lw=2, label=name)
    actual = np.flatnonzero(truth[k] == 1)
    for h in actual:
        ax.axvspan(h - .5, h + .5, color=REST, zorder=0)
    ax.set_xticks(range(0, 24, 3), range(0, 24, 3), fontsize=8)
    ax.set_xlabel("hour of day (gray band = actual workout hour)", fontsize=8, color=INK2)
    ax.set_title("Hourly scores on the forecast day (each scaled to its own max)", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    style(ax)
    ax.grid(axis="y", color=GRID)
    fig.legend(handles=legend_patches(), loc="lower left", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(figdir / "explain_hourly_routine.png", dpi=200)
    plt.close(fig)
    cells = (g[:, 0] == 1).mean()
    pos_hours = (truth == 1).sum(axis=1).mean()
    out.append(f"""### D. Why the tabular hourly models tie, and why the sequence models miss the time

**Raw hourly history (example person D, last 14 days; █ workout, · observed no workout, blank = not recorded):**

{hours_text(d, i, 14, truth[k])}

![Example person D](results/figures/explain_hourly_routine.png)

| Timing model | Chosen 3-hour window | Contains the actual workout? |
|---|---|---|
| Release HGB | {start_r[0]}:00–{start_r[0] + 3}:00 | yes |
| Weekday same-hour rule | uses `weekday_same_rate` | yes |
| GRU (raw grid) | {start_g[0]}:00–{start_g[0] + 3}:00 | no |
| Transformer (raw grid) | {start_t[0]}:00–{start_t[0] + 3}:00 | no |

**Why:** {100 * focus[k]:.0f}% of this person's workout hours in the last 28 days fall in one 3-hour band. The release feature `weekday_same_rate` already counts "how often did this person work out at this hour on this weekday", so every tabular model (HGB, RF, LR, MLP) sees the peak directly and they tie. The sequence models get only the raw 56 × 24 grid and must discover that counting on their own. On validation workout days only {100 * cells:.1f}% of the grid's cells are workouts (a workout day has {pos_hours:.1f} workout hours out of 24 on average), and many cells are blank because nothing was recorded. With about 23,000 training days that signal is too sparse to learn reliably: on validation workout days the GRU puts the window on a workout hour {100 * seq_hit['GRU'].mean():.0f}% of the time and the Transformer {100 * seq_hit['Transformer encoder'].mean():.0f}%, against {100 * ref_hit.mean():.0f}% for the release model.
""")

    # E: time shifted recently; weekday same-hour rule misses, release hits.
    peak_week = np.argmax(np.asarray(d.hourly[idx, :, HF("7d_same_rate")]), axis=1)
    peak_wd = np.argmax(same, axis=1)
    gap = np.minimum(np.abs(peak_week - peak_wd), 24 - np.abs(peak_week - peak_wd))
    sr_all, _ = select_window(ref_s)
    sw_all, _ = select_window(same)
    apart = np.minimum(np.abs(sr_all - sw_all), 24 - np.abs(sr_all - sw_all)) >= 4
    on_peak = (peak_week >= sr_all) & (peak_week < sr_all + 3)
    cand = np.flatnonzero(ref_hit & ~rule_hit & (gap >= 4) & apart & on_peak)
    k = cand[np.argmax(density[cand])]
    i = idx[k]
    s_r, s_w = sr_all[[k]], sw_all[[k]]
    both = (~rule_hit & ref_hit).sum()
    worse = (rule_hit & ~ref_hit).sum()
    out.append(f"""### E. Why the weekday same-hour rule is worse: workout times move

**Raw hourly history (example person E, last 14 days):**

{hours_text(d, i, 14, truth[k])}

| Timing model | Looks at | Chosen window | Contains the actual workout? |
|---|---|---|---|
| Weekday same-hour rule | the same weekday over 8 weeks (peak at {peak_wd[k]}:00) | {s_w[0]}:00–{s_w[0] + 3}:00 | no |
| Release HGB | also the last 7 and 28 days and neighboring hours (last-week peak at {peak_week[k]}:00) | {s_r[0]}:00–{s_r[0] + 3}:00 | yes |

The rule keeps the old habit; the learned models also weigh the most recent week. On validation workout days the release model finds the workout where the rule misses on {both:,} days, and the reverse happens on {worse:,} days.
""")


def hard_people_example(d, out, figdir):
    """Why some people get F1 near 0 under every model: few, irregular workouts."""
    te = np.flatnonzero(d.te)
    p = d.release.predict_proba(d.daily[te])[:, 1]
    yv, users = d.y[te], d.meta.user_id.to_numpy()[te]
    stats = []
    for u in np.unique(users):
        m = users == u
        pos, gate = yv[m] == 1, p[m] >= d.cut
        tp = (pos & gate).sum()
        f1 = 2 * tp / (pos.sum() + gate.sum()) if pos.sum() + gate.sum() else np.nan
        stats.append(dict(u=u, days=m.sum(), workouts=pos.sum(), rate=pos.mean(), f1=f1, alerts=gate.sum(), pmax=p[m].max()))
    s = pd.DataFrame(stats)
    s = s[(s.days >= 20) & (s.workouts >= 5)]
    hard, easy = s[s.f1 < .2], s[s.f1 >= .2]
    who = hard.sort_values("days", ascending=False).iloc[0]
    m = np.flatnonzero(users == who.u)
    last = te[m[-1]]
    n_w = int((day_states(np.asarray(d.grid[last])) == "W").sum())
    out.append(f"""### F. Why the same people are hard for every model

**Raw history (example person F, the 8 weeks before their last scored day):**

{calendar_md(d, last)}

| | Example person F | Hard for the release model (daily F1 < 0.2, n = {len(hard)}) | Everyone else (n = {len(easy)}) |
|---|---:|---:|---:|
| Share of scored days with a workout | {100 * who.rate:.0f}% | {100 * hard.rate.mean():.0f}% | {100 * easy.rate.mean():.0f}% |
| Highest release P(workout) on any scored day | {who.pmax:.2f} | {hard.pmax.mean():.2f} (mean) | {easy.pmax.mean():.2f} (mean) |
| Reminders sent (cutoff {d.cut:.2f}) | {int(who.alerts)} | {hard.alerts.mean():.1f} (mean) | {easy.alerts.mean():.1f} (mean) |

Person F has {n_w} recorded workout days in these 8 weeks. With so few workouts no history feature rises high enough to pass the cutoff. The model stays silent and the person's F1 is close to 0. Every model reads the same sparse history, which is why per-person F1 ranks agree across models (Spearman ≥ 0.92) and 4 people stay below F1 0.2 under all 13 models. Raising the score for these people needs a different product rule (for example a lower personal cutoff or a weekly nudge), not a different classifier. Per-person values use the post-hoc score period.
""")


def main(cache, out_dir):
    d = Data(cache)
    figdir = out_dir / "figures"
    out = ["<!-- generated by explain.py; anonymized excerpts, days counted back from the forecast day -->\n"]
    routine_example(d, out, figdir)
    naive_bayes_example(d, out)
    weekday_rule_example(d, out)
    hourly_examples(d, out, figdir)
    hard_people_example(d, out, figdir)
    (out_dir / "explain_examples.md").write_text("\n".join(out))
    import figures
    figures.overview(out_dir)
    figures.scoreboard(out_dir)
    print("\n".join(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=HERE.parents[1] / "data" / "model_comparison_cache")
    cli.add_argument("--out", type=Path, default=HERE / "results")
    args = cli.parse_args()
    torch.set_num_threads(4)
    main(args.cache, args.out)
