"""Snapshots of the real data that show its limitations (for slides and the README).

1. snapshot_coverage.png  every participant x every calendar day: what data exists
2. snapshot_person.png    one participant, 10 weeks x 24 hours: workouts, wear, gaps
3. snapshot_days.png      the same participant: a workout day, a worn day without a
                          workout (inferred rest) and a barely worn day (unknown)

No participant IDs. Figures 2 and 3 use relative day numbers instead of dates. The person and
window are chosen by a fixed rule (`pick_window`), not by hand."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIRST_SCORE, FIRST_VALID, HERE, read_inputs  # noqa: E402
from figures import INK, INK2, style  # noqa: E402

CLASSES = [("workout", "Workout recorded", "#257de0"), ("observed rest", "Rest, logged as rest", "#555555"),
           ("inferred rest", "Rest, inferred (watch worn ≥ 12 h, no workout)", "#b9b9b9"),
           ("unknown", "Stored, no label (outside the workout span, < 12 h worn, or unconfirmed)", "#f2a600"),
           ("none", "No data stored", "#ffffff")]
COLOR = {k: matplotlib.colors.to_rgb(c) for k, _, c in CLASSES}
SENSORS = ["heart_rate_bpm", "watch_steps_as_stored", "watch_active_energy_as_stored"]
HEART, ZERO_ONLY = "#d9d9d9", "#fbe7b5"  # hour has a heart-rate reading / only step or energy values (often 0)


def day_table(rows, meta):
    worn = rows.assign(w=rows[SENSORS].notna().any(axis=1)).groupby(["user_id", "date"]).w.sum().rename("worn_hours")
    d = meta.merge(worn.reset_index(), on=["user_id", "date"])
    d["cls"] = np.select([d.original == 1, d.original == 0, d.inferred_rest], ["workout", "observed rest", "inferred rest"], "unknown")
    return d


def legend_patches(keys):
    return [matplotlib.patches.Patch(facecolor=c, edgecolor="#c4c4c4", label=l) for k, l, c in CLASSES if k in keys]


def coverage(days, out):
    people = days.groupby("user_id").date.min().sort_values().index
    start, end = days.date.min(), days.date.max()
    n = (end - start).days + 1
    img = np.ones((len(people), n, 3))
    row = {u: i for i, u in enumerate(people)}
    for cls, color in COLOR.items():
        sel = days[days.cls == cls]
        img[sel.user_id.map(row).to_numpy(), (sel.date - start).dt.days.to_numpy()] = color
    active = days.groupby(days.date.dt.to_period("M")).user_id.nunique()
    fig, (top, ax) = plt.subplots(2, 1, figsize=(14, 8.6), gridspec_kw=dict(height_ratios=[1, 4.2]), sharex=False)
    top.bar(active.index.to_timestamp(), active.to_numpy(), width=25, color="#9c9c9c")
    top.set_xlim(start, end)
    top.xaxis.set_major_locator(matplotlib.dates.YearLocator())
    top.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    top.set_ylabel("people with\nany data", fontsize=8, color=INK2)
    top.set_title("How many participants have data each month", fontsize=9, color=INK, loc="left")
    style(top)
    top.grid(axis="y", color="#e6e6e6")
    ax.imshow(img, aspect="auto", interpolation="nearest",
              extent=(matplotlib.dates.date2num(start), matplotlib.dates.date2num(end + pd.Timedelta(days=1)), len(people), 0))
    ax.xaxis_date()
    for when, label in [(FIRST_VALID, "validation →"), (FIRST_SCORE, "2022 score →")]:
        for a in (top, ax):
            a.axvline(when, color=INK, lw=1, ls="--")
        ax.text(when, -1, label, fontsize=8, color=INK, ha="left", va="bottom")
    ax.set_ylabel(f"{len(people)} participants (one row each, sorted by first day)", fontsize=8, color=INK2)
    ax.set_yticks([])
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    shares = days.cls.value_counts(normalize=True)
    stored, span = len(days), sum((g.date.max() - g.date.min()).days + 1 for _, g in days.groupby("user_id"))
    fig.suptitle("The real dataset: most of each participant's timeline is missing or inferred", x=.01, ha="left", fontsize=12, color=INK)
    fig.text(.01, .935, f"Of the days between each person's first and last record, {100 * (1 - stored / span):.0f}% have no data stored. "
             f"Of stored days: {100 * shares['workout']:.0f}% workout, {100 * shares['inferred rest']:.0f}% rest inferred from wear, "
             f"only {100 * shares['observed rest']:.0f}% rest actually logged, {100 * shares['unknown']:.0f}% no label.",
             fontsize=8.5, color=INK2)
    fig.legend(handles=legend_patches(COLOR), loc="lower center", ncol=5, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, .05, 1, .92))
    fig.savefig(out / "snapshot_coverage.png", dpi=200)
    plt.close(fig)


def pick_window(days, length=70):
    """Person/window with every kind of day and a visible gap: maximize the rarest class count."""
    best, choice = -1, None
    for user, g in days.groupby("user_id"):
        cal = g.set_index("date").cls.reindex(pd.date_range(g.date.min(), g.date.max()), fill_value="none")
        if len(cal) < length:
            continue
        c = cal.to_numpy()
        for s in range(0, len(c) - length, 7):
            w = c[s:s + length]
            gap = max((len(run) for run in "".join("x" if v == "none" else "." for v in w).split(".")), default=0)
            counts = [(w == k).sum() for k in ["workout", "inferred rest", "unknown"]]
            if gap >= 5 and min(counts) > best:
                best, choice = min(counts), (user, cal.index[s], length)
    return choice


def person(rows, days, out):
    user, start, length = pick_window(days)
    dates = pd.date_range(start, periods=length)
    r = rows[(rows.user_id == user) & rows.date.isin(dates)]
    grid = np.ones((length, 24, 3))
    pos = (r.date - start).dt.days.to_numpy()
    worn = r[SENSORS].notna().any(axis=1).to_numpy()
    hr = r.heart_rate_bpm.notna().to_numpy()
    grid[pos[worn], r.hour.to_numpy()[worn]] = matplotlib.colors.to_rgb(ZERO_ONLY)  # counted as worn, no heart rate
    grid[pos[hr], r.hour.to_numpy()[hr]] = matplotlib.colors.to_rgb(HEART)
    wk = r.recorded_workout_hour.eq(1).to_numpy(dtype=bool, na_value=False)
    grid[pos[wk], r.hour.to_numpy()[wk]] = COLOR["workout"]
    d = days[(days.user_id == user)].set_index("date").reindex(dates)
    cls = d.cls.fillna("none").to_numpy()
    fig, (ax, side) = plt.subplots(1, 2, figsize=(9.5, 10), gridspec_kw=dict(width_ratios=[24, 1.4], wspace=.03))
    ax.imshow(grid, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(0, 24, 3), range(0, 24, 3), fontsize=8, color=INK2)
    ax.set_yticks(range(0, length, 7), [f"Day {k + 1}" for k in range(0, length, 7)], fontsize=8, color=INK2)
    ax.set_xlabel("hour of day", fontsize=8, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    side.imshow(np.array([COLOR[c] for c in cls])[:, None, :], aspect="auto", interpolation="nearest")
    side.set_xticks([0], ["day label"], fontsize=8, color=INK2, rotation=90)
    side.set_yticks([])
    for s in side.spines.values():
        s.set_visible(False)
    gaps = (cls == "none").sum()
    fig.suptitle("One real participant, 10 weeks (one row = one day)", x=.02, ha="left", fontsize=12, color=INK)
    zero = (~hr & worn).sum() / max(worn.sum(), 1)
    fig.text(.02, .955, f"{gaps} of {length} days have no data at all. {100 * zero:.0f}% of the hours counted as 'worn' have no heart rate, "
             "only step/energy values (often 0).", fontsize=8.5, color=INK2)
    handles = [matplotlib.patches.Patch(facecolor=HEART, label="hour with heart rate (watch worn)"),
               matplotlib.patches.Patch(facecolor=ZERO_ONLY, label="hour with only steps/energy: counted as worn, may not be"),
               matplotlib.patches.Patch(facecolor="white", edgecolor="#c4c4c4", label="hour with nothing recorded")] + legend_patches(
        {"workout", "inferred rest", "unknown", "none", "observed rest"} & set(cls))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.subplots_adjust(left=.1, right=.98, top=.93, bottom=.12)
    fig.savefig(out / "snapshot_person.png", dpi=200)
    plt.close(fig)
    return user, start, length


def three_days(rows, days, out, user, start, length):
    """Four real days: workout, inferred rest, and the two kinds of 'unknown'."""
    hr_hours = rows.assign(h=rows.heart_rate_bpm.notna()).groupby(["user_id", "date"]).h.sum().rename("hr_hours")
    days = days.join(hr_hours, on=["user_id", "date"])
    first_workout = days[days.original == 1].groupby("user_id").date.min()
    days["before_first"] = days.date < days.user_id.map(first_workout)
    window = days[(days.user_id == user) & days.date.between(start, start + pd.Timedelta(days=length - 1))]

    def best(frame, col="hr_hours"):
        return frame.sort_values([col, "date"], ascending=[False, True]).iloc[0]
    panels = [
        (best(window[window.cls == "workout"]), "Workout recorded", "label = WORKOUT"),
        (best(window[window.cls == "inferred rest"]), "Heart rate {hr} h, no workout recorded", "label = REST (inferred from wear)"),
        (best(window[(window.cls == "unknown") & window.before_first]), "Heart rate {hr} h, but before this\nperson's first recorded workout",
         "label = UNKNOWN (rest rule only applies inside the workout span)"),
    ]
    low = days[(days.cls == "unknown") & (days.worn_hours < 12)]  # in this data these days have 0 sensor hours
    in_window = low[(low.user_id == user) & low.date.isin(window.date)]
    pool = next(f for f in [in_window, low[low.user_id == user], low] if len(f))
    panels.append((best(pool, "worn_hours"), "stored day,\nbut nothing recorded ({worn} h)", "label = UNKNOWN (cannot tell rest from not wearing)"))
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), sharey=True)
    for ax, (day, head, label) in zip(axes, panels):
        r = rows[(rows.user_id == day.user_id) & (rows.date == day.date)].sort_values("hour")
        ax2 = ax.twinx()
        ax2.bar(r.hour, r.watch_steps_as_stored, color="#c9c9c9", width=.8)
        ax2.set_ylim(0, max(rows.watch_steps_as_stored.quantile(.995), 1))
        ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_visible(False)
        for hr in r.hour[r.recorded_workout_hour.eq(1).to_numpy(dtype=bool, na_value=False)]:
            ax.axvspan(hr - .5, hr + .5, color="#257de0", alpha=.18, zorder=0)
        ax.plot(r.hour, r.heart_rate_bpm, color="#ec4647", lw=2, marker="o", markersize=3, zorder=3)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xlim(-.5, 23.5)
        ax.set_ylim(40, 160)
        style(ax)
        ax.set_xticks(range(0, 24, 3), range(0, 24, 3), fontsize=8)
        ax.set_xlabel("hour of day", fontsize=8, color=INK2)
        inside = day.user_id == user and 0 <= (day.date - start).days < length
        who = f"Day {(day.date - start).days + 1}" if inside else ("Same person, other period" if day.user_id == user else "Another participant")
        ax.set_title(f"{who}: {head.format(hr=int(day.hr_hours), worn=int(day.worn_hours))}\n→ {label}",
                     fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", color="#e6e6e6")
        if r[SENSORS].isna().all().all():
            ax.text(11.5, 100, "no heart rate, steps or energy\nrecorded on this day", ha="center", va="center",
                    fontsize=10, color=INK2)
    axes[0].set_ylabel("heart rate (bpm, red line)", fontsize=8, color=INK2)
    fig.suptitle("Real days from the data: 'rested' and 'not recorded' look alike, so labels depend on rules",
                 x=.01, ha="left", fontsize=12, color=INK)
    fig.text(.01, .885, "Red line = hourly heart rate · gray bars = steps · blue band = recorded workout hour · "
             "gaps in the red line = no heart-rate reading. Panels 1–3 are the participant in snapshot_person.png.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(out / "snapshot_days.png", dpi=200)
    plt.close(fig)


def main(routine, sensors, cache, out):
    rows = read_inputs(routine, sensors)
    days = day_table(rows, pd.read_parquet(cache / "meta.parquet"))
    assert len(days) == days[["user_id", "date"]].drop_duplicates().shape[0]
    coverage(days, out)
    user, start, length = person(rows, days, out)
    three_days(rows, days, out, user, start, length)
    print("wrote snapshot_coverage.png, snapshot_person.png, snapshot_days.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("routine", type=Path)
    cli.add_argument("sensors", type=Path)
    cli.add_argument("--cache", type=Path, default=HERE.parents[1] / "data" / "model_comparison_cache")
    cli.add_argument("--out", type=Path, default=HERE / "results" / "figures")
    args = cli.parse_args()
    main(args.routine, args.sensors, args.cache, args.out)
