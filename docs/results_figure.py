"""README results figure in the same style as pipeline_figure.py.
Numbers: final report, test set (Jan 6 - Sep 11, 2022; 4,025 labeled days, 24 people)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"], "font.size": 11})
BLUE, ORG, ORG_M, INK, MID, FAINT, GRY = "#1f4e79", "#d2691e", "#eab08a", "#111827", "#6b7280", "#9ca3af", "#e5e7eb"
BASE = "#cbd5e1"

fig = plt.figure(figsize=(14, 4.2))
fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 140); ax.set_ylim(0, 42); ax.axis("off")


def box(x, y, w, h, fc, ec="none", lw=0, r=1.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


CW, GAP, Y0, CH = 32.25, 3.0, 1.5, 39
xs = [1 + i * (CW + GAP) for i in range(4)]
cards = [
    ("MODEL 1", "Daily F1", "higher is better",
     [("Body Copilot", 76.4, "76.4%", BLUE), ("Weekday rule", 73.1, "73.1%", BASE), ("Always remind", 61.6, "61.6%", BASE)], 100),
    ("MODEL 1", "Rest-day reminders", "of 2,234 rest days · lower is better",
     [("Body Copilot", 380, "380", BLUE), ("Always remind", 2234, "2,234", BASE)], 2234),
    ("MODEL 2", "Timing hit rate", "on 1,342 correctly flagged workout days",
     [("3-hour window", 77.4, "77.4%", ORG), ("Exact hour", 60.8, "60.8%", ORG_M)], 100),
    ("END TO END", "Workouts correctly timed", "of 1,791 workout days",
     [("Body Copilot", 58.0, "58.0%", BLUE), ("Weekday rule", 53.9, "53.9%", BASE)], 100),
]
for x, (kicker, title, note, rows, vmax) in zip(xs, cards):
    box(x, Y0, CW, CH, "white", ec="#d1d5db", lw=.8)
    ax.text(x + 2.2, Y0 + CH - 3.2, kicker, fontsize=9, color=FAINT, weight="bold", va="center")
    ax.text(x + 2.2, Y0 + CH - 6.6, title, fontsize=14, color=INK, weight="bold", va="center")
    bw, step = CW - 4.4, 8.2
    top = Y0 + CH - 14.5 - (3 - len(rows)) * step / 2       # center 2-row cards vertically
    for i, (lab, v, txt, c) in enumerate(rows):
        y = top - i * step
        ax.text(x + 2.2, y + 2.6, lab, fontsize=10.5, color=INK if c != BASE else MID,
                weight="bold" if c != BASE else "normal", va="center")
        ax.text(x + 2.2 + bw, y + 2.6, txt, fontsize=12, color=c if c != BASE else MID, weight="bold", ha="right", va="center")
        box(x + 2.2, y - .6, bw, 1.6, GRY, r=.8, z=2)
        box(x + 2.2, y - .6, max(bw * v / vmax, 1.6), 1.6, c, r=.8, z=3)
    ax.text(x + CW / 2, Y0 + 2.4, note, ha="center", fontsize=9.5, color=FAINT)

out = sys.argv[1] if len(sys.argv) > 1 else "docs/results.png"
fig.savefig(out, dpi=200, transparent=True)
