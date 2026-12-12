"""README header stat cards, same style as pipeline_figure.py.
Numbers: final report, test set (Jan 6 - Sep 11, 2022; 4,025 labeled days, 24 people)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"], "font.size": 11})
BLUE, ORG, INK, MID, FAINT = "#1f4e79", "#d2691e", "#111827", "#6b7280", "#9ca3af"

W, H = 12, 2.6
fig = plt.figure(figsize=(W, H))
fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 120); ax.set_ylim(0, 26); ax.axis("off")


def box(x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc="white", ec="#d1d5db", lw=.8))


CW, GAP = 37.3, 3.0
cards = [("MODEL 1", [("76.4%", BLUE)], "Daily F1", "test set, 4,025 days"),
         ("MODEL 2", [("77.4%", ORG)], "3-hour window hit", "on correctly flagged workout days"),
         ("MODEL 1", [("380", BLUE), ("  vs 2,234", FAINT)], "Rest-day reminders", "Body Copilot vs. always remind")]
fig.canvas.draw()
r = fig.canvas.get_renderer()
inv = ax.transData.inverted()
for i, (kicker, parts, label, sub) in enumerate(cards):
    x = 1 + i * (CW + GAP)
    box(x, 1, CW, 24)
    ax.text(x + 2.4, 21.6, kicker, fontsize=9, color=FAINT, weight="bold", va="center")
    # number parts laid out left to right on one baseline, then centred as a group
    sizes = [34 if j == 0 else 20 for j in range(len(parts))]
    texts = [ax.text(0, 12.6, s, fontsize=sz, color=c, weight="bold", va="baseline") for (s, c), sz in zip(parts, sizes)]
    widths = [inv.transform((t.get_window_extent(r).width, 0))[0] - inv.transform((0, 0))[0] for t in texts]
    cx = x + CW / 2 - sum(widths) / 2
    for t, w in zip(texts, widths):
        t.set_x(cx); cx += w
    ax.text(x + CW / 2, 8.2, label, ha="center", fontsize=12.5, color=INK, weight="bold")
    if sub:
        ax.text(x + CW / 2, 4.2, sub, ha="center", fontsize=9.5, color=FAINT)

out = sys.argv[1] if len(sys.argv) > 1 else "docs/stats.png"
fig.savefig(out, dpi=200, transparent=True)
