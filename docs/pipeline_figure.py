"""README pipeline figure, redrawn from the report's teaser.py with the same data
(Participant A, forecast for Fri Jan 7 2022). Transparent canvas + white cards so it reads in light and dark mode."""
import datetime as dt
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": ["Helvetica", "DejaVu Sans"], "font.size": 11})
BLUE, BLUE_L, ORG, ORG_L, INK, MID, FAINT, GRY, GRN = (
    "#1f4e79", "#e8eff7", "#d2691e", "#fbeadb", "#111827", "#6b7280", "#9ca3af", "#e5e7eb", "#15803d")

W_IN, H_IN = 14, 4.2
fig = plt.figure(figsize=(W_IN, H_IN))
fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 140); ax.set_ylim(0, 42); ax.axis("off")


def box(x, y, w, h, fc, ec="none", lw=0, r=1.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, mutation_aspect=1))


CW, GAP, Y0, CH = 30.5, 5.5, 1.5, 39
xs = [1 + i * (CW + GAP) for i in range(4)]
steps = [("1", "HISTORY", "Last 4 weeks"), ("2", "MODEL 1", "Workout tomorrow?"),
         ("3", "MODEL 2", "Which hours?"), ("4", "OUTPUT", "Reminder")]
for x, (n, kicker, title) in zip(xs, steps):
    box(x, Y0, CW, CH, "white", ec="#d1d5db", lw=.8)
    ax.text(x + 2.2, Y0 + CH - 3.2, f"{n}  ·  {kicker}", fontsize=9, color=FAINT, weight="bold", va="center")
    ax.text(x + 2.2, Y0 + CH - 6.6, title, fontsize=14, color=INK, weight="bold", va="center")
for x in xs[:3]:
    ax.annotate("", (x + CW + GAP - .9, Y0 + CH / 2), (x + CW + .9, Y0 + CH / 2),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=FAINT, mutation_scale=14))

# 1. history calendar
x = xs[0]
W = set("12-13 12-14 12-15 12-16 12-17 12-19 12-21 12-22 12-23 12-24 12-27 12-28 12-29 01-05".split())
R = set("12-11 12-12 12-18 12-25 12-26 01-04".split())
d0, cs, gx, gy = dt.date(2021, 12, 10), 3.6, x + 3.2, Y0 + 22.5
for i, s in enumerate("FSSMTWT"):
    ax.text(gx + i * cs + 1.5, gy + 4.6, s, ha="center", fontsize=9, color=FAINT)
for n in range(28):
    k = (d0 + dt.timedelta(n)).strftime("%m-%d")
    fc, ec = (BLUE, BLUE) if k in W else (("white", "#cbd5e1") if k in R else (GRY, GRY))
    box(gx + (n % 7) * cs, gy - (n // 7) * cs, 3.0, 3.0, fc, ec=ec, lw=.8, r=.5, z=2)
for i, (fc, ec, s) in enumerate([(BLUE, BLUE, "workout"), ("white", "#cbd5e1", "rest"), (GRY, GRY, "unknown")]):
    lx = x + 3.4 + [0, 9.6, 16.8][i]
    box(lx, Y0 + 5.6, 2, 2, fc, ec=ec, lw=.8, r=.4, z=2)
    ax.text(lx + 2.8, Y0 + 6.6, s, fontsize=9.5, color=MID, va="center")
ax.text(x + CW / 2, Y0 + 2.4, "Dec 10 – Jan 6", ha="center", fontsize=9.5, color=FAINT)

# 2. model 1 probability
x = xs[1]; cx = x + CW / 2
ax.text(cx, Y0 + 23, "64.6%", ha="center", va="center", fontsize=34, weight="bold", color=BLUE)
ax.text(cx, Y0 + 17.6, "chance of a workout", ha="center", fontsize=10, color=MID)
bx, bw, by = x + 3.5, CW - 7, Y0 + 11.5
box(bx, by, bw, 1.6, GRY, r=.8, z=2)
box(bx, by, bw * .646, 1.6, BLUE, r=.8, z=3)
cut = bx + bw * .474
ax.plot([cut, cut], [by - 1.0, by + 2.6], color=ORG, lw=2, zorder=4, solid_capstyle="round")
ax.text(cut, by - 3, "cutoff 47.4%", ha="center", fontsize=9.5, color=ORG)
box(cx - 8.5, Y0 + 2.2, 17, 4.2, BLUE_L, r=2.1, z=2)
ax.text(cx, Y0 + 4.3, "✓  Send reminder", ha="center", va="center", fontsize=10.5, color=BLUE, weight="bold")

# 3. model 2 hourly scores
x = xs[2]
hrs = [.4, .2, .2, .2, .2, .3, .5, .6, .7, .7, .7, .7, .9, 5.4, 34.1, 48.1, 8.5, 3.2, .7, .7, .7, .7, .5, .4]
px, py, pw, ph = x + 2.8, Y0 + 8, 1.03, 18
box(px + 14 * pw - .15, py - .6, 3 * pw + .3, ph + 3.4, ORG_L, r=.6, z=1.5)
for i, v in enumerate(hrs):
    box(px + i * pw + .12, py, pw - .24, max(v / 48.1 * ph, .25), ORG if i in (14, 15, 16) else "#cbd5e1", r=.2, z=2)
ax.plot([px, px + 24 * pw], [py - .1, py - .1], color="#d1d5db", lw=.8, zorder=1.8)
for i, s in [(0, "0"), (6, "6"), (12, "12"), (18, "18"), (23, "23h")]:
    ax.text(px + i * pw + pw / 2, py - 2.4, s, fontsize=9, ha="center", color=FAINT)
ax.text(px + 15.5 * pw, py + ph + 1.1, "48%", fontsize=9.5, ha="center", color=ORG, weight="bold")
ax.text(px + .3, py + ph - 2, "best 3-hour window", fontsize=9.5, color=ORG, weight="bold")
ax.text(px + .3, py + ph - 5.2, "2–5 PM", fontsize=13, color=ORG, weight="bold")
ax.text(x + CW / 2, Y0 + 2.4, "scores all 24 hours", ha="center", fontsize=9.5, color=FAINT)

# 4. reminder notification
x = xs[3]; cx = x + CW / 2
box(x + 2.6, Y0 + 15, CW - 5.2, 14.5, "#f9fafb", ec="#e5e7eb", lw=.8, r=1.4, z=2)
ax.text(x + 4.4, Y0 + 26.6, "BODY COPILOT  ·  Thu night", fontsize=8, color=FAINT, weight="bold", va="center", zorder=3)
ax.text(x + 4.4, Y0 + 22.2, "Fri 2–5 PM", fontsize=19, color=INK, weight="bold", va="center", zorder=3)
ax.text(x + 4.4, Y0 + 18, "Best time  3 PM", fontsize=11, color=ORG, va="center", zorder=3)
ax.plot([x + 2.6, x + CW - 2.6], [Y0 + 11.6, Y0 + 11.6], color="#e5e7eb", lw=.8)
ax.text(cx, Y0 + 8.2, "Actual workouts", ha="center", fontsize=9.5, color=FAINT)
ax.text(cx, Y0 + 3.6, "✓  3 PM and 4 PM", ha="center", fontsize=12, color=GRN, weight="bold")

out = sys.argv[1] if len(sys.argv) > 1 else "docs/pipeline.png"
fig.savefig(out, dpi=200, transparent=True)
