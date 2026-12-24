"""Supplementary Fig. 4: marker recovery (Fig. 3) in other sets of subtypes and with other weights.

  a  mean marker recovery of RECAST (blue, 95% bootstrap interval) and of the strongest other method on the same
     subtypes (open circle), for the 107 subtypes of Fig. 3 and for 12 other weightings or sets (their
     number in brackets)
  b  the paired difference, RECAST minus that method, with its 95% bootstrap interval
  right: the strongest other method, RECAST's rank, and the share of draws in which it is first

Run     python 01_draw.py
Output  out/S4_other_sets_of_subtypes.{pdf,svg,png}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import supplementary_style as S                    # noqa: E402
import pandas as pd                                # noqa: E402

D = pd.read_csv(f"{HERE}/data/recovery_by_set.csv")
assert len(D) == 13 and D.units.iloc[0] == 107 and D.block.iloc[0] == "main"
W, ROW, TOP = 180.0, 4.6, 13.0
X_A, W_A, X_B, W_B = 61.0, 36.0, 102.0, 33.0       # left edge and width of a and b, mm
X_NAME, X_RANK, X_FIRST = 138.5, 163.5, 174.0      # the three text columns
# ---- a title per block, then its sets
rows, y = [], TOP
for i, (block, g) in enumerate(D.groupby("block", sort=False)):
    y += 1.4 if i else 0.0
    if block != "main":
        rows.append(("title", block, y + ROW / 2))
        y += ROW
    for r in g.itertuples():
        rows.append(("set", r, y + ROW / 2))
        y += ROW
BOTTOM = y + 0.8
P = S.Page(W, BOTTOM + 11.0)
ax_a = P.ax(X_A, TOP, W_A, BOTTOM - TOP)
ax_b = P.ax(X_B, TOP, W_B, BOTTOM - TOP)
for ax, lim, ticks in ((ax_a, (18, 54), [20, 30, 40, 50]), (ax_b, (-9, 11), [-5, 0, 5, 10])):
    ax.set_ylim(BOTTOM, TOP)
    S.frame(ax, spines=("bottom",))
    ax.set_yticks([])
    ax.set_xlim(lim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t).replace("-", "\u2212") for t in ticks])
S.refline(ax_b, x=0)
ax_a.set_xlabel("Marker recovery (%)")
ax_b.set_xlabel("Difference (points)")
# ---- the rows
def interval(ax, lo, mid, hi, yc):
    assert ax.get_xlim()[0] < lo <= mid <= hi < ax.get_xlim()[1]
    ax.plot([lo, hi], [yc, yc], color=S.RECAST, lw=1.0, zorder=2)
    ax.scatter([mid], [yc], s=16, color=S.RECAST, edgecolors="white", linewidths=0.4, zorder=4)


for kind, r, yc in rows:
    if kind == "title":
        P.text(0.5, yc, r, ha="left", va="center", fontweight="bold")
        continue
    bold = dict(fontweight="bold") if r.block == "main" else {}
    P.text(X_A - 3.0, yc, f"{r.label} ({r.units})", ha="right", va="center", **bold)
    interval(ax_a, 100 * r.recast_lo, 100 * r.recast, 100 * r.recast_hi, yc)
    interval(ax_b, 100 * r.diff_lo, 100 * r.difference, 100 * r.diff_hi, yc)
    ax_a.scatter([100 * r.next_mean], [yc], s=13, facecolor="white", edgecolor=S.DE, linewidths=0.8, zorder=5)
    P.text(X_NAME, yc, r.next_name, ha="left", va="center")
    P.text(X_RANK, yc, f"{r.rank}", ha="center", va="center", **bold)
    P.text(X_FIRST, yc, f"{100 * r.first_share:.0f}%", ha="center", va="center", **bold)
# ---- column heads; the key of a is its head
key = P.ax(X_A, 0.0, W_A, TOP)
key.set_xlim(0, W_A)
key.set_ylim(TOP, 0)
key.axis("off")
key.plot([2.0, 6.0], [6.4, 6.4], color=S.RECAST, lw=1.0)
key.scatter([4.0], [6.4], s=16, color=S.RECAST, edgecolors="white", linewidths=0.4, zorder=3)
key.scatter([4.0], [10.0], s=13, facecolor="white", edgecolor=S.DE, linewidths=0.8)
key.text(7.6, 6.4, "RECAST", va="center")
key.text(7.6, 10.0, "strongest other method", va="center")
heads = [(X_B + W_B / 2, "RECAST \u2212\nstrongest other", "center"), (X_NAME, "Strongest\nother method", "left"),
         (X_RANK, "Rank", "center"), (X_FIRST, "First in\n(draws)", "center")]
for x, s, ha in heads:
    P.text(x, TOP - 1.2, s, ha=ha, va="bottom", linespacing=1.05)
P.letter(X_A - 6.0, 0.6, "a")
P.letter(X_B - 2.0, 0.6, "b")
# ---- checks: no text meets another text or leaves the page
P.fig.canvas.draw()
rend = P.fig.canvas.get_renderer()
boxes = [(t.get_text(), t.get_window_extent(rend)) for t in list(P.fig.texts) + list(key.texts)]
for i, (s, a) in enumerate(boxes):
    assert a.x0 > 0 and a.x1 < W / 25.4 * P.fig.dpi, s
    assert not any(a.overlaps(b) for _, b in boxes[i + 1:]), s
P.save(f"{HERE}/out", "S4_other_sets_of_subtypes")
print("S4_other_sets_of_subtypes", dict(sets=len(D), page_mm=(W, round(P.H, 1))))
