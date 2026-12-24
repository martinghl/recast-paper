"""Fig. 4a: the five references on a toy embedding, three rows of two maps.

The first map is a toy embedding of one atlas with its groups named: the target subtype T, its sibling subtypes, two
related lineages, an unrelated lineage and other cells (positions and sizes are made up).  Each other map shows one
reference: its cells in the colour of the reference (sibling subtypes orange, embedding neighbours blue, the others
grey), the target black, the other cells light grey.  The embedding neighbours are the n non-target cells nearest T's
mean position, n = the number of sibling cells, picked without labels; the dashed circle encloses them.  The rules and
the colours are stated in the legend, not in the panel.  The panel is one cell of the Fig. 4 grid (58.5 x 62 mm).
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import grid as GR                                                                       # noqa: E402
from method_colours import (apply_style, mm, save_fig, INK, SUB, HAIR, G550, G400, G300, G200,    # noqa: E402
                            RECAST, RECAST_D, WARN)

apply_style()
T_ROW, T_TICK, T_KEY = 6.0, 5.8, 5.6

# the toy embedding: group -> (x, y, cells, spread); S = sibling subtypes, R = a related lineage, U = an unrelated one.
# The siblings flank T and the related lineage lies a little further, so the embedding neighbours take some of it.
CLUSTERS = {"T": (2.7, 2.6, 40, 0.26), "S1": (1.5, 3.9, 35, 0.26), "S2": (1.5, 1.2, 35, 0.26),
            "R": (5.0, 3.45, 45, 0.30), "U": (8.3, 1.8, 55, 0.34)}
SIBLINGS, RELATED = ["S1", "S2"], ["R"]
XL = (0.0, 10.4)                     # the height of the frame follows the map boxes (set in draw)
YL = [0.0, 5.14]

REFS = ["sibling", "geometry", "broad", "global", "wrong"]
NAME = {"sibling": "sibling subtypes", "geometry": "embedding neighbours", "broad": "broad lineage",
        "global": "all other cells", "wrong": "unrelated lineage"}
DOTS = {"sibling": WARN, "geometry": RECAST, "broad": G550, "global": G550, "wrong": G550}
TEXT = {"sibling": WARN, "geometry": RECAST_D, "broad": INK, "global": INK, "wrong": INK}
HERO = ("sibling", "geometry")


def toy(seed=0):
    rng = np.random.default_rng(seed)
    return pd.concat([pd.DataFrame(rng.normal((x, y), s, size=(n, 2)), columns=["x", "y"]).assign(group=g)
                      for g, (x, y, n, s) in CLUSTERS.items()], ignore_index=True)


def reference(cells, ref):
    """Boolean mask of the reference's cells; the target never belongs to a reference."""
    g, other = cells.group, cells.group != "T"
    if ref == "geometry":
        n = int(g.isin(SIBLINGS).sum())
        cx, cy = cells.loc[~other, ["x", "y"]].mean()
        return np.hypot(cells.x - cx, cells.y - cy).where(other).rank(method="first") <= n
    if ref == "global":
        return other
    return g.isin({"sibling": SIBLINGS, "broad": SIBLINGS + RELATED, "wrong": ["U"]}[ref])


def frame(ax):
    ax.set_xlim(XL); ax.set_ylim(YL); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((XL[0], YL[0]), XL[1] - XL[0], YL[1] - YL[0], fill=False, ec=HAIR, lw=0.4))


def key_map(ax, cells, s):
    for grp, d in cells.groupby("group"):
        ax.scatter(d.x, d.y, s=s, c=INK if grp == "T" else G550, lw=0)
    labels = [("T", 3.5, 2.35, "left", True), ("sibling", 1.5, 5.1, "center", False),
              ("sibling", 2.3, 1.2, "left", False), ("related", 5.0, 4.95, "center", False),
              ("unrelated", 8.3, 3.15, "center", False)]
    texts = [ax.text(x, y, txt, ha=ha, va="center", fontsize=T_KEY, color=INK, fontweight="bold" if bold else "normal")
             for txt, x, y, ha, bold in labels]
    frame(ax)
    # every label clear of the others, of every dot (0.3 mm) and of the frame
    fig = ax.figure; fig.canvas.draw(); r = fig.canvas.get_renderer()
    px = fig.dpi / 25.4
    boxes = [t.get_window_extent(r) for t in texts]
    pts = ax.transData.transform(cells[["x", "y"]].to_numpy())
    fr = ax.transData.transform([(XL[0], YL[0]), (XL[1], YL[1])])
    for i, b in enumerate(boxes):
        assert not any(b.overlaps(o) for o in boxes[i + 1:]), labels[i][0]
        near = ((pts[:, 0] > b.x0 - .3 * px) & (pts[:, 0] < b.x1 + .3 * px) &
                (pts[:, 1] > b.y0 - .3 * px) & (pts[:, 1] < b.y1 + .3 * px))
        assert not near.any(), (labels[i][0], cells[near].round(2).values.tolist())
        assert fr[0, 0] + .3 * px < b.x0 and b.x1 < fr[1, 0] - .3 * px, labels[i][0]
        assert fr[0, 1] + .3 * px < b.y0 and b.y1 < fr[1, 1] - .3 * px, labels[i][0]


def mini_map(ax, cells, ref, s):
    t, m = cells.group == "T", reference(cells, ref)
    ax.scatter(cells.x, cells.y, s=s, c=G200, lw=0)
    ax.scatter(cells.x[m], cells.y[m], s=s, c=DOTS[ref], lw=0)
    ax.scatter(cells.x[t], cells.y[t], s=s, c=INK, lw=0)
    if ref == "geometry":
        cx, cy = cells.loc[t, ["x", "y"]].mean()
        r = np.hypot(cells.x[m] - cx, cells.y[m] - cy).max()
        ax.add_patch(Circle((cx, cy), r, fill=False, ec=RECAST_D, lw=0.4, ls=(0, (2, 1.5))))
    frame(ax)


def draw(stem, outdir, W=58.5, H=62.0):
    # one grid with b and c: the maps fill the same plotting band (9.6-56.4 mm) as b's matrix and c's bars, and the
    # titles of the first row sit on the baseline of b's and c's column headers (57.0 mm)
    cells = toy()
    fig = plt.figure(figsize=(mm(W), mm(H)))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])            # noqa: E731
    (BOT, TOP), (X0, X1), GX = GR.ROW1, GR.COL1, 2.0
    LIFT, GY = GR.HEAD - GR.ROW1[1], 2.9         # title baseline above its map; map-to-map gap holding a title
    MW_ = (X1 - X0 - GX) / 2
    MH_ = (TOP - BOT - 2 * GY) / 3
    YL[1] = (XL[1] - XL[0]) * MH_ / MW_
    maps = [("toy embedding", None)] + [(NAME[r], r) for r in REFS]
    for k, (title, ref) in enumerate(maps):
        row, col = divmod(k, 2)
        x0 = X0 + col * (MW_ + GX)
        y0 = TOP - row * (MH_ + GY) - MH_
        ax = box(x0, y0, MW_, MH_)
        key_map(ax, cells, s=0.9) if ref is None else mini_map(ax, cells, ref, s=0.9)
        fig.text((x0 + 0.2) / W, (y0 + MH_ + LIFT) / H, title, ha="left", va="baseline", fontsize=T_TICK,
                 color=INK if ref is None else TEXT[ref], fontweight="bold" if ref in HERO else "normal")
    return save_fig(fig, stem, outdir)
