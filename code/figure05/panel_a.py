"""Fig. 5a: programs enriched in the top 10 genes of RECAST and of limma-trend, per population.

Drawn after scDRS Fig. 3 (Zhang et al. 2022, Nat Genet): rows are the 23 programs (data/programs.csv; regulons
italic), columns the 81 dataset-specific populations (data/populations.csv) in the subtype order of populations.py,
datasets of one subtype side by side (small gaps between subtypes, larger ones between compartments), each subtype
named under its columns.  One mark per program and population (data/pairs.csv, FDR < 0.05 within each collection):
blue = only RECAST's top 10 is enriched, orange = only that of limma-trend, left half blue and right half
orange = both, light grey = neither.  A black outline marks a program characteristic of the population (112 pairs);
hits on the 1,751 other pairs are paler.  The key sits in the corner under the program labels.  The panel is 180 mm
wide; its ink spans 0.4-179.6 mm, the slot that 01_draw.py gives it.
"""
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "common"))
from method_colours import apply_style, mm, save_fig, INK, RECAST       # noqa: E402
from populations import COLS, COMPARTMENTS, HEADERS, POPULATIONS     # noqa: E402
import compose as CF                                                     # noqa: E402
from panel_style import keep                                             # noqa: E402

apply_style()

LIMMA, NEITHER = "#D94801", "#EDEDED"
OTHER = 0.42                                 # strength of a method's colour on programs not characteristic


def tint(colour, a):                         # colour at strength a over white
    return tuple(1 - a * (1 - v) for v in to_rgb(colour))


# colours of a cell by (method, class of the pair); "both" is drawn as two halves
FILL = {(m, c): tint(h, 1.0 if c == "E" else OTHER) for m, h in (("recast", RECAST), ("limma", LIMMA)) for c in "EU"}
PAGE_W = 180.0
INK_X0, INK_X1 = 0.4, 179.6                  # the slot of panel a in 01_draw.py
ROW = 2.1                                    # mm per program row
GUTTER = 0.22                                # mm of white between neighbouring cells
SUB_GAP, COMP_GAP = 0.7, 1.3                 # mm added between subtypes / between compartments
LABEL_GAP = 1.0                              # program label -> first column, mm
SUB_LABEL_GAP = 0.6                          # matrix -> subtype labels, mm
OUT_LW = 0.45                                # pt: outline of a characteristic program, drawn in the gutter
TITLE_FS = 7.0                               # pt: title and subtitle, as in b and c
TITLE_X = 4.4                                # mm: where b's title starts too
TITLE = "Programs enriched in the top 10 genes"
Y0 = 10.0                                    # mm: top of the first row


def load():
    """The programs, the 81 populations in column order (x positions to be set) and the scored pairs."""
    prog = pd.read_csv(f"{HERE}/data/programs.csv").sort_values("row").reset_index(drop=True)
    pairs = pd.read_csv(f"{HERE}/data/pairs.csv")
    assert len(prog) == 23 and len(POPULATIONS) == 81 and len(pairs) == 23 * 81
    order = {(c, st): i for i, (c, st, _) in enumerate(COLS)}
    pops = POPULATIONS.copy()
    pops["col"] = [order[(c, st)] for c, st in zip(pops.comp, pops.state)]
    pops = pops.sort_values(["col", "lineage"]).reset_index(drop=True)
    pairs["agree"] = "neither"
    pairs.loc[pairs.hit_recast & pairs.hit_limma, "agree"] = "both"
    pairs.loc[pairs.hit_recast & ~pairs.hit_limma, "agree"] = "recast"
    pairs.loc[~pairs.hit_recast & pairs.hit_limma, "agree"] = "limma"
    pairs["row"] = pairs.program.map(dict(zip(prog.display, prog.index)))
    assert pairs.row.notna().all() and pairs.cls.value_counts().to_dict() == {"U": 1751, "E": 112}
    return prog, pops, pairs


def p_text(p):
    return f"P = {p:.3f}" if p < 0.1 else f"P = {p:.2f}"


def subtitle():                              # programs enriched per method, and the tests
    d = pd.read_csv(f"{HERE}/data/by_signature_length.csv").query("top == 10").set_index("pairs")
    c, o = d.loc["characteristic"], d.loc["other"]
    return (f"Characteristic programs: RECAST {c.recast:.0f}, limma-trend {c.limma:.0f} of {c.n:.0f} "
            f"({p_text(c.p)}); other programs: {o.recast:.0f} and {o.limma:.0f} of {o.n:,.0f} ({p_text(o.p)})")


def columns(pops, x_left, x_right):
    """Left edge of every column so that the last cell ends on x_right; returns (x, pitch)."""
    n = len(pops)
    gaps = [0.0] + [COMP_GAP if b.comp != a.comp else (SUB_GAP if b.col != a.col else 0.0)
                    for a, b in zip(pops.itertuples(), pops.iloc[1:].itertuples())]
    pitch = (x_right - x_left - sum(gaps) + GUTTER) / n
    x, xs = x_left, []
    for g in gaps:
        x += g
        xs.append(x)
        x += pitch
    return xs, pitch


def draw_panel(fig, ax, prog, pops, pairs, x_left, x_right):
    xs, pitch = columns(pops, x_left, x_right)
    cw = pitch - GUTTER
    assert abs(xs[-1] + cw - x_right) < 1e-6 and cw > 1.2, cw
    pops = pops.assign(x=xs)
    q = pairs.merge(pops[["lineage", "state", "x"]], on=["lineage", "state"], validate="many_to_one")
    y0 = Y0
    for ty, s, weight in ((2.5, TITLE, "bold"), (5.3, subtitle(), "normal")):       # the size of b and c kept
        keep(ax.text(TITLE_X, ty, s, fontsize=TITLE_FS, fontweight=weight, ha="left", va="baseline", color=INK),
             color=False, size=True)
    for r in q.itertuples():
        y = y0 + r.row * ROW
        if r.agree == "both":                                         # left half RECAST, right half limma-trend
            ax.add_patch(Rectangle((r.x, y + GUTTER / 2), cw / 2, ROW - GUTTER, facecolor=FILL["recast", r.cls], lw=0))
            ax.add_patch(Rectangle((r.x + cw / 2, y + GUTTER / 2), cw / 2, ROW - GUTTER,
                                   facecolor=FILL["limma", r.cls], lw=0))
        else:
            ax.add_patch(Rectangle((r.x, y + GUTTER / 2), cw, ROW - GUTTER,
                                   facecolor=FILL.get((r.agree, r.cls), NEITHER), lw=0))
        if r.cls == "E":                                              # around the cell, in the gutter
            ax.add_patch(Rectangle((r.x - GUTTER / 2, y), pitch, ROW, fill=False, edgecolor=INK, lw=OUT_LW, zorder=3))
    r = fig.canvas.get_renderer()
    prog_w = 0.0                                                   # program labels, regulons italic
    for i, p in prog.iterrows():
        t = ax.text(x_left - LABEL_GAP, y0 + (i + 0.5) * ROW, p.display, ha="right", va="center_baseline",
                    fontstyle="italic" if p.collection == "CollecTRI" else "normal", color=INK)
        prog_w = max(prog_w, t.get_window_extent(renderer=r).width / fig.dpi * 25.4)
    ybot = y0 + len(prog) * ROW
    for c in COMPARTMENTS:                                         # header per compartment
        sel = pops[pops.comp == c]
        cx0, cx1 = sel.x.min(), sel.x.max() + cw
        ax.plot([cx0, cx1], [y0 - 1.0] * 2, color=INK, lw=0.47, solid_capstyle="butt")
        t = ax.text((cx0 + cx1) / 2, y0 - 1.5, HEADERS.get(c, c), ha="center", va="baseline", color=INK)
        if t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi * 25.4 > cx1 - cx0:
            t.set_x(cx1); t.set_ha("right")                         # a name wider than its columns ends with them
    lab_h, names = 0.0, []                                         # subtype names under their columns, read upwards
    for ci, sel in pops.groupby("col"):
        t = ax.text((sel.x.min() + sel.x.max() + cw) / 2, ybot + SUB_LABEL_GAP, COLS[ci][2], rotation=90,
                    ha="center", va="top", color=INK)
        names.append(t.get_window_extent(renderer=r))
        lab_h = max(lab_h, names[-1].height / fig.dpi * 25.4)
    bottom = ybot + SUB_LABEL_GAP + lab_h
    s, line = 1.7, 2.6                                             # key: five lines in the corner under the
    left = x_left - LABEL_GAP - prog_w                             # program labels, left of the first subtype name
    lines = ((("recast", "RECAST only"),), (("limma", "limma-trend only"),), (("both", "both"), ("neither", "neither")),
             (("expected", "characteristic program"),), (("other", "other program"),))
    width = {}                                                     # the items of a column start at one x
    for items in lines:
        for j, (_, lab) in enumerate(items[:-1]):
            t = ax.text(0, 0, lab)
            width[j] = max(width.get(j, 0.0), t.get_window_extent(renderer=r).width / fig.dpi * 25.4)
            t.remove()
    key = []
    for n, items in enumerate(lines):
        ky = ybot + SUB_LABEL_GAP + 1.8 + s / 2 + n * line
        for j, (k, lab) in enumerate(items):
            key += key_item(ax, r, k, lab, left + sum(s + 0.8 + width[i] + 2.5 for i in range(j)), ky, s)
    pad = 0.8 / 25.4 * fig.dpi                                     # at least 0.8 mm from every subtype name
    assert not any(a.overlaps(b.padded(pad)) for a in key for b in names), "the key comes near a subtype name"
    return bottom


def key_item(ax, r, k, lab, kx, ky, s):
    """One swatch and its label with the swatch's left edge at kx; returns their extents."""
    if k == "other":                                               # the two paler colours side by side
        for i, m in enumerate(("recast", "limma")):
            ax.add_patch(Rectangle((kx + i * s / 2, ky - s / 2), s / 2, s, facecolor=FILL[m, "U"], lw=0))
    elif k == "expected":
        ax.add_patch(Rectangle((kx, ky - s / 2), s, s, fill=False, edgecolor=INK, lw=OUT_LW))
    elif k == "both":
        ax.add_patch(Rectangle((kx, ky - s / 2), s / 2, s, facecolor=RECAST, lw=0))
        ax.add_patch(Rectangle((kx + s / 2, ky - s / 2), s / 2, s, facecolor=LIMMA, lw=0))
    else:
        ax.add_patch(Rectangle((kx, ky - s / 2), s, s, facecolor=FILL.get((k, "E"), NEITHER), lw=0))
    t = ax.text(kx + s + 0.8, ky, lab, ha="left", va="center_baseline", color=INK)
    return [t.get_window_extent(renderer=r), ax.patches[-1].get_window_extent(renderer=r)]


def render(prog, pops, pairs, x_left, x_right):
    """The panel with its first column at x_left and its last cell ending at x_right."""
    H = Y0 + len(prog) * ROW + 24.0
    fig = plt.figure(figsize=(mm(PAGE_W), mm(H)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W); ax.set_ylim(H, 0); ax.axis("off")
    bottom = draw_panel(fig, ax, prog, pops, pairs, x_left, x_right)
    assert bottom < H - 0.3
    return fig


def draw(stem, outdir):
    """Draw Fig. 5a and save it as outdir/stem.{pdf,svg,png}.  The first column and the last cell's edge are found
    in three passes: each moves them by what the ink, measured as compose.py does, misses INK_X0 and INK_X1 by (the
    widest label's side bearing, the anti-aliased edge pixels)."""
    prog, pops, pairs = load()
    x_left, x_right = 34.0, INK_X1
    for _ in range(3):
        out = save_fig(render(prog, pops, pairs, x_left, x_right), stem, outdir)
        plt.close("all")
        (x0, _, x1, _), _ = CF._ink_box_mm(stem, outdir)
        x_left, x_right = x_left + INK_X0 - x0, x_right + INK_X1 - x1
    assert abs(x0 - INK_X0) < 0.05 and abs(x1 - INK_X1) < 0.05, (x0, x1)
    return out
