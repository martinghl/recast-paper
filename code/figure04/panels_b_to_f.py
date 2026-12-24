"""Fig. 4b-f: how the choice of reference changes the genes RECAST selects (15 Zhao subtypes).

  b  panel_b  TCL1A+ naive B cells: ranks of the top genes with a sibling and with a global reference
  c  panel_c  marker recovery of the curated subtype panel and of a broad-lineage CellMarker panel, per reference
  d  panel_d  marker recovery and one-vs-rest AUROC over the five references, box plots
  e  panel_e  marker recovery per subtype and reference, with the mean row
  f  panel_f  recovery with an embedding-based reference made without labels
              (embedding neighbours, clusters without labels) against the sibling subtypes
Each panel is one cell of the Fig. 4 grid (58.5 x 62 mm); text is 6.2 pt at the 183-mm build width.
Data: data/reference_metrics.csv, data/reference_top_genes.json, data/reference_independent_panels.csv.  Panels are saved to OUT (set by 01_draw.py).
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, to_rgba

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
from panel_style import keep   # noqa: E402
import grid as GR              # noqa: E402  (the lines shared by the six panels)
from method_colours import (apply_style, mm, thin, save_fig, INK, SUB, HAIR, G700, G550, G400, G300, G200, G100,
                      RECAST, RECAST_D, RECAST_L, RECAST_XL, DE, DE_L, REF_FREE, NULLC, NULL_L, WARN, BIO, recast_cmap)

OUT = os.path.join(HERE, "out", "panels")
apply_style()

# ---- ONE type scale shared by every Fig. 4 panel (rendered 1:1 by the composer) --------------------
T_AXIS  = 6.6      # axis titles
T_ROW   = 6.0      # reference / category row labels
T_TICK  = 5.8      # tick labels, in-cell values, keys, notes
T_DENSE = 5.6      # the 15 subtype row labels of panel e (the only text below 5.8)

# ---- the 5 references: order from the target outwards, display label, colour ----
# Keys of the tables: geometry = embedding neighbours, global = all other cells, wrong = unrelated lineage.
REF_ORDER = ["sibling", "geometry", "broad", "global", "wrong"]
REF_ROW   = {"sibling": "sibling subtypes", "geometry": "embedding neighbours", "broad": "broad lineage",
             "global": "all other cells", "wrong": "unrelated lineage"}
REF_SHORT = {"sibling": "sibling\nsubtypes", "geometry": "embedding\nneighbours", "broad": "broad\nlineage",
             "global": "all other\ncells", "wrong": "unrelated\nlineage"}
# ONE reference -> colour map, used identically by EVERY Fig. 4 panel that colours by reference
# (b column headers, c bars, d boxes, e column headers, f). Three tones:
#   WARN   = the sibling subtypes, picked by labels (hero, bold label)
#   RECAST = the embedding neighbours, picked without labels (hero, bold label)
#   DE_L   = every other reference -- ONE uniform neutral
REF_COL   = {"sibling": WARN, "geometry": RECAST, "broad": DE_L, "global": DE_L, "wrong": DE_L}
# TEXT colours: DE_L and NULLC are too faint for 6 pt type on white (about 2.5:1), so labels use ink, dark blue or WARN.
REF_TXT   = {"sibling": WARN, "geometry": RECAST_D, "broad": INK, "global": INK, "wrong": INK}
HERO = ("sibling", "geometry")


def _rect(fw, fh, x, y, w, h):
    """mm box (x,y = lower-left, measured from the figure's lower-left) -> figure-fraction rect."""
    return [x / fw, y / fh, w / fw, h / fh]

def _tw(fig, txt, fs, **kw):
    """Rendered width of `txt` at `fs` points, in millimetres."""
    t = fig.text(0, 0, txt, fontsize=fs, **kw)
    w = t.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


def _bare(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(length=2.2)

def _floor_cmap():
    """recast_cmap() with a VISIBLE light-neutral floor instead of pure white, so a genuine
    Recall = 0 cell can never be read as an empty / missing cell. Anchors are §6 tokens."""
    return LinearSegmentedColormap.from_list("recast_floor", [G100, RECAST_XL, RECAST, RECAST_D])


# ================================================================= d — recovery and AUROC per reference
def panel_d():
    # after Dann et al. 2023 (Nat Genet, Fig. 3b): one open box per reference in two facets, the subtypes as dots
    # and a grey line joining each subtype across the references (the values are paired).  Tukey boxes: the box
    # spans the quartiles, the whiskers reach the furthest value within 1.5 IQR, the thick line is the median.
    m = pd.read_csv(f"{HERE}/data/reference_metrics.csv")
    refs = REF_ORDER
    xx = {r: i for i, r in enumerate(refs)}
    FW, FH = 58.5, 62.0
    AX_Y, AX_H = GR.ROW2[0], GR.ROW2[1] - GR.ROW2[0]                 # the grid: d below a
    AX_W = 22.6
    AXL_X, AXR_X = GR.COL1[0], GR.COL1[1] - AX_W
    fig = plt.figure(figsize=(mm(FW), mm(FH)))
    axL = fig.add_axes(_rect(FW, FH, AXL_X, AX_Y, AX_W, AX_H))
    axR = fig.add_axes(_rect(FW, FH, AXR_X, AX_Y, AX_W, AX_H))
    for ax, col, lo, hi, ticks, tlab, chance, ttl in [
            (axL, "recall20", -0.03, 1.03, [0, 0.5, 1.0], ["0", "0.5", "1.0"], None, "Marker recovery"),
            (axR, "auroc", 0.20, 1.03, [0.25, 0.5, 0.75, 1.0], ["0.25", "0.5", "0.75", "1.0"], 0.5,
             "One-vs-rest AUROC")]:
        M = m.pivot_table(index=["lineage", "target"], columns="reference", values=col)[refs]
        for _, row in M.iterrows():
            ax.plot(range(len(refs)), row.values, color=G300, lw=0.35, alpha=0.8, zorder=1)
        for r in refs:
            v = M[r].values
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            inside = v[(v >= q1 - 1.5 * (q3 - q1)) & (v <= q3 + 1.5 * (q3 - q1))]
            c = REF_COL[r] if r in HERO else G550
            x0 = xx[r]
            ax.fill([x0 - 0.32, x0 + 0.32, x0 + 0.32, x0 - 0.32], [q1, q1, q3, q3],
                    facecolor=to_rgba(c, 0.16) if r in HERO else G100, edgecolor="none", zorder=2)
            ax.plot([x0 - 0.32, x0 + 0.32, x0 + 0.32, x0 - 0.32, x0 - 0.32], [q1, q1, q3, q3, q1],
                    color=c, lw=0.7, zorder=3)
            for a, b in ((inside.min(), q1), (q3, inside.max())):
                ax.plot([x0, x0], [a, b], color=c, lw=0.7, zorder=3)
            for w in (inside.min(), inside.max()):
                ax.plot([x0 - 0.18, x0 + 0.18], [w, w], color=c, lw=0.7, zorder=3)
            ax.plot([x0 - 0.32, x0 + 0.32], [med, med], color=c if r in HERO else G700, lw=1.1, zorder=4)
            ax.scatter(np.full(len(v), x0), v, s=1.8, color=c, lw=0, zorder=2.5)
        if chance is not None:
            ax.axhline(chance, color=SUB, lw=0.6, ls=(0, (2.6, 1.8)), zorder=0.5)
            ax.text(-0.45, chance + 0.012, "chance", ha="left", va="bottom", fontsize=T_TICK, color=SUB)
        ax.set_ylim(lo, hi); ax.set_xlim(-0.55, len(refs) - 0.45)
        ax.set_yticks(ticks); ax.set_yticklabels(tlab, fontsize=T_TICK)
        ax.set_xticks(range(len(refs)))
        ax.set_xticklabels([REF_SHORT[r] for r in refs], rotation=90, ha="center", va="top", linespacing=0.95,
                           fontsize=T_DENSE)          # two lines, vertical, as the column headers of e
        for t, r in zip(ax.get_xticklabels(), refs):
            t.set_color(REF_TXT[r]); t.set_fontweight("bold" if r in HERO else "normal")
        _bare(ax)
        ax.tick_params(axis="x", length=0, pad=1.6)       # the names hang from the box; no tick marks
        ax.set_title(ttl, fontsize=T_AXIS, color=INK, pad=3)
    return save_fig(fig, "panel_d", OUT)


# ================================================================= e — subtypes × references heat map
STATE_ORDER = [("zhao_Mono", "CD14+ Mo"), ("zhao_Mono", "CD16+ Mo"), ("zhao_Mono", "MerTK+ Mo"),
               ("zhao_CD8", "CCR7+ CD8"), ("zhao_CD8", "CRCR3+ CD8"), ("zhao_CD8", "CX3CR1+ CD8"), ("zhao_CD8", "CXCR6+ CD8"),
               ("zhao_CD4", "CCR7+ CD4"), ("zhao_CD4", "CXCR3+ CD4"), ("zhao_CD4", "Treg"),
               ("zhao_B", "TCL1A+ naive B"), ("zhao_B", "Classical mem B"),
               ("zhao_B", "CD11c+ mem B"), ("zhao_B", "ZBTB32+ mem B"), ("zhao_B", "MZB")]
LIN_LABEL = {"zhao_Mono": "Mono", "zhao_CD8": "CD8 T", "zhao_CD4": "CD4 T", "zhao_B": "B"}

def panel_e():
    m = pd.read_csv(f"{HERE}/data/reference_metrics.csv")
    piv = m.pivot_table(index=["lineage", "target"], columns="reference", values="recall20")[REF_ORDER]
    M = np.array([piv.loc[k].values for k in STATE_ORDER])            # subtypes x references
    mean_row = M.mean(0)                                              # = summary per-ref means
    nS, nR = len(STATE_ORDER), len(REF_ORDER)

    FW, FH = 58.5, 62.0
    MX, MW = GR.COL2[0], GR.COL2[1] - GR.COL2[0]                     # the grid: e below b
    GAP = 1.4                           # between the matrix and the mean row
    RH = (GR.ROW2[1] - GR.ROW2[0] - GAP) / (nS + 1)                  # row pitch: matrix + mean row fill the box
    RY = GR.ROW2[0]                     # mean-row strip (own axes: no NaN spacer to misread)
    MY, MH = RY + RH + GAP, nS * RH
    cmap = _floor_cmap()

    fig = plt.figure(figsize=(mm(FW), mm(FH)))
    ax  = fig.add_axes(_rect(FW, FH, MX, MY, MW, MH))
    axm = fig.add_axes(_rect(FW, FH, MX, RY, MW, RH))
    im  = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    axm.imshow(mean_row[None, :], cmap=cmap, vmin=0, vmax=1, aspect="auto")

    for a, nrow in ((ax, nS), (axm, 1)):
        for x in np.arange(-0.5, nR, 1): a.axvline(x, color=G300, lw=0.5, zorder=4)
        for y in np.arange(-0.5, nrow, 1): a.axhline(y, color=G300, lw=0.5, zorder=4)
        a.add_patch(Rectangle((-0.5, -0.5), nR, nrow, fill=False, ec=G400, lw=0.7, zorder=5))
        for sp in a.spines.values(): sp.set_visible(False)
        a.set_xticks([]); a.tick_params(length=0)
        a.set_xlim(-0.5, nR - 0.5); a.set_ylim(nrow - 0.5, -0.5)   # pin: brackets must not autoscale

    # column headers: VERTICAL, centred on their own column. A 45-degree lean puts a 9 mm label
    # over the next 2 columns at this 5 mm pitch -> mis-assignment risk; 90 degrees cannot.
    for j, r in enumerate(REF_ORDER):
        ax.text(j, -0.72, REF_SHORT[r], rotation=90, ha="center", va="bottom", linespacing=1.0,
                fontsize=T_TICK, color=REF_TXT[r], clip_on=False,
                fontweight="bold" if r in HERO else "normal")

    _STATE_FIX = {"CRCR3+ CD8": "CXCR3+ CD8"}                        # upstream typo CRCR3->CXCR3 (display only)
    ax.set_yticks(range(nS))
    ax.set_yticklabels([_STATE_FIX.get(t, t) for (_, t) in STATE_ORDER], fontsize=T_DENSE)
    ax.tick_params(axis="y", length=0, pad=2.2)
    axm.set_yticks([0]); axm.set_yticklabels([f"mean ({nS})"], fontsize=T_TICK, fontweight="bold")
    axm.tick_params(axis="y", length=0, pad=2.2)

    # lineage brackets: placed in AXES-fraction x (get_yaxis_transform) so they can never
    # stretch the data limits into a phantom empty column, and cleared from the row names.
    BR_X, LB_X = -(MX - GR.BRACKET) / MW, -(MX - GR.BRACKET_TEXT) / MW      # as b's brackets
    lin_rows = {}
    for i, (lin, _) in enumerate(STATE_ORDER): lin_rows.setdefault(lin, []).append(i)
    for lin, rows in lin_rows.items():
        y0, y1 = min(rows) - 0.4, max(rows) + 0.4
        ax.plot([BR_X, BR_X], [y0, y1], transform=ax.get_yaxis_transform(),
                color=SUB, lw=0.8, clip_on=False, zorder=6)
        ax.text(LB_X, (y0 + y1) / 2, LIN_LABEL[lin], transform=ax.get_yaxis_transform(),
                rotation=90, ha="center", va="center", fontsize=T_TICK, color=SUB, clip_on=False)
    ax.set_xlim(-0.5, nR - 0.5); ax.set_ylim(nS - 0.5, -0.5)

    # annotate the mean row
    for j in range(nR):
        axm.text(j, 0, f"{mean_row[j]:.2f}", ha="center", va="center",
                 fontsize=T_TICK, color="white" if mean_row[j] > 0.6 else INK,
                 fontweight="bold", zorder=6)

    cax = fig.add_axes(_rect(FW, FH, MX, GR.CBAR[0], 22.0, GR.CBAR[1]))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=T_TICK, length=2, pad=1.2)
    cb.outline.set_edgecolor(G400); cb.outline.set_linewidth(0.5)   # the ramp's floor is light: box it
    fig.text((MX - 0.8) / FW, (GR.CBAR[0] + GR.CBAR[1] / 2) / FH, "Marker recovery", ha="right", va="center",
             fontsize=T_TICK, color=INK)
    return save_fig(fig, "panel_e", OUT)


# ================================================================= b — top genes, sibling vs global reference
def panel_b():
    # the first eight genes of each list, grouped by where they rank among the first eight: with the sibling
    # subtypes only, with both references, with all other cells only.  The groups are brackets at the left, drawn
    # as the lineage brackets of e; the gene names stay plain (no coloured text).
    g = json.load(open(f"{HERE}/data/reference_top_genes.json"))["zhao_B|TCL1A+ naive B"]
    sib, glob = g["sibling"], g["global"]                            # each a rank-ordered top-20 list
    def strength(gene, lst): return (20 - lst.index(gene)) if gene in lst else np.nan
    union = list(dict.fromkeys(sib[:8] + glob[:8]))                  # top-8 of each, de-duped
    rows = []
    for gene in union:
        ss, gs = strength(gene, sib), strength(gene, glob)
        in_s, in_g = gene in sib[:8], gene in glob[:8]
        cat = "state" if (in_s and not in_g) else "identity" if (in_g and not in_s) else "shared"
        rows.append((gene, ss, gs, cat, (0 if np.isnan(ss) else ss) - (0 if np.isnan(gs) else gs)))
    order = {"state": 0, "shared": 1, "identity": 2}
    rows.sort(key=lambda r: (order[r[3]], -r[4]))
    genes = [r[0] for r in rows]
    Mg = np.array([[r[1], r[2]] for r in rows])                      # genes x [sibling, global]
    catc = [r[3] for r in rows]
    nG = len(genes)

    FW, FH = 58.5, 62.0
    MX, MW = GR.COL2[0], GR.COL2[1] - GR.COL2[0]                     # the grid: b above e
    MY, MH = GR.ROW1[0], GR.ROW1[1] - GR.ROW1[0]
    fig = plt.figure(figsize=(mm(FW), mm(FH)))
    ax = fig.add_axes(_rect(FW, FH, MX, MY, MW, MH))
    cmap = _floor_cmap(); cmap.set_bad("white")
    im = ax.imshow(Mg, cmap=cmap, vmin=0, vmax=20, aspect="auto")
    for x in (-0.5, 0.5, 1.5): ax.axvline(x, color="white", lw=0.8)
    for y in np.arange(-0.5, nG, 1): ax.axhline(y, color="white", lw=0.8)
    ax.add_patch(Rectangle((-0.5, -0.5), 2, nG, fill=False, ec=G300, lw=0.6, zorder=5))
    # a gene absent from that reference's top-20 is marked, so it cannot be read as "weak rank"
    for i in range(nG):
        for j in range(2):
            if np.isnan(Mg[i, j]):
                ax.plot([j - 0.13, j + 0.13], [i, i], color=G400, lw=0.7, zorder=6, clip_on=False)
    ax.set_xticks([]); ax.set_yticks(range(nG))
    ax.set_yticklabels(genes, fontsize=T_TICK, fontstyle="italic", color=INK)
    ax.tick_params(axis="y", length=0, pad=2.2)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(nG - 0.5, -0.5)

    # group brackets, in axes-fraction x as in e: ~4.6 mm and ~2.4 mm from the panel's left edge
    BR_X, LB_X = -(MX - GR.BRACKET) / MW, -(MX - GR.BRACKET_TEXT) / MW     # as e's brackets
    name = {"state": "sibling only", "shared": "both", "identity": "all cells only"}
    for cat in ("state", "shared", "identity"):
        idx = [i for i, c in enumerate(catc) if c == cat]
        if not idx:
            continue
        y0, y1 = min(idx) - 0.4, max(idx) + 0.4
        ax.plot([BR_X, BR_X], [y0, y1], transform=ax.get_yaxis_transform(), color=SUB, lw=0.8,
                clip_on=False, zorder=6)
        ax.text(LB_X, (y0 + y1) / 2, name[cat], transform=ax.get_yaxis_transform(), rotation=90,
                ha="center", va="center", fontsize=T_TICK, color=SUB, clip_on=False)

    heads = [("sibling", "subtypes", WARN, "bold"), ("all other", "cells", INK, "normal")]
    for j, (l1, l2, c, w) in enumerate(heads):
        xc = (MX + MW * (j + 0.5) / 2) / FW
        fig.text(xc, GR.HEAD_UP / FH, l1, ha="center", va="baseline", fontsize=T_TICK, color=c, fontweight=w)
        fig.text(xc, GR.HEAD / FH, l2, ha="center", va="baseline", fontsize=T_TICK, color=c, fontweight=w)

    # colour key under the matrix, drawn as e's (a dash in a cell: not in that list's top 20, said in the legend)
    cax = fig.add_axes(_rect(FW, FH, MX, GR.CBAR[0], 22.0, GR.CBAR[1]))
    # strength = 21 - (rank in that reference's top-20): strength 20 is rank 1 and 1 is rank 20
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[1, 11, 20])
    cb.ax.set_xticklabels(["20", "10", "1"])
    cb.ax.tick_params(labelsize=T_TICK, length=2, pad=1.2)
    cb.outline.set_edgecolor(G400); cb.outline.set_linewidth(0.5)   # the ramp's floor is light: box it
    fig.text((MX - 0.8) / FW, (GR.CBAR[0] + GR.CBAR[1] / 2) / FH, "rank in top 20", ha="right", va="center",
             fontsize=T_TICK, color=INK)
    return save_fig(fig, "panel_b", OUT)


# ================================================================= c — curated subtype panel vs broad-lineage panel
def panel_c():
    """Recall@20 of two programs defined without any RECAST ranking:
      left  = the curated subtype panel of panel b (5-10 genes per subtype);
      right = a CellMarker broad-identity program for the lineage (20 genes, disjoint from the
              lineage's subtype panels).
    Bars are means over the subtypes with s.e.m. whiskers. Solid = subtype panel, hollow = identity program;
    one REF_COL per reference."""
    s = pd.read_csv(f"{HERE}/data/reference_independent_panels.csv").set_index("reference")
    refs = REF_ORDER
    yy = {r: len(refs) - 1 - i for i, r in enumerate(refs)}

    FW, FH = 58.5, 62.0
    AX_X, AX_W = GR.COL3[0], GR.COL3[1] - GR.COL3[0]          # the grid: c above f
    AX_Y, AX_H = GR.ROW1[0], GR.ROW1[1] - GR.ROW1[0]
    XLIM = 1.0
    fig = plt.figure(figsize=(mm(FW), mm(FH)))
    ax = fig.add_axes(_rect(FW, FH, AX_X, AX_Y, AX_W, AX_H))
    for r in refs:
        st, idn = float(s.loc[r, "recall_subtype"]), float(s.loc[r, "recall_identity"])
        se_s, se_i = float(s.loc[r, "sem_subtype"]), float(s.loc[r, "sem_identity"])
        ax.barh(yy[r], -st, height=0.62, color=REF_COL[r], edgecolor="white", lw=0.5, zorder=2)
        ax.barh(yy[r], idn, height=0.62, facecolor="white", edgecolor=REF_TXT[r], lw=0.8, zorder=2)
        ax.plot([-st - se_s, -st + se_s], [yy[r]] * 2, color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
        ax.plot([idn - se_i, idn + se_i], [yy[r]] * 2, color=INK, lw=0.6, solid_capstyle="butt", zorder=3)
        ax.text(-st - se_s - 0.03, yy[r], f"{st:.2f}", ha="right", va="center", fontsize=T_TICK, color=INK)
        ax.text(idn + se_i + 0.03, yy[r], f"{idn:.2f}", ha="left", va="center", fontsize=T_TICK, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-XLIM, XLIM); ax.set_ylim(-0.6, len(refs) - 0.4)
    ax.set_yticks([yy[r] for r in refs])
    ax.set_yticklabels([REF_SHORT[r] for r in refs], fontsize=T_ROW)
    for t, r in zip(ax.get_yticklabels(), refs):
        t.set_color(REF_TXT[r])
        if r in HERO: t.set_fontweight("bold")
    ax.set_xticks([-1, -0.5, 0, 0.5, 1]); ax.set_xticklabels(["1.0", "0.5", "0", "0.5", "1.0"], fontsize=T_TICK)
    _bare(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0, pad=2.4)
    # two-line half headers on the baselines of b's column headers
    for xc_ax, l1, l2 in [(0.25, "subtype", "panel"), (0.75, "broad-lineage", "panel")]:
        xc = (AX_X + AX_W * xc_ax) / FW
        fig.text(xc, GR.HEAD_UP / FH, l1, ha="center", va="baseline", fontsize=T_TICK, color=INK, fontweight="bold")
        fig.text(xc, GR.HEAD / FH, l2, ha="center", va="baseline", fontsize=T_TICK, color=INK, fontweight="bold")
    fig.text((AX_X + AX_W / 2) / FW, GR.FOOT / FH, "Marker recovery",
             ha="center", va="baseline", fontsize=T_AXIS, color=INK)
    return save_fig(fig, "panel_c", OUT)


# ================================================================= f — embedding reference vs annotated reference
def panel_f():
    # recovery with each reference made without labels (y) against the sibling subtypes (x), on the same subtypes:
    # filled = embedding neighbours (the n cells nearest the target's mean embedding), open = clusters made without
    # labels (Leiden clusters of the embedding, chosen by their similarity to the target)
    m = pd.read_csv(f"{HERE}/data/reference_metrics.csv")
    pm = m.pivot_table(index=["lineage", "target"], columns="reference", values="recall20")
    x, yg, yc = pm["sibling"].values, pm["geometry"].values, pm["clusters"].values
    n = len(pm)

    FW, FH = 58.5, 62.0
    AX_X, AX_Y = GR.COL3[0], GR.ROW2[0]      # the grid: f below c, square
    AX_S = GR.ROW2[1] - GR.ROW2[0]
    assert abs(GR.COL3[1] - GR.COL3[0] - AX_S) < 1e-9
    fig = plt.figure(figsize=(mm(FW), mm(FH)))
    ax = fig.add_axes(_rect(FW, FH, AX_X, AX_Y, AX_S, AX_S))
    ax.plot([0, 1], [0, 1], color=G400, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.scatter(x, yg, s=24, facecolor=RECAST, edgecolor="white", linewidths=0.4, alpha=0.9, zorder=3)
    ax.scatter(x, yc, s=28, facecolor="none", edgecolor=RECAST_D, linewidths=1.0, zorder=4)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=T_TICK)
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1.0"], fontsize=T_TICK)
    _bare(ax)
    # the key stands above the box, in the header band of the row (two lines, left-aligned with the box)
    KH = 62.0 - 0.3 - AX_Y - AX_S
    kax = fig.add_axes(_rect(FW, FH, AX_X, AX_Y + AX_S, AX_S, KH))
    kax.set_xlim(0, AX_S); kax.set_ylim(0, KH); kax.axis("off")
    for yk, filled, txt in [(4.4, True, f"embedding neighbours ({n})"), (1.6, False, f"clusters without labels ({n})")]:
        if filled:
            kax.scatter([1.0], [yk], s=24, facecolor=RECAST, edgecolor="white", linewidths=0.4, clip_on=False)
        else:
            kax.scatter([1.0], [yk], s=28, facecolor="none", edgecolor=RECAST_D, linewidths=1.0, clip_on=False)
        kax.text(2.6, yk, txt, ha="left", va="center", fontsize=T_TICK, color=INK)
    fig.text((AX_X + AX_S / 2) / FW, GR.FOOT / FH, "Sibling subtypes — marker recovery",
             ha="center", va="baseline", fontsize=T_AXIS, color=INK)
    fig.text((AX_X - 8.6) / FW, (AX_Y + AX_S / 2) / FH, "Reference without labels — marker recovery",
             ha="center", va="center", rotation=90, fontsize=T_AXIS, color=INK)
    return save_fig(fig, "panel_f", OUT)
