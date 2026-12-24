"""Supplementary Fig. 7: programs in the genes that only one of the two signatures of Fig. 5 holds.

  a  characteristic programs enriched in the genes that only RECAST's or only limma-trend's top 10 holds
     (equally sized sets; BH FDR < 0.05): all pairs with 95% intervals, then by compartment
  b  the same for the other programs
  c  mean expression, log(1 + CP10K), of four program genes that only RECAST's top 10 holds, in the subtype they are
     ranked for and in its sibling subtypes; several bars of a subtype are several datasets

Run     python 01_draw.py
Output  out/S7_method_specific_genes.{pdf,svg,png}
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "common"))
import supplementary_style as S                    # noqa: E402
import supplementary_common as K                   # noqa: E402

import matplotlib.pyplot as plt                    # noqa: E402
import pandas as pd                                # noqa: E402
from matplotlib.patches import Patch               # noqa: E402

S.setup()
STEM, W = "S7_method_specific_genes", 180.0
BLUE, ORANGE, SIBLING, GREY_TEXT = "#4E86B0", "#D94801", "#A0A0A0", "#6E6E6E"
BARS = pd.read_csv(f"{HERE}/data/method_specific_programs.csv")
TESTS = pd.read_csv(f"{HERE}/data/method_specific_tests.csv").set_index("pairs")
GENES = pd.read_csv(f"{HERE}/data/example_genes.csv")

minus = lambda s: s.replace("-", "−")
signed = lambda d: f"{d:+.1f}" if abs(d) >= 0.05 else "0.0"
p_text = lambda p: f"P = {p:.3f}" if p < 0.1 else f"P = {p:.2f}"


def bars(ax, table, top, step):
    """two bars per group with their counts; intervals where the table has them"""
    unit = top / 30.0                                                     # axis units per mm
    for side, name, colour in ((-0.18, "recast", BLUE), (0.18, "limma", ORANGE)):
        x = [i + side for i in range(1, len(table) + 1)]
        ax.bar(x, table[name], width=0.36, color=colour, edgecolor="none", zorder=2)
        for xi, n, low, high in zip(x, table[name], table[f"{name}_low"], table[f"{name}_high"]):
            if pd.notna(low):
                ax.plot([xi, xi], [low, high], color=S.BLACK, lw=0.4, zorder=3)
                for y in (low, high):
                    ax.plot([xi - 0.05, xi + 0.05], [y, y], color=S.BLACK, lw=0.4, zorder=3)
            ax.text(xi, (high if pd.notna(high) else n) + 0.8 * unit, f"{n:.0f}", ha="center", va="bottom")
            assert max(n, high if pd.notna(high) else 0) < top - 3 * unit
    ax.set_xlim(0.4, len(table) + 0.6)
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, int(top) + 1, step))
    S.frame(ax)
    ax.set_xticks(range(1, len(table) + 1))
    ax.set_xticklabels([f"{g} ({n:,})" for g, n in zip(table.group, table.n)], rotation=45, ha="right", va="top",
                       rotation_mode="anchor")
    ax.set_ylabel("Programs enriched")


def page(height):
    P = S.Page(W, height)
    fig = P.fig
    k = K.px_per_mm(fig)
    box = lambda artist: artist.get_window_extent(fig.canvas.get_renderer())

    # a, b
    axes = []
    for letter, x_letter, x_axis, pairs, title, top, step in (
            ("a", 0.0, 13.0, "characteristic", "Characteristic programs", 20.0, 5),
            ("b", 92.0, 105.0, "other", "Other programs", 20.0, 5)):
        ax = P.ax(x_axis, 10.6, 73.0, 30.0)
        bars(ax, BARS[BARS.pairs == pairs], top, step)
        t = TESTS.loc[pairs]
        P.letter(x_letter, 0.6, letter)
        P.text(x_letter + 4.2, 0.6, title, fontweight="bold", ha="left", va="top")
        P.text(x_letter + 4.2, 4.6, minus(f"Difference {signed(t['diff'])} points (95% CI {t.low:.1f} to {t.high:.1f}); "
                                          f"{p_text(t.p)}"), ha="left", va="top")
        axes.append(ax)
    key = axes[1].legend(handles=[Patch(facecolor=BLUE, label="genes only in RECAST"),
                                  Patch(facecolor=ORANGE, label="genes only in limma-trend")],
                         loc="upper right", frameon=False, handlelength=1.0, handleheight=1.0, borderaxespad=0.1,
                         labelspacing=0.3, handletextpad=0.5)
    fig.canvas.draw()
    for ax in axes:
        numbers = [box(v) for v in ax.texts]
        assert not any(p.overlaps(q) for i, p in enumerate(numbers) for q in numbers[:i]), "two numbers touch"
    for thing in list(axes[1].patches) + list(axes[1].texts):
        assert not box(thing).overlaps(box(key)), "the key covers a bar or a number"
    c_top = max((fig.bbox.y1 - box(t).y0) / k for ax in axes for t in ax.get_xticklabels()) + 4.0

    # c
    pitch, label_w, gap, axis_w, first = 3.5, 21.0, 1.5, 18.5, c_top + 9.4
    order = list(dict.fromkeys(GENES.gene))
    rows = max(GENES[GENES.gene == g].label.nunique() for g in order)
    texts = []
    for j, gene in enumerate(order):
        g, x0 = GENES[GENES.gene == gene], 45.3 * j
        ax = P.ax(x0 + label_w + gap, first, axis_w, rows * pitch)
        ax.set_xlim(0, 4)
        ax.set_ylim(rows * pitch, 0)
        ax.set_yticks([])
        S.frame(ax, spines=("bottom",))
        ax.set_xticks([0, 1, 2, 3, 4])
        name = P.text(x0, first - 2.4, gene, ha="left", va="center", fontstyle="italic")
        fig.canvas.draw()
        program = g.program.iloc[0]
        texts += [(j, name), (j, P.text(x0 + box(name).width / k + 1.8, first - 2.4, program, ha="left", va="center",
                                        fontstyle="normal"))]
        datasets = list(dict.fromkeys(g.lineage))
        h = 0.78 * pitch / len(datasets)
        for i, label in enumerate(dict.fromkeys(g.label)):
            target, y = bool(g[g.label == label].target.iloc[0]), (i + 0.5) * pitch
            for d, lineage in enumerate(datasets):
                value = g[(g.label == label) & (g.lineage == lineage)].mean_lognorm
                if len(value):
                    assert value.iloc[0] < 4
                    ax.barh(y + (d - (len(datasets) - 1) / 2) * h * 1.1, value.iloc[0], height=h,
                            color=BLUE if target else SIBLING, edgecolor="none", zorder=3)
            texts.append((j, P.text(x0 + label_w, first + y, label, ha="right", va="center",
                                    color=S.BLACK if target else GREY_TEXT)))
    P.letter(0.0, c_top - 0.4, "c")
    x = 5.0
    for colour, label in ((BLUE, "the subtype ranked for"), (SIBLING, "its sibling subtypes")):
        fig.patches.append(plt.Rectangle((x / W, 1 - (c_top + 2.95) / P.H), 2.4 / W, 1.5 / P.H,
                                         transform=fig.transFigure, facecolor=colour, edgecolor="none"))
        t = P.text(x + 3.2, c_top + 2.2, label, ha="left", va="center")
        fig.canvas.draw()
        x += 7.2 + box(t).width / k
    P.text(W / 2, first + rows * pitch + 6.6, "mean expression, log(1 + CP10K)", ha="center", va="top")
    fig.canvas.draw()
    for j, t in texts:
        assert box(t).x0 / k >= 45.3 * j - 0.2 and box(t).x1 / k < min(45.3 * (j + 1) - 0.8, W), (t.get_text(), box(t).x1 / k)
    return P, max((fig.bbox.y1 - box(t).y0) / k for t in fig.texts) + 1.5


if __name__ == "__main__":
    P, needed = page(120.0)                                                # the first pass measures the height
    plt.close(P.fig)
    P, _ = page(round(needed, 1))
    os.makedirs(f"{HERE}/out", exist_ok=True)
    P.save(f"{HERE}/out", STEM)
    print(STEM, (W, round(needed, 1)), "mm")
