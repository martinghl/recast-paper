"""Fig. 4 grid: one set of lines for all six panels (mm inside each 58.5 x 62 mm cell, 183-mm build width).

In each row the plotting boxes share their bottom and top; in each column (a/d, b/e, c/f) they share their left and
right edges.  Row 1: a's maps, b's matrix and c's bars.  Row 2: d's two box-plot facets, e's matrix with its mean
row, f's scatter (square).  Headers sit above the boxes, keys and axis titles below them on one baseline.
"""
ROW1 = (9.6, 56.4)                 # bottom, top of the plotting boxes of a, b, c
ROW2 = (12.9, 49.8)                # bottom, top of the plotting boxes of d, e, f
COL1 = (6.7, 57.9)                 # left, right of a and d
COL2 = (22.2, 57.7)                # left, right of b and e
COL3 = (56.4 - (ROW2[1] - ROW2[0]), 56.4)     # left, right of c and f: f is square
HEAD, HEAD_UP = 57.0, 59.5         # baselines of row 1's headers (one line; first of two lines)
FOOT = 2.8                         # baseline of the text under the boxes: axis titles, colour-bar ticks
BRACKET, BRACKET_TEXT = 4.0, 1.45  # x of the group brackets and of their labels in b and e
CBAR = (5.4, 2.3)                  # bottom and height of the horizontal colour bars of b and e
