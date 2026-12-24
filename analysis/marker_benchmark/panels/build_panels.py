"""Build the subtype marker panels of the 97 subtypes of the second set (rules: panel_rules.py; inputs:
candidate_markers.py).  The only hand-made input is the subtype -> CellMarker cell-name table (candidate_markers.XW);
every gene decision follows from CellMarker by the rules.

Reads contrasts.csv (the subtypes of each lineage).  Writes marker_panels.csv: every candidate scanned until the 20th
kept gene, with its status.
Environment: marker_methods.yml.  Usage: python build_panels.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import candidate_markers as B  # noqa: E402
import panel_rules as V  # noqa: E402

if __name__ == "__main__":
    contrasts = pd.read_csv(f"{HERE}/contrasts.csv", encoding="utf-8-sig")
    lineages = {r.lineage: r.siblings.split(", ") for r in contrasts.itertuples()}
    V.EV = V.read_evidence()                     # build() reads EV / SPELL / GO from panel_rules
    V.SPELL = B.encoder_spelling()
    V.GO = set(l.strip() for l in open(B.GO) if l.strip())
    units, t = V.build(lineages)
    t.to_csv(f"{HERE}/marker_panels.csv", index=False, encoding="utf-8-sig")
    n = pd.Series({u: len(g) for u, g in units.items()})
    print(f"units {len(units)} | subtypes {len({u.split('|')[1] for u in units})} | genes per unit "
          f"median {n.median():g} min {n.min()} | unit x gene {n.sum()}")
    print(t.status.str.replace(r"shared with .*", "shared with a sibling", regex=True).value_counts().to_string())
