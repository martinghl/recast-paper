"""The 81 populations of Fig. 5 (28 subtypes) as columns of panel a, in reading order inside each compartment.

COLS lists (compartment, subtype as named in data/populations.csv, printed label); the printed label drops what the
compartment header already says ('Tem/Temra cytotoxic T cells' prints as 'Tem/Temra' under 'CD8 T').
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
POPULATIONS = pd.read_csv(f"{HERE}/data/populations.csv")          # lineage (one dataset and lineage), state, comp
COMPARTMENTS = ["CD4 T", "CD8 T", "NK", "B / ASC", "Mono", "Lung", "Intestine"]
HEADERS = {"Lung": "Lung epithelium", "Intestine": "Intestinal epithelium"}   # full names over panel a
COLS = [
    ("CD4 T", "Tcm/Naive helper T cells", "Tcm/naive"), ("CD4 T", "Tem/Effector helper T cells", "Tem/effector"),
    ("CD4 T", "Tem/Temra helper T cells", "Tem/Temra"), ("CD4 T", "Regulatory T cells", "Treg"),
    ("CD8 T", "Tcm/Naive cytotoxic T cells", "Tcm/naive"), ("CD8 T", "Tem/Temra cytotoxic T cells", "Tem/Temra"),
    ("CD8 T", "Tem/Trm cytotoxic T cells", "Tem/Trm"), ("CD8 T", "MAIT cells", "MAIT"), ("CD8 T", "gdT", "γδ T"),
    ("NK", "NK_CD56bright", "CD56bright"), ("NK", "CX3CR1+ NK", "CX3CR1+"), ("NK", "NK", "NK"),
    ("B / ASC", "Naive B cells", "Naive"), ("B / ASC", "Memory B cells", "Memory"),
    ("B / ASC", "cycling ASC", "ASC cycling"), ("B / ASC", "noncycling ASC", "ASC non-cycling"),
    ("Mono", "Classical monocytes", "Classical"), ("Mono", "Non-classical monocytes", "Non-classical"),
    ("Lung", "AT1", "AT1"), ("Lung", "AT2", "AT2"), ("Lung", "basal", "Basal"), ("Lung", "club", "Club"),
    ("Lung", "ciliated", "Ciliated"), ("Lung", "ionocyte", "Ionocyte"),
    ("Intestine", "enterocyte", "Enterocyte"), ("Intestine", "goblet", "Goblet"), ("Intestine", "tuft", "Tuft"),
    ("Intestine", "enteroendocrine", "Enteroendocrine"),
]
assert {c[:2] for c in COLS} == set(zip(POPULATIONS.comp, POPULATIONS.state)) and len(COLS) == 28
assert [c for c, _, _ in COLS] == sorted([c for c, _, _ in COLS], key=COMPARTMENTS.index)
