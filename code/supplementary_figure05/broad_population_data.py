"""Data of Supplementary Fig. 5a,b: marker recovery and within-atlas AUROC of broad populations.

  recall, npop, pooled  expert-panel marker recovery per atlas (the expert populations scored in 7 atlases; CITE-seq
                        has no expert panel), and pooled over all of them with equal weights
  auc                   within-atlas AUROC of the 20 selected genes scored as one signature, 8 atlases x the 49 methods
                        drawn (RECAST, Scanpy Wilcoxon and 47 others)
Tables: data/broad_marker_recall.csv and data/broad_auroc_two_definitions.csv (AUROC of each population's signature, its
20 genes scored together, which is drawn, and the mean AUROC of the single genes).
"""
import os

import pandas as pd

from method_colours import INK, RECAST, DE, DE_L, DE_XL

HERE = os.path.dirname(os.path.abspath(__file__))

REC = pd.read_csv(f"{HERE}/data/broad_marker_recall.csv")
AUROC = pd.read_csv(f"{HERE}/data/broad_auroc_two_definitions.csv")
METH = ["RECAST", "COSG", "limma", "Wilcoxon"]                   # ids in the recovery table
DISP = {"RECAST": "RECAST", "COSG": "COSG", "limma": "limma-trend", "Wilcoxon": "Scanpy Wilcoxon"}
CMAP = {"RECAST": RECAST, "COSG": DE, "limma": DE_L, "Wilcoxon": DE_XL}
EDGE = {"RECAST": RECAST, "COSG": DE, "limma": DE_L, "Wilcoxon": INK}
WIL = "scanpy_wilcoxon_rankby_raw"                              # Scanpy Wilcoxon in the AUROC table
# rows top to bottom: (AUROC-table id, recovery-table id or None, label)
ROWS = [("pbmc3k", "pbmc3k", "pbmc3k"), ("ss3_pbmc", "ss3_pbmc", "Smart-seq3 PBMC"), ("lawlor", "lawlor", "Lawlor"),
        ("dominguez_conde", "dominguez_conde", "Domínguez Conde"), ("ren", "ren", "Ren"),
        ("stephenson", "stephenson", "Stephenson"), ("yoshida", "yoshida", "Yoshida"), ("citeseq", None, "CITE-seq CBMC")]

assert set(REC.method) == set(METH) and REC.atlas.nunique() == 7
assert AUROC.groupby(["atlas", "method"]).size().max() == 1 and AUROC.atlas.nunique() == 8 and AUROC.method.nunique() == 49
assert AUROC.groupby("atlas").size().eq(49).all()                 # every atlas has all 49 methods
recall = REC.pivot(index="atlas", columns="method", values="mean_recall")
npop = REC.groupby("atlas").n_clusters.first()
assert npop.to_dict() == {"pbmc3k": 9, "ss3_pbmc": 8, "lawlor": 5, "dominguez_conde": 7, "ren": 9, "stephenson": 10,
                          "yoshida": 12} and int(npop.sum()) == 60      # populations of at least 10 cells
N_POP = int(npop.sum())
pooled = {m: float((REC[REC.method == m].mean_recall * REC[REC.method == m].n_clusters).sum() / N_POP) for m in METH}
assert tuple(round(pooled[m], 3) for m in METH) == (0.268, 0.325, 0.284, 0.169)
auc = AUROC.pivot(index="atlas", columns="method", values="auroc_signature")
OTHER = [m for m in auc.columns if m not in ("RECAST", WIL)]
assert len(OTHER) == 47
