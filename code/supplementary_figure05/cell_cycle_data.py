"""Data of Supplementary Fig. 5c,d: the cell-cycle fraction of the selected genes.

35 phase-defined comparisons (33 bone-marrow identity-phase comparisons, the Zhao antibody-secreting cells and a pooled
control) x 49 method configurations x 20, 50, 100 or 200 requested genes (data/cell_cycle_scores_all_methods.csv;
precision = hits / n_top, where n_top is the length of the list actually returned).
  f20, pe, rank_recast        per-comparison values at 20 genes, the mean per method, and RECAST's rank by that mean
  KS, recast_k, best_k, best_id, rand_k, rk
                              per number of requested genes: RECAST's mean, the highest mean of any configuration (an
                              envelope, not one method) and which configuration, the random control, RECAST's rank
The control "random" holds 200 genes drawn at random from the genes measured in each comparison.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# display names of the methods
_SPECIAL = {"recast_M0": "RECAST", "cosg": "COSG", "glmgampoi": "glmGamPoi",
            "cepo": "Cepo", "random": "Random", "limma_trend": "limma (trend)", "limma_voom": "limma (voom)",
            "edger_glm": "edgeR (GLM)", "edger_ql": "edgeR (QL)"}


def pretty(m):
    if m in _SPECIAL: return _SPECIAL[m]
    s = (m.replace("scran_scoreMarkers_", "scran scoreMarkers ").replace("scran_findMarkers_", "scran findMarkers ")
         .replace("seurat_", "Seurat ").replace("scanpy_", "scanpy "))
    s = s.replace("_rankby_raw", "").replace("_rankby_abs", " (abs)")
    s = (s.replace("wilcoxontiecorrect", "Wilcoxon (tie-corr.)").replace("wilcoxon", "Wilcoxon")
         .replace("tover", "t (overest. var.)").replace("_logFC_cohen", " logFC Cohen")
         .replace("_logFC_detected", " logFC det.").replace("_AUC", " AUC").replace("_", " "))
    return s

ALL = pd.read_csv(f"{HERE}/data/cell_cycle_scores_all_methods.csv")
assert len(ALL) == 20580
cc = ALL[ALL["gt"] == "primary"]
assert len(cc) == 35 * 49 * 4
assert (np.abs(cc.precision - cc.hits / cc.n_top) < 1e-12).all() and (cc.n_top <= cc.K).all()

f20 = cc[cc.K == 20]
assert f20.contrast.nunique() == 35 and f20.method.nunique() == 49
_c = set(f20.contrast)                      # 35 = 33 bone-marrow identity-phase + Zhao ASC (original clusters) + pooled
assert len([c for c in _c if c.startswith("bmf_") and c != "bmf_global"]) == 33 and {"bmf_global", "zhao_asc_exact"} <= _c
assert not {"scmarkergene", "nsforest", "rankcorr", "scmags", "scgenefit"} & set(f20.method)   # no dedicated selectors
assert "seurat_roc" in set(f20.method)       # Seurat roc is part of these 49 configurations, unlike the 53-method benchmark
pe = f20.groupby("method").precision.mean().sort_values(ascending=False)
rank_recast = int((pe > pe["RECAST_M0"]).sum()) + 1
assert pe.iloc[0] > pe.iloc[1]                         # one highest configuration (called out in c)
assert (round(pe["RECAST_M0"], 3), rank_recast, pe.index[0], round(pe.iloc[0], 3), round(pe["random"], 3)) == \
    (0.731, 24, "seurat_wilcox", 0.837, 0.126)
fair = f20[f20.method == "RECAST_M0"].set_index("contrast").precision
assert round(fair["bmf_global"], 2) == 0.0 and "bmf_global" in set(f20.contrast)    # pooled control is one of the 35

KS = [20, 50, 100, 200]
recast_k, best_k, best_id, rand_k, rk = [], [], [], [], []
for K in KS:
    pk = cc[cc.K == K].groupby("method").precision.mean()
    assert pk.idxmax() != "RECAST_M0"
    recast_k.append(pk["RECAST_M0"]); best_k.append(pk.max()); best_id.append(pk.idxmax()); rand_k.append(pk["random"])
    rk.append(int((pk > pk["RECAST_M0"]).sum()) + 1)
assert rk == [24, 15, 13, 14]


def name(m):
    return "RECAST" if m == "RECAST_M0" else ("Random genes" if m == "random" else pretty(m))
