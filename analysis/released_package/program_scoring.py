"""Fig. 6 and Supplementary Fig. 8: RECAST's cell scores from the released package alone (recast.CellScorer).

For every task and every donor-grouped fold, CellScorer is fitted on the training cells and scores the held-out cells
with the marker panels, without and with added genes. Balanced accuracy, macro-F1 and AUROC of the pooled held-out
cells are then compared with the stored evaluation from which the figures are drawn.

    python program_scoring.py --work FOLDER --model FOLDER --out FILE.csv [TASK ...]

FOLDER of --work holds, as written by ../program_scoring/scoring_benchmark.ipynb: inputs/<task>.h5ad (cells, labels,
folds, counts), variants_g/<task>.json (panels) and recommended/eval_g/<task>.csv (stored evaluation).
"""
import argparse
import json
import pathlib
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

import recast

NOT_IN_THE_STUDY = {"e_gut_tabula", "fs37_gut_burclaff", "fs_asc_zhao"}      # fewer than five recorded donors


def evaluate(scores, labels, populations):
    predicted = np.asarray(populations)[scores.argmax(1)]
    return dict(balanced_acc=balanced_accuracy_score(labels, predicted),
                macro_f1=f1_score(labels, predicted, average="macro", labels=populations, zero_division=0),
                mean_auroc=np.mean([roc_auc_score(labels == c, scores[:, k]) for k, c in enumerate(populations)]))


def score_task(task, work, encoder):
    stored_input = ad.read_h5ad(work / "inputs" / f"{task}.h5ad")
    cells = ad.AnnData(sp.csr_matrix(stored_input.layers["harmonize_counts"]), obs=stored_input.obs[["label"]].astype(str),
                       var=pd.DataFrame(index=stored_input.var_names))
    populations = list(stored_input.uns["cand"])
    fold = stored_input.obs["fold__donor"].to_numpy(int)
    panels = json.load(open(work / "variants_g" / f"{task}.json"))
    panels = {name: {c: p[c] for c in populations} for name, p in panels.items() if name != "listed"}

    embeddings = np.asarray(encoder.embed(cells.X))
    scores = {name: np.zeros((cells.n_obs, len(populations)), "float32") for name in panels}
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        scorer = recast.CellScorer(encoder).fit(cells[train].copy(), "label", states=populations, embeddings=embeddings[train])
        held_out = cells[test].copy()
        for name, panel in panels.items():
            scores[name][test] = scorer.score(held_out, panel, calibrate="zscore")[populations].to_numpy()

    stored = pd.read_csv(work / "recommended" / "eval_g" / f"{task}.csv")
    stored = stored[(stored.method == "RECAST") & (stored.scheme == "donor") & (stored.calibration == "matched")]
    stored = stored.set_index("variant")
    labels = cells.obs["label"].to_numpy()
    rows = []
    for name in panels:
        now = evaluate(scores[name], labels, populations)
        rows.append(dict(task=task, panels=name, cells=cells.n_obs, **now,
                         **{f"{m}_stored": stored.loc[name, m] for m in now}))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--model", required=True, help="SCimilarity v1.1 model folder")
    parser.add_argument("--out", required=True)
    parser.add_argument("tasks", nargs="*")
    a = parser.parse_args()
    tasks = a.tasks or sorted(p.stem for p in (a.work / "variants_g").glob("*.json") if p.stem not in NOT_IN_THE_STUDY)
    encoder = recast.SCimilarityEncoder(a.model, device="cuda")
    rows = []
    for task in tasks:
        start = time.time()
        rows += score_task(task, a.work, encoder)
        table = pd.DataFrame(rows)
        table.to_csv(a.out, index=False)
        gap = {m: (table[m] - table[f"{m}_stored"]).abs().max() for m in ("balanced_acc", "macro_f1", "mean_auroc")}
        print(f"{task}: {time.time() - start:.0f} s | largest difference so far:",
              ", ".join(f"{m} {v:.1e}" for m, v in gap.items()), flush=True)
