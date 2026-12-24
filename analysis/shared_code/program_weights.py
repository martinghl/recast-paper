"""Gene weights of the program scoring (Fig. 6, Supplementary Fig. 8), from the training cells of one fold.

The profiles are means of log-normalized cells; the reference of a population is all other populations of the task. A
cell is scored with sum or mean over the panel genes of weight x max(0, expression - reference profile). The released
package computes the same weights (`recast.CellScorer`; see `released_package/`)."""
import numpy as np
from encoder_attribution import attr_dir, embed


def recast_weights(X, y, candidates):
    """RECAST: positive part of the integrated gradients along the direction from the reference to the target."""
    Z, out = embed(X), {}
    for c in candidates:
        m = y == c
        u = Z[m].mean(0) - Z[~m].mean(0)
        u /= np.linalg.norm(u) + 1e-12
        C_ref, C_target = X[~m].mean(0).astype("float32"), X[m].mean(0).astype("float32")
        out[c] = dict(C_ref=C_ref, phi=np.clip(attr_dir(C_target, C_ref, u), 0, None).astype("float32"))
    return out


def reference_free_weights(A, y, candidates):
    """Reference-free attribution (A: cells x genes), averaged over the training cells of the population."""
    return {c: dict(psi=np.clip(A[y == c].mean(0), 0.0, None).astype("float32")) for c in candidates}
