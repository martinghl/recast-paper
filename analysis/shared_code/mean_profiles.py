"""The profile of a group of cells: the mean of the log-normalized profiles of its cells,

    C_g = mean_i log1p(1e4 * x_ig / sum_g x_ig),

or, for comparison, the counts of all cells pooled before the log,

    C_g = log1p(1e4 * sum_i x_ig / sum_ig x_ig).

`centroid` gives the profile that `recast.centroid` computes, and works on a sparse matrix."""
import numpy as np
import scipy.sparse as sp


def centroid(counts, idx=None, recipe="mean_lognorm"):
    """Profile of the cells `idx` (integers or booleans; None = all). `counts`: cells x genes, raw counts."""
    X = sp.csr_matrix(counts if idx is None else counts[idx]).astype("float64")
    if X.data.size and not np.allclose(X.data[:20000], np.round(X.data[:20000])):
        raise ValueError("centroid() needs raw counts; it normalizes them itself")
    if recipe == "pseudobulk":
        total = np.asarray(X.sum(axis=0)).ravel()
        return np.log1p(1e4 * total / max(total.sum(), 1.0)).astype("float32")
    if recipe != "mean_lognorm":
        raise ValueError(f"unknown recipe {recipe!r}")
    depth = np.asarray(X.sum(axis=1)).ravel()
    depth[depth == 0] = 1.0                                  # a cell without counts gives a row of zeros
    M = X.multiply((1e4 / depth)[:, None]).tocsr()
    M.data = np.log1p(M.data)                                # log1p(0) = 0: the zeros stay zeros
    return np.asarray(M.mean(axis=0)).ravel().astype("float32")
