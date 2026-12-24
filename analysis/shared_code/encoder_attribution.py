"""The encoder SCimilarity v1.1, and RECAST's attribution written out step by step.

For a target population T and its reference R the analyses that change one step of RECAST need the steps one by one:

    u     unit vector from the mean embedding of R to that of T
    f(x)  = <enc(x), u>
    phi   integrated gradients of f on the straight path from the profile C_R to the profile C_T (`attr_dir`)

For the deletion and insertion curves (Fig. 2e, Supplementary Fig. 1a), genes are exchanged between the two profiles in
the order of a ranking (`curves`), and f is rescaled to 0 at C_R and 1 at C_T (`auc_norm`).

Importing the module loads the encoder on the GPU. The folder of the model is read from the environment variable
SCIMILARITY_MODEL."""
import os
import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from SIGnature.models.scimilarity import SCimilarityWrapper
from mean_profiles import centroid

MODEL = os.environ["SCIMILARITY_MODEL"]
_wrapper = SCimilarityWrapper(model_path=MODEL, use_gpu=True)
dev = "cuda"
enc = _wrapper.model.to(dev).eval()
go = list(_wrapper.gene_order)                               # the 28,231 genes of the encoder, in its order
gi = {g: i for i, g in enumerate(go)}
NSTEPS = 50


def embed(X, bs=512):
    """Embeddings (unit length) of the rows of X: dense, log-normalized, genes in the order of the encoder."""
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            out.append(enc(torch.tensor(X[i:i + bs], dtype=torch.float32, device=dev)).cpu().numpy())
    return np.vstack(out)


class CentroidTarget(nn.Module):
    """f(x) = <enc(x), u>"""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x, u):
        s = (self.encoder(x) * u).sum(1)
        return torch.stack([s, s], dim=1)                    # captum selects a column with target=0


def attr_dir(C_t, C_r, u, n_steps=NSTEPS):
    """Integrated gradients of f from the profile C_r to the profile C_t, one signed value per gene."""
    ig = IntegratedGradients(CentroidTarget(enc).to(dev).eval(), multiply_by_inputs=True)
    x, base, direction = (torch.tensor(v[None], dtype=torch.float32, device=dev) for v in (C_t, C_r, u))
    a = ig.attribute(x.requires_grad_(True), baselines=base, target=0, additional_forward_args=(direction,),
                     n_steps=n_steps)
    return a.detach().cpu().numpy().ravel()


def profiles(counts, labels, groups):
    """Mean log-normalized profile of each group, one row per group. `counts`: raw, genes in the order of the encoder."""
    return np.vstack([centroid(counts, labels == g) for g in groups]).astype("float32")


def f_of(C, u):
    """f for the rows of C."""
    return embed(np.ascontiguousarray(C, dtype="float32")) @ u.astype("float32")


def curves(C_t, C_r, u, order, ks):
    """f after the first k genes of `order` are set to C_r in the profile C_t (deletion) and to C_t in C_r (insertion)."""
    deletion, insertion = np.tile(C_t, (len(ks), 1)), np.tile(C_r, (len(ks), 1))
    for i, k in enumerate(ks):
        genes = order[:k]
        deletion[i, genes] = C_r[genes]
        insertion[i, genes] = C_t[genes]
    return f_of(deletion, u), f_of(insertion, u)


def auc_norm(f, f_r, f_t, x):
    """f rescaled to 0 at the reference and 1 at the target, and the area under it over x (trapezoids)."""
    n = (f - f_r) / (f_t - f_r + 1e-12)
    return float(np.sum((n[1:] + n[:-1]) / 2.0 * np.diff(x))), n
