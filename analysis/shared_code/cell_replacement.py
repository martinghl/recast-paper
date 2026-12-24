"""Replacement of selected genes in single cells (Supplementary Fig. 1b, c).

If the first K genes of a method (RECAST, COSG or Wilcoxon) take the values of a sibling cell (`replace`) or zero
(`zero`), does the encoder still place the cell in its subtype? The subtype of a cell is the majority label of its 15
nearest unchanged cells in the embedding, without the cell itself and its partner.

  * up to 2,000 target cells per subtype; each has one sibling partner, from the same donor when possible, which is the
    same for all methods and all K
  * the share of cells that lose their subtype, the shift along the axis from the target to the siblings, and the shift
    across it

The folder of the model is read from the environment variable SCIMILARITY_MODEL."""
import os, zlib
import numpy as np, pandas as pd, scipy.sparse as sp
import torch, torch.nn as nn, torch.nn.functional as F
import recast
from recast.centroid import lognorm_rows

METHODS = ["RECAST", "COSG", "Wilcoxon"]
MODES = ("replace", "zero")
KS = [5, 10, 20, 50]
K_MAIN = 20
N_NEIGHBOURS = 15
CAP = 2000                                          # target cells per subtype (a seeded draw)


class Cells:
    """The cells of one group: counts, labels, log-normalized counts and donors (None where not recorded)."""

    def __init__(self, name, counts, labels, cells, donors, genes):
        self.name, self.Craw = name, sp.csr_matrix(counts)
        self.labels, self.cells = np.asarray(labels).astype(str), np.asarray(cells).astype(str)
        self.donor = np.asarray(donors, dtype=object)
        self.states, self.go = sorted(set(self.labels)), list(genes)
        self.gi = {g: i for i, g in enumerate(self.go)}
        self.X = lognorm_rows(self.Craw).tocsr()
        self.n = len(self.labels)


def seed_of(*parts):
    """Stable 32-bit seed from strings (crc32), so every draw is reproducible and independent of run order."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def top_in_vocab(genes, gi, k):
    """First k genes of a ranked list that exist in the encoder vocabulary; (indices, n_skipped)."""
    idx, skipped = [], 0
    for g in genes:
        if g in gi:
            idx.append(gi[g])
            if len(idx) == k: break
        else:
            skipped += 1
    return np.asarray(idx, dtype=np.int64), skipped


class Enc:
    """SCimilarity network split at its first Linear, so a K-gene edit is a rank-K update of that layer's output."""

    def __init__(self, device="cuda"):
        self.enc = recast.SCimilarityEncoder(os.environ["SCIMILARITY_MODEL"], device=device, normalize=False)
        self.net = self.enc._net
        self.net.eval()
        assert not self.net.training
        self.dev = next(self.net.parameters()).device
        blk0 = list(self.net.network[0])
        lin_pos = [i for i, m in enumerate(blk0) if isinstance(m, nn.Linear)]
        assert len(lin_pos) == 1, blk0
        self.pre = blk0[:lin_pos[0]]                    # Dropout only: identity in eval mode
        assert all(isinstance(m, nn.Dropout) for m in self.pre), self.pre
        self.lin0 = blk0[lin_pos[0]]
        self.post = blk0[lin_pos[0] + 1:]
        self.rest = list(self.net.network[1:])
        self.W = self.lin0.weight.detach()              # [1024, G]

    @torch.inference_mode()
    def H0(self, X, bs=4096):
        """First-Linear output for every row of a (sparse) input matrix, on the GPU."""
        parts = []
        for i in range(0, X.shape[0], bs):
            B = X[i:i + bs]
            B = B.toarray() if sp.issparse(B) else np.asarray(B)
            parts.append(self.lin0(torch.as_tensor(B, dtype=torch.float32, device=self.dev)))
        return torch.cat(parts)

    @torch.inference_mode()
    def head(self, H):
        for m in self.post: H = m(H)
        for m in self.rest: H = m(H)
        return F.normalize(H, p=2, dim=1)

    @torch.inference_mode()
    def edited(self, H0, dX, cols):
        """Embeddings after adding dX [n, K] to input columns `cols` (rank-K update of the first Linear)."""
        if len(cols) == 0:
            return self.head(H0.clone())
        d = torch.as_tensor(dX, dtype=torch.float32, device=self.dev)
        return self.head(H0 + d @ self.W[:, torch.as_tensor(cols, device=self.dev)].T)


class Neighbours:
    """Majority label among the k nearest ORIGINAL embeddings (cosine; embeddings are unit-norm), self excluded.
    Ties are broken by the summed similarity of the tied classes."""

    def __init__(self, Zref, labels, states, k=N_NEIGHBOURS):
        self.R = Zref                                   # [n, d] torch, unit rows
        self.code = {s: i for i, s in enumerate(states)}
        lab = torch.as_tensor([self.code[s] for s in labels], device=Zref.device)
        self.onehot = F.one_hot(lab, len(states)).float()   # [n, S]
        self.k = k

    @torch.inference_mode()
    def predict(self, Q, excl, bs=2048):
        """Predicted state index for each query row.  excl = list of index arrays (same length as Q); for query i
        every excl[j][i] reference row is removed from its neighbour set (the cell itself, and for a replaced cell
        also the sibling partner whose values it received, so a vote cannot come from the copied cell)."""
        out = []
        ex = [torch.as_tensor(np.asarray(e), device=Q.device) for e in excl]
        for i in range(0, Q.shape[0], bs):
            S = Q[i:i + bs] @ self.R.T
            r = torch.arange(S.shape[0], device=Q.device)
            for e in ex:
                S[r, e[i:i + bs]] = -float("inf")
            v, j = S.topk(self.k, dim=1)
            oh = self.onehot[j].double()                 # [b, k, S]
            # exact rule: most votes first, then the larger summed similarity.
            # Summed similarity is bounded by k, so votes * (k + 1) keeps counts strictly dominant; float64 keeps
            # sub-1e-3 similarity differences that a float32 score would collapse (ties would then fall to the
            # alphabetically first state).
            score = oh.sum(1) * (self.k + 1) + (oh * v.double().unsqueeze(-1)).sum(1)
            out.append(score.argmax(1))
        return torch.cat(out).cpu().numpy()


def sibling_partners(L, tgt_idx, sib_idx, unit):
    """One sibling cell per target cell: same donor when the dataset has a donor map and that donor has sibling
    cells, otherwise any sibling.  Returns (partner indices, same-donor flags)."""
    rng = np.random.default_rng(seed_of("partner", unit))
    ok = lambda d: d is not None and d == d          # None / NaN = no donor information
    by_donor = {}
    for i in sib_idx:
        if ok(L.donor[i]):
            by_donor.setdefault(L.donor[i], []).append(i)
    part = np.empty(len(tgt_idx), dtype=np.int64); same = np.zeros(len(tgt_idx), dtype=bool)
    for n, t in enumerate(tgt_idx):
        pool = by_donor.get(L.donor[t]) if ok(L.donor[t]) else None
        if pool:
            part[n] = pool[rng.integers(len(pool))]; same[n] = True
        else:
            part[n] = sib_idx[rng.integers(len(sib_idx))]
    return part, same


def readouts(Zq0, Zq1, pred1, own_code, anchored, u, dist):
    """identity loss among anchored cells; signed shift toward the reference along u (1 = full centroid distance);
    orthogonal displacement relative to the same distance."""
    D = (Zq1 - Zq0)
    along = -(D @ u)                                     # u points reference -> target; positive = toward reference
    orth = torch.linalg.norm(D + along.unsqueeze(1) * u.unsqueeze(0), dim=1)
    a = anchored
    return dict(
        n_anchored=int(a.sum()),
        identity_loss=float((pred1[a] != own_code).mean()) if a.any() else np.nan,
        axis_shift=float(along.mean().item() / dist),
        orth_shift=float(orth.mean().item() / dist),
    )


def run_lineage(lin, gl, states, enc):
    """The whole test for one group. `lin`: its cells (class Cells); `gl`: {method: {subtype: ranked genes}}.
    Returns two tables: the results by method, mode and K, and the cells of each subtype."""
    lineage = lin.name
    labels = lin.labels; code = {s: i for i, s in enumerate(lin.states)}
    lab_code = np.array([code[s] for s in labels])
    H0 = enc.H0(lin.X)                                           # [n, 1024] first-Linear output, all lineage cells
    Z0 = enc.head(H0)                                            # original embeddings (unit norm)
    knn = Neighbours(Z0, labels, lin.states)
    Xc = lin.X.tocsc()

    main, units = [], []
    for T in states:
        unit = f"{lineage}|{T}"
        all_t = np.flatnonzero(labels == T); sib = np.flatnonzero(labels != T)
        assert len(all_t) >= 50 and len(sib) > 0, unit
        rng = np.random.default_rng(seed_of("targets", unit))
        tgt = np.sort(rng.choice(all_t, CAP, replace=False)) if len(all_t) > CAP else all_t
        part, same = sibling_partners(lin, tgt, sib, unit)
        excl = [tgt, part]
        Ht = H0[tgt]
        Zt = enc.head(Ht)                                        # same batch shape as every edited call: a zero edit is exactly zero
        pred0 = knn.predict(Zt, excl)
        anchored = pred0 == code[T]
        u = torch.nn.functional.normalize(Z0[labels == T].mean(0) - Z0[labels != T].mean(0), dim=0)
        dist = float(((Z0[labels == T].mean(0) - Z0[labels != T].mean(0)) @ u).item())
        Xt = Xc[tgt].tocsc(); Xp = Xc[part].tocsc()

        def evaluate(cols, mode):
            cols = np.asarray(cols, dtype=np.int64)
            xt = Xt[:, cols].toarray().astype(np.float32)
            dX = (Xp[:, cols].toarray().astype(np.float32) - xt) if mode == "replace" else -xt
            Z1 = enc.edited(Ht, dX, cols)
            pred1 = knn.predict(Z1, excl)
            r = readouts(Zt, Z1, pred1, code[T], anchored, u, dist)
            a = anchored
            r["to_partner_state"] = float((pred1[a] == lab_code[part][a]).mean()) if (mode == "replace" and a.any()) else np.nan
            r["mean_abs_dx"] = float(np.abs(dX).sum(1).mean())
            return r

        skipped, cols_of = {}, {}
        for m in METHODS:
            genes = gl[m].get(T, [])
            assert len(genes) > 0, (unit, m)
            for K in KS:
                cols, sk = top_in_vocab(genes, lin.gi, K)
                cols_of[(m, K)] = cols; skipped[(m, K)] = sk
                for mode in MODES:
                    r = evaluate(cols, mode)
                    main.append(dict(lineage=lineage, state=T, unit=unit, method=m, mode=mode, K=K, n_genes=len(cols),
                                     n_skipped_oov=sk, n_target=len(tgt), **r))
        top20 = {m: set(cols_of[(m, K_MAIN)].tolist()) for m in METHODS}
        jac = lambda a, b: len(top20[a] & top20[b]) / len(top20[a] | top20[b])
        units.append(dict(lineage=lineage, state=T, unit=unit, n_lineage=lin.n, n_state_cells=len(all_t),
                          n_target=len(tgt), n_sibling_cells=len(sib), n_anchored=int(anchored.sum()),
                          anchored_frac=float(anchored.mean()), same_donor_frac=float(same.mean()),
                          donor_map=lin.donor[0] is not None, centroid_dist=dist,
                          jaccard_recast_cosg=jac("RECAST", "COSG"), jaccard_recast_wilcoxon=jac("RECAST", "Wilcoxon"),
                          jaccard_cosg_wilcoxon=jac("COSG", "Wilcoxon"),
                          **{f"oov_skipped_{m}_K50": skipped[(m, 50)] for m in METHODS}))
    return pd.DataFrame(main), pd.DataFrame(units)
