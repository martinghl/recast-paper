"""Reference-free attribution of single cells, with the code of SIGnature: integrated gradients of SCimilarity from an
all-zero baseline, absolute values, every cell rescaled to a sum of 1,000.

SIGnature: github.com/Genentech/SIGnature, commit c1546cb. `model_dir`: the folder of SCimilarity v1.1."""
import os
import scipy.sparse as sp
from SIGnature.models.scimilarity import SCimilarityWrapper
from SIGnature.utils import align_dataset, lognorm_counts

_loaded = {}


def read_gene_order(model_dir):
    """The genes of the encoder, in its order."""
    with open(os.path.join(model_dir, "gene_order.tsv")) as handle:
        return [line.strip() for line in handle if line.strip()]


def harmonize(adata, gene_order):
    """Raw counts put on the genes of the encoder (a gene that the data lack is zero) and log-normalized over them."""
    a = adata.copy()
    a.var_names_make_unique()
    a = align_dataset(a, list(gene_order))
    if "counts" not in a.layers:
        a.layers["counts"] = a.X.copy()
    return lognorm_counts(a)


def compute_attributions(adata, model_dir, batch_size=500):
    """Cells x genes, for the result of `harmonize`."""
    if model_dir not in _loaded:
        _loaded[model_dir] = SCimilarityWrapper(model_dir, use_gpu=True)
    w = _loaded[model_dir]
    assert list(adata.var_names) == list(w.gene_order), "run harmonize() first"
    return w.calculate_attributions(sp.csr_matrix(adata.X), method="ig", batch_size=batch_size, multiply_by_inputs=True,
                                    target_sum=1e3, disable_tqdm=True).tocsr()
