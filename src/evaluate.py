"""
evaluate.py
───────────
Evaluate each method's selected gene set by re-clustering the data
using only those genes and measuring cluster quality.

Metrics
-------
ARI  — Adjusted Rand Index vs reference Leiden clusters (higher = better)
NMI  — Normalised Mutual Information (higher = better)
SI   — Silhouette Index in PCA space (higher = better, range −1..1)
"""

from __future__ import annotations

import warnings

import numpy as np
import scanpy as sc
from scipy.sparse import issparse
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

warnings.filterwarnings("ignore")


def _dense(X):
    return X.toarray() if issparse(X) else X


def evaluate_gene_set(
    adata:       sc.AnnData,
    genes:       list[str],
    reference:   np.ndarray,
    n_pcs:       int = 40,
    n_neighbors: int = 10,
    resolution:  float = 1.0,
) -> dict:
    """
    Re-cluster the dataset restricted to `genes` and compare against
    `reference` cluster labels.

    Args:
        adata:      Full AnnData (log_normalized layer used).
        genes:      Selected gene list from a feature selection method.
        reference:  1-D array of reference cluster labels (e.g. full-gene Leiden).
        n_pcs:      PCs for re-clustering.
        n_neighbors: Neighbors for re-clustering.
        resolution: Leiden resolution for re-clustering.

    Returns:
        dict with keys ari, nmi, silhouette, n_genes_found.
    """
    if not genes:
        return dict(ari=float("nan"), nmi=float("nan"),
                    silhouette=float("nan"), n_genes_found=0)

    # Subset to genes present in the dataset
    valid  = [g for g in genes if g in adata.var_names]
    if not valid:
        return dict(ari=float("nan"), nmi=float("nan"),
                    silhouette=float("nan"), n_genes_found=0)

    try:
        sub = adata[:, valid].copy()
        sub.X = sub.layers["log_normalized"][:, :]

        # Re-cluster on the subset
        n_comp = min(n_pcs, len(valid)-1, sub.n_obs-1)
        sc.tl.pca(sub, n_comps=max(n_comp, 2), svd_solver="arpack")
        sc.pp.neighbors(sub, n_pcs=max(n_comp, 2), n_neighbors=n_neighbors)
        sc.tl.leiden(sub, resolution=resolution)
        new_labels = sub.obs["leiden"].values

        ari = adjusted_rand_score(reference, new_labels)
        nmi = normalized_mutual_info_score(reference, new_labels)

        # Silhouette on PCA embedding
        if sub.obsm["X_pca"].shape[1] >= 2 and len(np.unique(new_labels)) >= 2:
            si = silhouette_score(
                sub.obsm["X_pca"][:, :min(10, sub.obsm["X_pca"].shape[1])],
                new_labels,
                sample_size=min(2000, sub.n_obs),
                random_state=42,
            )
        else:
            si = float("nan")

        return dict(
            ari=round(float(ari), 4),
            nmi=round(float(nmi), 4),
            silhouette=round(float(si), 4),
            n_genes_found=len(valid),
        )

    except Exception as e:
        return dict(ari=float("nan"), nmi=float("nan"),
                    silhouette=float("nan"), n_genes_found=len(valid),
                    error=str(e))


def evaluate_all(
    adata:       sc.AnnData,
    results:     dict[str, dict],
    cfg:         dict,
) -> dict[str, dict]:
    """
    Run evaluate_gene_set for every successful method result.

    Args:
        adata:    Preprocessed AnnData.
        results:  {method_name: result_dict} from benchmark runner.
        cfg:      Config dict.

    Returns:
        {method_name: {ari, nmi, silhouette, n_genes_found}}
    """
    pp  = cfg.get("preprocessing", {})
    ref = adata.obs["leiden"].values
    metrics: dict = {}

    for name, res in results.items():
        if not res.get("success", False):
            metrics[name] = dict(ari=float("nan"), nmi=float("nan"),
                                 silhouette=float("nan"), n_genes_found=0)
            continue
        print(f"    Evaluating {name} ({res['n_features']} genes) …")
        metrics[name] = evaluate_gene_set(
            adata,
            genes      = res["selected_genes"],
            reference  = ref,
            n_pcs      = pp.get("n_pcs", 40),
            n_neighbors= pp.get("n_neighbors", 10),
            resolution = pp.get("resolution", 1.0),
        )

    return metrics
