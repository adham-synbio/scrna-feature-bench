"""
preprocess.py
─────────────
Standard scRNA-seq preprocessing pipeline.

Produces two canonical data layers on every AnnData object:
  adata.layers['raw_counts']      — integer UMI counts (sparse)
  adata.layers['log_normalized']  — log1p(CPM / 10000)

Also runs Leiden clustering to add  adata.obs['leiden']
which is required by the supervised and DL feature selection methods.
"""

from __future__ import annotations

import warnings

import numpy as np
import scanpy as sc
from scipy.sparse import issparse

warnings.filterwarnings("ignore")


# ── Layer creation ─────────────────────────────────────────────────────────────

def add_layers(adata: sc.AnnData) -> sc.AnnData:
    """
    Ensure 'raw_counts' and 'log_normalized' layers exist.

    If raw_counts is missing, the current adata.X is used as a proxy.
    If log_normalized is missing, it is computed from raw_counts.
    """
    # ── raw_counts ──────────────────────────────────────────────────
    if "raw_counts" not in adata.layers:
        print("  Adding raw_counts layer from adata.X")
        adata.layers["raw_counts"] = adata.X.copy()

    # ── log_normalized ──────────────────────────────────────────────
    if "log_normalized" not in adata.layers:
        print("  Computing log_normalized layer …")
        tmp = adata.copy()
        tmp.X = adata.layers["raw_counts"].copy()
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
        adata.layers["log_normalized"] = tmp.X.copy()
        del tmp

    return adata


# ── Leiden clustering ──────────────────────────────────────────────────────────

def run_clustering(
    adata: sc.AnnData,
    n_pcs:       int   = 40,
    n_neighbors: int   = 10,
    resolution:  float = 1.0,
    layer:       str   = "log_normalized",
) -> sc.AnnData:
    """
    Run PCA → neighbors → Leiden clustering on a copy of the data,
    then transfer the 'leiden' cluster assignments back to adata.

    The original adata.X is preserved; only adata.obs['leiden'] is added.
    """
    print(f"  Clustering ({layer} layer, res={resolution}) …")
    tmp = adata.copy()
    tmp.X = adata.layers[layer].copy()

    sc.tl.pca(tmp, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(tmp, n_neighbors=n_neighbors, n_pcs=n_pcs)
    sc.tl.leiden(tmp, resolution=resolution)

    adata.obs["leiden"] = tmp.obs["leiden"].values
    n_clusters = adata.obs["leiden"].nunique()
    print(f"  Created {n_clusters} Leiden clusters")
    del tmp
    return adata


# ── QC metrics ─────────────────────────────────────────────────────────────────

def compute_qc(adata: sc.AnnData) -> sc.AnnData:
    """
    Compute standard per-cell and per-gene QC metrics:
      n_genes_by_counts, total_counts, pct_counts_mt (if MT genes present).
    """
    is_mt = adata.var_names.str.upper().str.startswith(("MT-", "MT."))
    adata.var["mt"] = is_mt
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )
    return adata


# ── Full pipeline ──────────────────────────────────────────────────────────────

def preprocess(
    adata:       sc.AnnData,
    n_pcs:       int   = 40,
    n_neighbors: int   = 10,
    resolution:  float = 1.0,
) -> sc.AnnData:
    """
    Full preprocessing pipeline:
      1. Add QC metrics
      2. Ensure raw_counts + log_normalized layers
      3. Run Leiden clustering

    Returns the modified AnnData in place.
    """
    print(f"  Input: {adata.n_obs} cells × {adata.n_vars} genes")

    adata = compute_qc(adata)
    adata = add_layers(adata)

    if "leiden" not in adata.obs.columns:
        adata = run_clustering(adata, n_pcs, n_neighbors, resolution)
    else:
        print("  Leiden clusters already present — skipping clustering")

    print(f"  Layers: {list(adata.layers.keys())}")
    print(f"  Clusters: {adata.obs['leiden'].nunique()}")
    return adata


def preprocess_all(
    datasets: dict[str, sc.AnnData],
    cfg: dict,
) -> dict[str, sc.AnnData]:
    """Preprocess all datasets in-place."""
    pp = cfg.get("preprocessing", {})
    for name, adata in datasets.items():
        print(f"\nPreprocessing: {name}")
        datasets[name] = preprocess(
            adata,
            n_pcs       = pp.get("n_pcs", 40),
            n_neighbors = pp.get("n_neighbors", 10),
            resolution  = pp.get("resolution", 1.0),
        )
    return datasets
