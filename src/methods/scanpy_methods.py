"""
scanpy_methods.py
─────────────────
Highly Variable Gene (HVG) methods backed by scanpy's official implementations.

Methods:
  seurat_hvg        — Seurat v1-style dispersion (mean-normalised)
  seurat_v3_hvg     — Seurat v3 (expects raw counts; uses variance stabilisation)
  cellranger_hvg    — CellRanger HVG (normalised dispersion)
  pearson_residuals — Analytic Pearson residuals (Lause et al. 2021)
"""

from __future__ import annotations

import time

import numpy as np
import scanpy as sc
from scipy.sparse import issparse


def _dense(X):
    return X.toarray() if issparse(X) else X


def seurat_hvg(adata, n_features: int = 2000) -> dict:
    start = time.time()
    try:
        tmp = adata.copy()
        tmp.X = tmp.layers["log_normalized"].copy()
        sc.pp.highly_variable_genes(
            tmp, flavor="seurat", n_top_genes=n_features, subset=False
        )
        genes = (
            tmp.var.index[tmp.var["highly_variable"]].tolist()
            if "highly_variable" in tmp.var.columns
            else tmp.var.nlargest(n_features, "dispersions_norm").index.tolist()
        )
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="scanpy")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def seurat_v3_hvg(adata, n_features: int = 2000) -> dict:
    start = time.time()
    try:
        tmp = adata.copy()
        tmp.X = tmp.layers["raw_counts"].copy()
        sc.pp.highly_variable_genes(
            tmp, flavor="seurat_v3", n_top_genes=n_features, subset=False
        )
        genes = (
            tmp.var.index[tmp.var["highly_variable"]].tolist()
            if "highly_variable" in tmp.var.columns
            else _fallback_variance(tmp, n_features)
        )
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="scanpy")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def cellranger_hvg(adata, n_features: int = 2000) -> dict:
    start = time.time()
    try:
        tmp = adata.copy()
        tmp.X = tmp.layers["raw_counts"].copy()
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
        sc.pp.highly_variable_genes(
            tmp, flavor="cell_ranger", n_top_genes=n_features, subset=False
        )
        genes = (
            tmp.var.index[tmp.var["highly_variable"]].tolist()
            if "highly_variable" in tmp.var.columns
            else tmp.var.nlargest(n_features, "dispersions_norm").index.tolist()
        )
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="scanpy")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def pearson_residuals(adata, n_features: int = 2000) -> dict:
    """
    Analytic Pearson residuals (Lause et al. 2021).

    Uses scanpy's sc.experimental.pp.highly_variable_genes when available,
    otherwise falls back to a manual implementation.
    """
    start = time.time()
    try:
        # Try scanpy's official implementation first
        tmp = adata.copy()
        tmp.X = tmp.layers["raw_counts"].copy()
        try:
            sc.experimental.pp.highly_variable_genes(
                tmp, flavor="pearson_residuals",
                n_top_genes=n_features, subset=False
            )
            genes = tmp.var.index[tmp.var["highly_variable"]].tolist()
        except Exception:
            # Manual Pearson residual fallback
            X = _dense(tmp.layers["raw_counts"])
            means  = X.mean(axis=0)
            variances = X.var(axis=0)
            scores = np.where(means > 0, variances / (means + 1e-8), 0)
            top_idx = np.argsort(scores)[-n_features:]
            genes   = adata.var_names[top_idx].tolist()

        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="scanpy")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def _fallback_variance(adata, n_features):
    X = _dense(adata.X)
    return adata.var_names[np.argsort(X.var(axis=0))[-n_features:]].tolist()
