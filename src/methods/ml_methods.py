"""
ml_methods.py
─────────────
Machine-learning based feature selection for scRNA-seq.

Methods:
  mutual_information  — MI between gene expression and cell type (sklearn)
  chi2_selection      — Chi-squared test (sklearn, on raw counts)
  random_forest       — Random Forest feature importance (sklearn)
  pca_loadings        — Cumulative PCA loadings across top 20 PCs
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import issparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif, chi2


def _dense(X):
    return X.toarray() if issparse(X) else X


def mutual_information(adata, n_features: int = 2000) -> dict:
    """
    Mutual information between each gene and cell_type labels.
    Requires adata.obs['cell_type'].
    """
    start = time.time()
    try:
        if "cell_type" not in adata.obs.columns:
            return dict(selected_genes=[], n_features=0, time=time.time()-start,
                        success=False, error="No 'cell_type' column")
        X = _dense(adata.layers["log_normalized"])
        y = adata.obs["cell_type"].astype("category").cat.codes.values
        scores  = mutual_info_classif(X, y, random_state=42)
        scores  = np.nan_to_num(scores, nan=0.0)
        top_idx = np.argsort(scores)[-n_features:]
        genes   = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="ml")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def chi2_selection(adata, n_features: int = 2000) -> dict:
    """
    Chi-squared feature selection on raw counts.
    Requires adata.obs['cell_type'].
    Chi2 requires non-negative features, so raw counts are used.
    """
    start = time.time()
    try:
        if "cell_type" not in adata.obs.columns:
            return dict(selected_genes=[], n_features=0, time=time.time()-start,
                        success=False, error="No 'cell_type' column")
        X = np.maximum(_dense(adata.layers["raw_counts"]), 0)
        y = adata.obs["cell_type"].astype("category").cat.codes.values
        scores, _ = chi2(X, y)
        scores    = np.nan_to_num(scores, nan=0.0, posinf=0.0)
        top_idx   = np.argsort(scores)[-n_features:]
        genes     = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="ml")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def random_forest(adata, n_features: int = 2000) -> dict:
    """
    Random Forest feature importances.
    Requires adata.obs['cell_type'].
    """
    start = time.time()
    try:
        if "cell_type" not in adata.obs.columns:
            return dict(selected_genes=[], n_features=0, time=time.time()-start,
                        success=False, error="No 'cell_type' column")
        X  = _dense(adata.layers["log_normalized"])
        y  = adata.obs["cell_type"].astype("category").cat.codes.values
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        top_idx = np.argsort(rf.feature_importances_)[-n_features:]
        genes   = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="ml")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def pca_loadings(adata, n_features: int = 2000) -> dict:
    """
    Genes ranked by cumulative absolute loading across the top 20 PCs.
    Unsupervised — does not require cell type labels.
    """
    start = time.time()
    try:
        X = _dense(adata.layers["log_normalized"])
        X = np.nan_to_num(X, nan=0.0)
        n_comp = min(50, X.shape[1]-1, X.shape[0]-1)
        pca    = PCA(n_components=n_comp)
        pca.fit(X)
        n_use   = min(20, pca.components_.shape[0])
        scores  = np.abs(pca.components_[:n_use]).sum(axis=0)
        top_idx = np.argsort(scores)[-n_features:]
        genes   = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="ml")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))
