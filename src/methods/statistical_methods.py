"""
statistical_methods.py
──────────────────────
Classical statistical feature selection methods for scRNA-seq.

Methods:
  variance        — Top genes by expression variance
  cv_based        — Top genes by coefficient of variation
  gini            — Top genes by Gini coefficient (cell-type specificity)
  brennecke       — Brennecke et al. 2013 — CV² vs mean trend residuals
  anova_ftest     — ANOVA F-score (requires cell_type label)
"""

from __future__ import annotations

import time

import numpy as np
from scipy.sparse import issparse
from scipy.optimize import curve_fit
from sklearn.feature_selection import f_classif


def _dense(X):
    return X.toarray() if issparse(X) else X


def variance(adata, n_features: int = 2000) -> dict:
    """Select top genes by variance in log-normalised space."""
    start = time.time()
    try:
        X = _dense(adata.layers["log_normalized"])
        scores  = np.var(X, axis=0)
        top_idx = np.argsort(scores)[-n_features:]
        genes   = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="statistical")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def cv_based(adata, n_features: int = 2000) -> dict:
    """Select top genes by coefficient of variation (std / mean)."""
    start = time.time()
    try:
        X      = _dense(adata.layers["log_normalized"])
        means  = np.mean(X, axis=0)
        stds   = np.std(X, axis=0)
        scores = stds / (means + 1e-8)
        top_idx = np.argsort(scores)[-n_features:]
        genes   = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="statistical")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def gini(adata, n_features: int = 2000) -> dict:
    """
    Gini coefficient per gene — captures cell-type specificity.
    High Gini → expressed in only a subset of cells.
    """
    start = time.time()
    try:
        X = _dense(adata.layers["raw_counts"])

        def _gini_score(vec):
            nz = vec[vec > 0]
            if len(nz) < 2:
                return 0.0
            sv  = np.sort(nz)
            n   = len(sv)
            cs  = np.cumsum(sv)
            return (2 * np.sum(np.arange(1, n+1) * sv) / (n * cs[-1])) - (n+1)/n

        print(f"    Computing Gini for {X.shape[1]} genes …")
        scores  = np.array([_gini_score(X[:, i]) for i in range(X.shape[1])])
        means   = X.mean(axis=0)
        valid   = (means > 0) & (scores > 0)
        if valid.sum() < n_features:
            valid = means > 0
        v_scores = scores[valid]
        v_genes  = adata.var_names[valid]
        top_idx  = np.argsort(v_scores)[-min(n_features, len(v_genes)):]
        genes    = v_genes[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="statistical")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def brennecke(adata, n_features: int = 2000) -> dict:
    """
    Brennecke et al. 2013: identify highly variable genes by
    fitting a CV²–mean trend and selecting genes with the
    largest positive residuals.
    """
    start = time.time()
    try:
        X      = _dense(adata.layers["raw_counts"])
        means  = np.mean(X, axis=0)
        variances = np.var(X, axis=0)

        valid  = (means > 0.1) & (variances > 0)
        if valid.sum() < n_features:
            valid = (means > 0) & (variances > 0)

        m_filt = means[valid]
        v_filt = variances[valid]
        g_filt = adata.var_names[valid]

        cv2    = v_filt / (m_filt**2)
        log_m  = np.log2(m_filt + 1)
        log_cv2 = np.log2(cv2 + 1)

        finite = np.isfinite(log_m) & np.isfinite(log_cv2)
        if finite.sum() < n_features:
            # Fallback: rank by CV²
            top_idx = np.argsort(cv2)[-n_features:]
            genes   = g_filt[top_idx].tolist()
        else:
            coeffs   = np.polyfit(log_m[finite], log_cv2[finite], deg=1)
            expected = np.polyval(coeffs, log_m[finite])
            residuals = log_cv2[finite] - expected
            top_idx  = np.argsort(residuals)[-min(n_features, finite.sum()):]
            genes    = g_filt[finite][top_idx].tolist()

        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="statistical")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


def anova_ftest(adata, n_features: int = 2000) -> dict:
    """
    One-way ANOVA F-score per gene across cell types.
    Requires adata.obs['cell_type'].
    """
    start = time.time()
    try:
        if "cell_type" not in adata.obs.columns:
            return dict(selected_genes=[], n_features=0,
                        time=time.time()-start, success=False,
                        error="No 'cell_type' column")
        X = _dense(adata.layers["log_normalized"])
        y = adata.obs["cell_type"].astype("category").cat.codes.values
        f_scores, _ = f_classif(X, y)
        f_scores    = np.nan_to_num(f_scores, nan=0.0)
        top_idx     = np.argsort(f_scores)[-n_features:]
        genes       = adata.var_names[top_idx].tolist()
        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="statistical")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))
