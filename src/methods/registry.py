"""
registry.py
───────────
Single source of truth for all feature selection methods.

Adding a new method:
  1. Implement it in the appropriate module (scanpy / statistical / ml / dl)
  2. Add it to METHODS below with a group tag
  3. That's it — the benchmark runner picks it up automatically
"""

from __future__ import annotations

import functools
import time

import scanpy as sc

from .scanpy_methods     import seurat_hvg, seurat_v3_hvg, cellranger_hvg, pearson_residuals
from .statistical_methods import variance, cv_based, gini, brennecke, anova_ftest
from .ml_methods         import mutual_information, chi2_selection, random_forest, pca_loadings
from .dl_methods         import integrated_gradients, deeplift, gradient_shap


# ── Method registry ───────────────────────────────────────────────────────────
# Each entry: (callable, group)
#   callable  : fn(adata, n_features) -> dict
#   group     : "scanpy" | "statistical" | "ml" | "dl"

METHODS: dict[str, tuple] = {
    # ── scanpy / HVG ──────────────────────────────────────────────
    "Seurat_HVG":         (seurat_hvg,            "scanpy"),
    "Seurat_v3_HVG":      (seurat_v3_hvg,         "scanpy"),
    "CellRanger_HVG":     (cellranger_hvg,         "scanpy"),
    "Pearson_Residuals":  (pearson_residuals,      "scanpy"),

    # ── Statistical ───────────────────────────────────────────────
    "Variance":           (variance,               "statistical"),
    "CV_Based":           (cv_based,               "statistical"),
    "Gini_Coefficient":   (gini,                   "statistical"),
    "Brennecke":          (brennecke,              "statistical"),
    "ANOVA_F_Test":       (anova_ftest,            "statistical"),

    # ── ML ────────────────────────────────────────────────────────
    "Mutual_Information": (mutual_information,     "ml"),
    "Chi2_Selection":     (chi2_selection,         "ml"),
    "Random_Forest":      (random_forest,          "ml"),
    "PCA_Loadings":       (pca_loadings,           "ml"),

    # ── Deep Learning ─────────────────────────────────────────────
    "IntegratedGradients":(integrated_gradients,   "dl"),
    "DeepLIFT":           (deeplift,               "dl"),
    "GradientSHAP":       (gradient_shap,          "dl"),
}


def get_methods(cfg: dict) -> dict[str, tuple]:
    """
    Filter METHODS according to config flags.

    Returns:
        Subset of METHODS that should be run.
    """
    fs = cfg.get("feature_selection", {})
    group_flags = {
        "scanpy":      fs.get("run_scanpy",      True),
        "statistical": fs.get("run_statistical", True),
        "ml":          fs.get("run_ml",          True),
        "dl":          fs.get("run_dl",          False),
    }
    return {
        name: (fn, group)
        for name, (fn, group) in METHODS.items()
        if group_flags.get(group, True)
    }


def run_method(
    name:       str,
    adata:      sc.AnnData,
    n_features: int,
    dl_kwargs:  dict | None = None,
) -> dict:
    """
    Run a single method by name and return its result dict.

    Result dict always contains:
        selected_genes : list[str]
        n_features     : int
        time           : float  (seconds)
        success        : bool
        method_type    : str    (if success)
        error          : str    (if not success)
    """
    if name not in METHODS:
        return dict(selected_genes=[], n_features=0, time=0,
                    success=False, error=f"Unknown method '{name}'")

    fn, group = METHODS[name]

    if group == "dl" and dl_kwargs:
        call = functools.partial(fn, n_features=n_features, **dl_kwargs)
    else:
        call = functools.partial(fn, n_features=n_features)

    return call(adata)
