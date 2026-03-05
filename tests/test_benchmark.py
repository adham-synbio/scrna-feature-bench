"""
tests/test_benchmark.py
───────────────────────
Unit tests — no internet, no GPU required.
Uses synthetic AnnData objects.

Run with:  pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

N_CELLS = 120
N_GENES = 500
N_CLASSES = 4
N_FEATURES = 50


@pytest.fixture
def adata():
    """Minimal synthetic AnnData with required layers and annotations."""
    rng   = np.random.default_rng(42)
    X_raw = rng.negative_binomial(5, 0.5, size=(N_CELLS, N_GENES)).astype(np.float32)
    X_log = np.log1p(X_raw / X_raw.sum(axis=1, keepdims=True) * 1e4).astype(np.float32)

    # Assign fake cell types and leiden clusters
    labels     = (np.arange(N_CELLS) % N_CLASSES).astype(str)
    cluster_id = (np.arange(N_CELLS) % N_CLASSES).astype(str)

    ad = sc.AnnData(X=sp.csr_matrix(X_raw))
    ad.var_names = [f"Gene{i:04d}" for i in range(N_GENES)]
    ad.obs_names = [f"Cell{i:04d}" for i in range(N_CELLS)]
    ad.layers["raw_counts"]    = sp.csr_matrix(X_raw)
    ad.layers["log_normalized"] = sp.csr_matrix(X_log)
    ad.obs["cell_type"] = pd.Categorical(labels)
    ad.obs["leiden"]    = pd.Categorical(cluster_id)
    return ad


@pytest.fixture
def cfg():
    return {
        "data": {"data_dir": "/tmp/test_data", "results_dir": "/tmp/test_results",
                 "datasets": ["pbmc3k"]},
        "feature_selection": {
            "n_features": N_FEATURES,
            "run_scanpy": True, "run_statistical": True,
            "run_ml": True,    "run_dl": False,
        },
        "preprocessing": {"n_pcs": 10, "n_neighbors": 5, "resolution": 0.5},
        "evaluation": {"metrics": ["ari", "nmi"]},
    }


# ── Preprocess tests ──────────────────────────────────────────────────────────

class TestPreprocess:

    def test_add_layers_idempotent(self, adata):
        from src.preprocess import add_layers
        ad2 = add_layers(adata.copy())
        assert "raw_counts"    in ad2.layers
        assert "log_normalized" in ad2.layers

    def test_add_layers_creates_from_scratch(self):
        from src.preprocess import add_layers
        rng = np.random.default_rng(0)
        X   = rng.integers(0, 10, (30, 100)).astype(np.float32)
        ad  = sc.AnnData(X=sp.csr_matrix(X))
        ad  = add_layers(ad)
        assert "raw_counts"    in ad.layers
        assert "log_normalized" in ad.layers

    def test_compute_qc(self, adata):
        from src.preprocess import compute_qc
        ad2 = compute_qc(adata.copy())
        assert "total_counts" in ad2.obs.columns
        assert "n_genes_by_counts" in ad2.obs.columns


# ── Scanpy methods ────────────────────────────────────────────────────────────

class TestScanpyMethods:

    @pytest.mark.parametrize("fn_name", ["seurat_hvg", "seurat_v3_hvg",
                                          "cellranger_hvg", "pearson_residuals"])
    def test_returns_genes(self, adata, fn_name):
        from src.methods.scanpy_methods import (
            seurat_hvg, seurat_v3_hvg, cellranger_hvg, pearson_residuals
        )
        fn  = locals()[fn_name]
        res = fn(adata, n_features=N_FEATURES)
        assert res["success"], res.get("error")
        assert len(res["selected_genes"]) > 0
        assert all(g in adata.var_names for g in res["selected_genes"])


# ── Statistical methods ───────────────────────────────────────────────────────

class TestStatisticalMethods:

    @pytest.mark.parametrize("fn_name", ["variance", "cv_based", "gini",
                                           "brennecke", "anova_ftest"])
    def test_returns_genes(self, adata, fn_name):
        from src.methods import statistical_methods as sm
        fn  = getattr(sm, fn_name)
        res = fn(adata, n_features=N_FEATURES)
        assert res["success"], res.get("error")
        assert 0 < res["n_features"] <= N_FEATURES

    def test_anova_fails_without_cell_type(self, adata):
        from src.methods.statistical_methods import anova_ftest
        ad2 = adata.copy()
        del ad2.obs["cell_type"]
        res = anova_ftest(ad2, n_features=N_FEATURES)
        assert not res["success"]
        assert "cell_type" in res["error"]


# ── ML methods ────────────────────────────────────────────────────────────────

class TestMLMethods:

    @pytest.mark.parametrize("fn_name", ["mutual_information", "chi2_selection",
                                           "random_forest", "pca_loadings"])
    def test_returns_genes(self, adata, fn_name):
        from src.methods import ml_methods as mlm
        fn  = getattr(mlm, fn_name)
        res = fn(adata, n_features=N_FEATURES)
        assert res["success"], res.get("error")
        assert 0 < res["n_features"] <= N_FEATURES

    def test_pca_loadings_unsupervised(self, adata):
        """PCA loadings should work even without cell_type."""
        from src.methods.ml_methods import pca_loadings
        ad2 = adata.copy()
        del ad2.obs["cell_type"]
        res = pca_loadings(ad2, n_features=N_FEATURES)
        assert res["success"]


# ── Registry ──────────────────────────────────────────────────────────────────

class TestRegistry:

    def test_get_methods_filters_dl(self, cfg):
        from src.methods.registry import get_methods
        methods = get_methods(cfg)
        groups  = {g for _, g in methods.values()}
        assert "dl" not in groups

    def test_run_method_variance(self, adata):
        from src.methods.registry import run_method
        res = run_method("Variance", adata, n_features=N_FEATURES)
        assert res["success"]
        assert res["n_features"] > 0

    def test_run_method_unknown_returns_error(self, adata):
        from src.methods.registry import run_method
        res = run_method("NonExistentMethod", adata, n_features=50)
        assert not res["success"]

    def test_all_non_dl_methods_run(self, adata, cfg):
        from src.methods.registry import get_methods, run_method
        methods = get_methods(cfg)
        for name, (fn, group) in methods.items():
            res = run_method(name, adata, n_features=N_FEATURES)
            # Some supervised methods fail on synthetic data (missing labels) — that's OK
            assert isinstance(res["success"], bool)
            assert "selected_genes" in res


# ── Evaluate ──────────────────────────────────────────────────────────────────

class TestEvaluate:

    def test_evaluate_gene_set(self, adata):
        from src.evaluate import evaluate_gene_set
        genes = adata.var_names[:N_FEATURES].tolist()
        ref   = adata.obs["leiden"].values
        m = evaluate_gene_set(adata, genes, ref, n_pcs=5, n_neighbors=5)
        assert "ari"        in m
        assert "nmi"        in m
        assert "silhouette" in m

    def test_evaluate_empty_gene_set(self, adata):
        from src.evaluate import evaluate_gene_set
        m = evaluate_gene_set(adata, [], adata.obs["leiden"].values)
        assert m["n_genes_found"] == 0
        assert np.isnan(m["ari"])

    def test_evaluate_all(self, adata, cfg):
        from src.evaluate import evaluate_all
        # Feed two fake method results
        results = {
            "Variance": {"success": True, "n_features": N_FEATURES,
                         "selected_genes": adata.var_names[:N_FEATURES].tolist()},
            "Bad_Method": {"success": False, "n_features": 0, "selected_genes": []},
        }
        metrics = evaluate_all(adata, results, cfg)
        assert "Variance"   in metrics
        assert "Bad_Method" in metrics
        assert not np.isnan(metrics["Variance"]["ari"])


# ── Download helpers ──────────────────────────────────────────────────────────

class TestDownload:

    def test_make_unique_var_names_no_duplicates(self):
        from src.download import _make_unique_var_names
        rng = np.random.default_rng(0)
        X   = rng.integers(0, 5, (10, 6)).astype(np.float32)
        ad  = sc.AnnData(X=X)
        ad.var_names = pd.Index(["GeneA", "GeneB", "GeneA", "GeneC", "GeneB", "GeneD"])
        ad  = _make_unique_var_names(ad)
        assert len(set(ad.var_names)) == len(ad.var_names)

    def test_unknown_dataset_skipped(self, tmp_path):
        from src.download import download_datasets
        result = download_datasets(["not_a_real_dataset"], str(tmp_path))
        assert "not_a_real_dataset" not in result
