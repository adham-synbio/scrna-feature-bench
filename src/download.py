"""
download.py
───────────
Download public scRNA-seq / Visium datasets from 10x Genomics and
EBI Single Cell Expression Atlas.

All datasets are saved as .h5ad files.  The download functions are
idempotent — they load from disk if the file already exists.

Datasets
--------
pbmc3k       : 2,700 PBMCs from 10x Genomics (sc.datasets.pbmc3k)
pbmc68k      : 68k PBMCs from 10x Genomics (sc.datasets.pbmc68k_reduced)
visium_heart : Visium V1_Human_Heart spatial dataset
visium_brain : Visium V1_Human_Brain_Section_1 spatial dataset
"""

from __future__ import annotations

import os
import warnings

import scanpy as sc
import pandas as pd

warnings.filterwarnings("ignore")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_unique_var_names(adata):
    """Ensure gene names (var_names) are unique strings."""
    adata.var_names = adata.var_names.astype(str)
    seen: dict = {}
    new_names = []
    for name in adata.var_names:
        if name in seen:
            seen[name] += 1
            new_names.append(f"{name}-{seen[name]}")
        else:
            seen[name] = 0
            new_names.append(name)
    adata.var_names = pd.Index(new_names)
    return adata


def _cluster_for_annotation(adata, n_top_genes: int = 2000, resolution: float = 0.5):
    """
    Run a quick preprocessing + Leiden clustering pipeline to produce
    a 'cell_type' annotation when none is available.
    """
    import scanpy as sc
    tmp = adata.copy()
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_top_genes)
    sc.pp.pca(tmp, n_comps=50)
    sc.pp.neighbors(tmp)
    sc.tl.leiden(tmp, resolution=resolution)
    adata.obs["cell_type"] = tmp.obs["leiden"].values
    return adata


# ── Individual dataset downloaders ─────────────────────────────────────────────

def download_pbmc3k(data_dir: str) -> sc.AnnData:
    """PBMC 3K — classic 10x Genomics tutorial dataset (2,700 cells)."""
    path = os.path.join(data_dir, "pbmc3k.h5ad")
    if os.path.exists(path):
        print(f"  Loading cached pbmc3k from {path}")
        return sc.read_h5ad(path)

    print("  Downloading PBMC 3K from 10x Genomics …")
    adata = sc.datasets.pbmc3k()
    adata = _make_unique_var_names(adata)

    # Transfer cell-type labels from the processed version
    try:
        processed = sc.datasets.pbmc3k_processed()
        shared    = adata.obs_names.intersection(processed.obs_names)
        adata.obs["cell_type"] = "Unknown"
        adata.obs.loc[shared, "cell_type"] = processed.obs.loc[shared, "louvain"].values
        print(f"  Transferred cell-type labels for {len(shared)} cells")
    except Exception as e:
        print(f"  Could not transfer labels ({e}), clustering instead …")
        adata = _cluster_for_annotation(adata)

    adata.write(path)
    print(f"  Saved → {path}  ({adata.n_obs} cells × {adata.n_vars} genes)")
    return adata


def download_pbmc68k(data_dir: str) -> sc.AnnData:
    """PBMC 68K — reduced version from 10x Genomics (~70k PBMCs)."""
    path = os.path.join(data_dir, "pbmc68k.h5ad")
    if os.path.exists(path):
        print(f"  Loading cached pbmc68k from {path}")
        return sc.read_h5ad(path)

    print("  Downloading PBMC 68K (reduced) from 10x Genomics …")
    adata = sc.datasets.pbmc68k_reduced()
    adata = _make_unique_var_names(adata)

    if "cell_type" not in adata.obs.columns:
        if "bulk_labels" in adata.obs.columns:
            adata.obs["cell_type"] = adata.obs["bulk_labels"]
        else:
            adata = _cluster_for_annotation(adata)

    adata.write(path)
    print(f"  Saved → {path}  ({adata.n_obs} cells × {adata.n_vars} genes)")
    return adata


def download_visium_heart(data_dir: str) -> sc.AnnData | None:
    """Visium V1_Human_Heart spatial transcriptomics dataset."""
    path = os.path.join(data_dir, "visium_heart.h5ad")
    if os.path.exists(path):
        print(f"  Loading cached visium_heart from {path}")
        return sc.read_h5ad(path)

    print("  Downloading Visium Human Heart from 10x Genomics …")
    try:
        adata = sc.datasets.visium_sge("V1_Human_Heart")
        adata = _make_unique_var_names(adata)

        if "cell_type" not in adata.obs.columns:
            adata = _cluster_for_annotation(adata)

        adata.write(path)
        print(f"  Saved → {path}  ({adata.n_obs} spots × {adata.n_vars} genes)")
        return adata
    except Exception as e:
        print(f"  Failed to download visium_heart: {e}")
        print("  Tip: download manually from https://www.10xgenomics.com/datasets"
              " and place as data/visium_heart.h5ad")
        return None


def download_visium_brain(data_dir: str) -> sc.AnnData | None:
    """Visium Human Brain Section 1 spatial transcriptomics dataset."""
    path = os.path.join(data_dir, "visium_brain.h5ad")
    if os.path.exists(path):
        print(f"  Loading cached visium_brain from {path}")
        return sc.read_h5ad(path)

    print("  Downloading Visium Human Brain Section 1 …")
    candidates = [
        "V1_Human_Brain_Section_1",
        "V1_Human_Brain_Section_2",
        "V1_Adult_Mouse_Brain",
    ]
    for sample in candidates:
        try:
            print(f"    Trying {sample} …")
            adata = sc.datasets.visium_sge(sample)
            adata = _make_unique_var_names(adata)

            if "cell_type" not in adata.obs.columns:
                adata = _cluster_for_annotation(adata)

            adata.write(path)
            print(f"  Saved → {path}  ({adata.n_obs} spots × {adata.n_vars} genes)")
            return adata
        except Exception as e:
            print(f"    {sample} failed: {e}")

    print("  Could not download any visium_brain sample.")
    print("  Tip: place a manually downloaded .h5ad as data/visium_brain.h5ad")
    return None


# ── Registry ───────────────────────────────────────────────────────────────────

_DOWNLOADERS = {
    "pbmc3k":       download_pbmc3k,
    "pbmc68k":      download_pbmc68k,
    "visium_heart": download_visium_heart,
    "visium_brain": download_visium_brain,
}


def download_datasets(
    names: list[str],
    data_dir: str = "data",
) -> dict[str, sc.AnnData]:
    """
    Download and return a dict of {name: AnnData} for all requested datasets.

    Args:
        names:    List of dataset names (keys of _DOWNLOADERS).
        data_dir: Directory where .h5ad files are cached.

    Returns:
        Dict of successfully loaded AnnData objects.
    """
    os.makedirs(data_dir, exist_ok=True)
    loaded: dict = {}

    for name in names:
        if name not in _DOWNLOADERS:
            print(f"  Unknown dataset '{name}'. "
                  f"Available: {list(_DOWNLOADERS.keys())}")
            continue
        print(f"\nDataset: {name}")
        adata = _DOWNLOADERS[name](data_dir)
        if adata is not None:
            loaded[name] = adata

    print(f"\nLoaded {len(loaded)}/{len(names)} datasets: {list(loaded.keys())}")
    return loaded
