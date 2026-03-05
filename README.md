# scRNA-seq Feature Selection Benchmark

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![scanpy](https://img.shields.io/badge/scanpy-1.9+-purple.svg)](https://scanpy.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Systematic benchmarking of **16 feature selection methods** for single-cell RNA-seq data, evaluated across multiple public datasets by their ability to preserve biologically meaningful clusters.

---

## Methods Benchmarked

| Group | Method | Implementation |
|---|---|---|
| **HVG / scanpy** | Seurat HVG, Seurat v3 HVG, CellRanger HVG, Pearson Residuals | `scanpy` official |
| **Statistical** | Variance, CV, Gini Coefficient, Brennecke, ANOVA F-test | custom numpy/scipy |
| **Machine Learning** | Mutual Information, Chi², Random Forest, PCA Loadings | `scikit-learn` |
| **Deep Learning** | Integrated Gradients, DeepLIFT, GradientSHAP | `captum` + `torch` |

---

## Datasets

| Dataset | Type | Source |
|---|---|---|
| PBMC 3K | scRNA-seq | 10x Genomics (via scanpy) |
| PBMC 68K | scRNA-seq | 10x Genomics (via scanpy) |
| Visium Heart | Spatial transcriptomics | 10x Genomics V1_Human_Heart |
| Visium Brain | Spatial transcriptomics | 10x Genomics V1_Human_Brain |

---

## Evaluation Metrics

Each method's selected genes are used to re-cluster the dataset.  Cluster quality is measured against a full-gene-set Leiden reference:

| Metric | Description |
|---|---|
| **ARI** | Adjusted Rand Index — cluster label agreement |
| **NMI** | Normalised Mutual Information — cluster structure overlap |
| **Silhouette** | Silhouette score in PCA space — intra-cluster compactness |

---

## Quickstart

### 1 — Install

```bash
git clone https://github.com/YOUR_USERNAME/scrna-feature-bench.git
cd scrna-feature-bench
pip install -r requirements.txt
```

For deep learning methods:
```bash
pip install torch captum
```

### 2 — Download data

```bash
python scripts/download_data.py
# or specific datasets only:
python scripts/download_data.py --datasets pbmc3k visium_heart
```

### 3 — Run full benchmark

```bash
python scripts/run_benchmark.py --config configs/benchmark.yaml
```

### 4 — Quick test (one dataset, fast methods only)

```bash
python scripts/run_benchmark.py \
    --config configs/benchmark.yaml \
    --datasets pbmc3k \
    --skip_groups dl
```

### 5 — Run specific methods

```bash
python scripts/run_benchmark.py \
    --config configs/benchmark.yaml \
    --methods Seurat_HVG Variance PCA_Loadings Random_Forest
```

---

## Project Structure

```
scrna-feature-bench/
├── src/
│   ├── download.py          # Dataset download (10x Genomics, EBI Atlas)
│   ├── preprocess.py        # Layers, QC, Leiden clustering
│   ├── evaluate.py          # ARI / NMI / Silhouette scoring
│   ├── visualize.py         # All plots
│   └── methods/
│       ├── registry.py      # Central method registry
│       ├── scanpy_methods.py   # HVG methods
│       ├── statistical_methods.py  # Variance, Gini, Brennecke ...
│       ├── ml_methods.py    # MI, Chi2, RF, PCA loadings
│       └── dl_methods.py    # IG, DeepLIFT, GradientSHAP (captum)
├── scripts/
│   ├── download_data.py     # CLI: download datasets
│   └── run_benchmark.py     # CLI: run full benchmark
├── configs/
│   └── benchmark.yaml       # All settings
├── tests/
│   └── test_benchmark.py    # 20 unit tests (no internet needed)
└── requirements.txt
```

---

## Configuration

Edit `configs/benchmark.yaml` to control everything:

```yaml
feature_selection:
  n_features: 2000       # genes to select per method
  run_scanpy:      true
  run_statistical: true
  run_ml:          true
  run_dl:          false  # requires GPU + captum

preprocessing:
  resolution: 1.0         # Leiden clustering resolution
  dl_n_epochs: 20         # epochs for DL classifier
  dl_sample_size: 500     # cells sampled for attribution
```

---

## Outputs

After a full run, `results/` contains:

| File | Description |
|---|---|
| `benchmark_results.csv` | One row per (dataset × method): n_features, time, ARI, NMI, SI |
| `selected_genes.json` | Full gene lists per method × dataset |
| `results.pkl` | Complete result objects |
| `checkpoints/` | Per-dataset checkpoints (safe against crashes) |
| `plots/method_comparison_ari.png` | Grouped bar chart per dataset |
| `plots/summary_heatmap.png` | All metrics at a glance |
| `plots/overlap_heatmap_*.png` | Jaccard similarity between gene sets |
| `plots/timing.png` | Execution time comparison |
| `plots/umap_*.png` | UMAP coloured by Leiden clusters |

---

## Adding a New Method

1. Implement `my_method(adata, n_features) -> dict` in the appropriate module
2. Add it to `METHODS` in `src/methods/registry.py`
3. Done — the benchmark runner picks it up automatically

The result dict must contain:
```python
{
    "selected_genes": ["Gene1", "Gene2", ...],
    "n_features":     int,
    "time":           float,
    "success":        bool,
    "method_type":    str,   # "scanpy" | "statistical" | "ml" | "dl"
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## License

MIT
