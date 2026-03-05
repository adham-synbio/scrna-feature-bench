"""
visualize.py
────────────
Visualisation for the scRNA-seq feature selection benchmark.

Plots produced:
  method_comparison.png   — Grouped bar chart: ARI / NMI / SI per method × dataset
  timing.png              — Execution time per method (log scale)
  overlap_heatmap.png     — Jaccard similarity between selected gene sets
  feature_counts.png      — Number of features selected per method
  umap_clusters.png       — UMAP with Leiden clusters for each dataset
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


PALETTE = [
    "#1F6FEB", "#2DA44E", "#E8560A", "#A371F7",
    "#D29922", "#58A6FF", "#EA6045", "#238636",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _save(fig, out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── 1. Method comparison bar chart ────────────────────────────────────────────

def plot_method_comparison(
    results_df: pd.DataFrame,
    out_dir:    str,
    metric:     str = "ari",
) -> None:
    """
    Grouped bar chart: x = method, groups = dataset, y = metric.

    Args:
        results_df: DataFrame with columns [dataset, method, ari, nmi, silhouette].
        metric:     One of "ari", "nmi", "silhouette".
    """
    pivot    = results_df.pivot(index="method", columns="dataset", values=metric).dropna(how="all")
    n_m      = len(pivot)
    n_d      = len(pivot.columns)
    width    = 0.7 / n_d

    fig, ax = plt.subplots(figsize=(max(10, n_m * 0.9), 5))
    x       = np.arange(n_m)

    for i, dataset in enumerate(pivot.columns):
        offset = (i - n_d / 2 + 0.5) * width
        bars   = ax.bar(
            x + offset, pivot[dataset],
            width=width * 0.9,
            label=dataset,
            color=PALETTE[i % len(PALETTE)],
            alpha=0.85,
        )
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h) and h > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                        f"{h:.2f}", ha="center", va="bottom", fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(f"Feature Selection Benchmark — {metric.upper()} by Method", fontsize=13)
    ax.axhline(0, color="k", linewidth=0.8, alpha=0.4)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, f"method_comparison_{metric}.png")


# ── 2. Timing chart ───────────────────────────────────────────────────────────

def plot_timing(results_df: pd.DataFrame, out_dir: str) -> None:
    """Horizontal bar chart of median execution time per method (log scale)."""
    if "time" not in results_df.columns:
        return
    timing = (
        results_df.groupby("method")["time"]
        .median()
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(6, max(4, len(timing) * 0.35)))
    ax.barh(timing.index, timing.values, color="#1F6FEB", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Median execution time (s, log scale)", fontsize=11)
    ax.set_title("Execution Time per Method", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    for i, (v) in enumerate(timing.values):
        ax.text(v * 1.05, i, f"{v:.1f}s", va="center", fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir, "timing.png")


# ── 3. Gene overlap heatmap ───────────────────────────────────────────────────

def _jaccard(a: list, b: list) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / max(len(sa | sb), 1)


def plot_overlap_heatmap(
    gene_sets: dict[str, list[str]],
    out_dir:   str,
    dataset_name: str = "",
) -> None:
    """Heatmap of Jaccard similarity between all pairs of selected gene sets."""
    methods = [k for k, v in gene_sets.items() if v]
    if len(methods) < 2:
        return
    mat = np.array([
        [_jaccard(gene_sets[a], gene_sets[b]) for b in methods]
        for a in methods
    ])
    fig, ax = plt.subplots(figsize=(max(6, len(methods)*0.55), max(5, len(methods)*0.55)))
    sns.heatmap(
        mat, annot=True, fmt=".2f", cmap="YlOrRd",
        xticklabels=methods, yticklabels=methods,
        ax=ax, vmin=0, vmax=1, linewidths=0.4,
        annot_kws={"size": 7},
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    title = f"Gene Set Overlap (Jaccard)"
    if dataset_name:
        title += f" — {dataset_name}"
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    _save(fig, out_dir, f"overlap_heatmap{'_'+dataset_name if dataset_name else ''}.png")


# ── 4. Feature counts ─────────────────────────────────────────────────────────

def plot_feature_counts(results_df: pd.DataFrame, out_dir: str) -> None:
    """Stacked bar: n_features per method across datasets."""
    if "n_features" not in results_df.columns:
        return
    pivot = results_df.pivot(index="method", columns="dataset", values="n_features").fillna(0)
    fig, ax = plt.subplots(figsize=(max(8, len(pivot)*0.7), 4))
    pivot.plot(kind="bar", ax=ax, color=PALETTE[:len(pivot.columns)], alpha=0.85, edgecolor="white")
    ax.set_xlabel("")
    ax.set_ylabel("Features selected", fontsize=11)
    ax.set_title("Number of Features Selected per Method", fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, out_dir, "feature_counts.png")


# ── 5. Multi-metric summary heatmap ──────────────────────────────────────────

def plot_summary_heatmap(results_df: pd.DataFrame, out_dir: str) -> None:
    """Heatmap of all metrics for a bird's-eye view."""
    metric_cols = [c for c in ["ari", "nmi", "silhouette"] if c in results_df.columns]
    if not metric_cols:
        return
    df = results_df.copy()
    df["run"] = df["method"] + " / " + df["dataset"]
    df = df.set_index("run")[metric_cols]
    df = df.dropna(how="all")

    fig, ax = plt.subplots(figsize=(len(metric_cols)*2.2, max(4, len(df)*0.4)))
    sns.heatmap(
        df, annot=True, fmt=".3f", cmap="YlGn",
        vmin=0, vmax=1, linewidths=0.4, ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Selection Benchmark — All Metrics", fontsize=12)
    ax.set_xlabel("")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    _save(fig, out_dir, "summary_heatmap.png")


# ── 6. UMAP plots ─────────────────────────────────────────────────────────────

def plot_umap(
    adata,
    out_dir:  str,
    dataset_name: str = "",
    color:    str = "leiden",
) -> None:
    """Save a UMAP plot coloured by `color` column."""
    import scanpy as sc
    if "X_umap" not in adata.obsm:
        try:
            tmp = adata.copy()
            tmp.X = tmp.layers["log_normalized"]
            sc.tl.pca(tmp, n_comps=40)
            sc.pp.neighbors(tmp, n_pcs=40)
            sc.tl.umap(tmp)
            adata.obsm["X_umap"] = tmp.obsm["X_umap"]
        except Exception as e:
            print(f"  Could not compute UMAP for {dataset_name}: {e}")
            return

    if color not in adata.obs.columns:
        print(f"  Column '{color}' not found — skipping UMAP")
        return

    fname = f"umap_{dataset_name}_{color}.png".replace(" ", "_")
    fig, ax = plt.subplots(figsize=(7, 6))
    sc.pl.umap(adata, color=color, ax=ax, show=False,
               title=f"{dataset_name} — {color}")
    _save(fig, out_dir, fname)
