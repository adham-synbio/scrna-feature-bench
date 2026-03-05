"""
run_benchmark.py
────────────────
Run the full scRNA-seq feature selection benchmark.

Usage:
    # Full run
    python scripts/run_benchmark.py --config configs/benchmark.yaml

    # Quick test: one dataset, only fast methods
    python scripts/run_benchmark.py --config configs/benchmark.yaml \
        --datasets pbmc3k \
        --skip_groups dl ml

    # Only specific methods
    python scripts/run_benchmark.py --config configs/benchmark.yaml \
        --methods Seurat_HVG Variance PCA_Loadings

    # Skip evaluation (faster, just collect gene lists)
    python scripts/run_benchmark.py --config configs/benchmark.yaml \
        --no_eval
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.download    import download_datasets
from src.preprocess  import preprocess_all
from src.methods     import get_methods, run_method
from src.evaluate    import evaluate_all
from src.visualize   import (
    plot_method_comparison, plot_timing,
    plot_overlap_heatmap, plot_feature_counts,
    plot_summary_heatmap, plot_umap,
)


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── I/O helpers ───────────────────────────────────────────────────────────────

def save_results(all_results: dict, all_metrics: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)

    # Pickle full objects
    with open(os.path.join(out_dir, "results.pkl"), "wb") as f:
        pickle.dump(all_results, f)
    with open(os.path.join(out_dir, "metrics.pkl"), "wb") as f:
        pickle.dump(all_metrics, f)

    # JSON of selected gene lists
    genes_json: dict = {}
    for dataset, methods in all_results.items():
        genes_json[dataset] = {
            method: res.get("selected_genes", [])
            for method, res in methods.items()
        }
    with open(os.path.join(out_dir, "selected_genes.json"), "w") as f:
        json.dump(genes_json, f, indent=2)

    # Flat CSV: one row per (dataset, method)
    rows = []
    for dataset, methods in all_results.items():
        for method, res in methods.items():
            row = {
                "dataset":    dataset,
                "method":     method,
                "success":    res.get("success", False),
                "n_features": res.get("n_features", 0),
                "time":       round(res.get("time", 0), 2),
                "method_type": res.get("method_type", ""),
            }
            # Add evaluation metrics if available
            if dataset in all_metrics and method in all_metrics[dataset]:
                row.update(all_metrics[dataset][method])
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults table saved → {csv_path}")
    return df


def print_leaderboard(df: pd.DataFrame) -> None:
    metric_cols = [c for c in ["ari", "nmi", "silhouette"] if c in df.columns]
    if not metric_cols:
        print("\nNo evaluation metrics available.")
        return

    print("\n" + "=" * 72)
    print("LEADERBOARD (sorted by ARI)")
    print("=" * 72)
    for dataset in df["dataset"].unique():
        sub = df[df["dataset"] == dataset].copy()
        print(f"\n  Dataset: {dataset.upper()}")
        header = f"  {'Method':<24} {'n_genes':>7} {'time(s)':>8}"
        for m in metric_cols:
            header += f" {m.upper():>10}"
        print(header)
        print("  " + "─" * (len(header)-2))
        sub_sorted = sub.sort_values("ari", ascending=False, na_position="last")
        for _, row in sub_sorted.iterrows():
            line = f"  {row['method']:<24} {int(row['n_features']):>7} {row['time']:>8.1f}"
            for m in metric_cols:
                val = row.get(m, float("nan"))
                line += f" {val:>10.4f}" if not pd.isna(val) else f" {'n/a':>10}"
            print(line)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="scRNA-seq Feature Selection Benchmark")
    parser.add_argument("--config",       type=str, default="configs/benchmark.yaml")
    parser.add_argument("--datasets",     nargs="+", default=None, help="Override datasets")
    parser.add_argument("--methods",      nargs="+", default=None, help="Run only these methods")
    parser.add_argument("--skip_groups",  nargs="+", default=None,
                        help="Skip method groups: scanpy statistical ml dl")
    parser.add_argument("--no_eval",      action="store_true", help="Skip cluster evaluation")
    parser.add_argument("--no_plots",     action="store_true", help="Skip plot generation")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # ── Resolve settings ──────────────────────────────────────────
    dc       = cfg["data"]
    out_dir  = dc["results_dir"]
    data_dir = dc["data_dir"]
    n_feat   = cfg["feature_selection"]["n_features"]
    datasets_to_run = args.datasets or dc["datasets"]

    # Apply skip_groups to config
    if args.skip_groups:
        for group in args.skip_groups:
            cfg["feature_selection"][f"run_{group}"] = False

    all_methods = get_methods(cfg)
    if args.methods:
        all_methods = {k: v for k, v in all_methods.items() if k in args.methods}

    print("=" * 65)
    print("  scRNA-seq Feature Selection Benchmark")
    print(f"  Datasets : {datasets_to_run}")
    print(f"  Methods  : {len(all_methods)}  ({list(all_methods.keys())})")
    print(f"  n_features: {n_feat}")
    print(f"  Output   : {out_dir}")
    print("=" * 65)

    # ── 1. Load / download datasets ───────────────────────────────
    datasets = download_datasets(datasets_to_run, data_dir)
    if not datasets:
        print("No datasets loaded — aborting.")
        return

    # ── 2. Preprocess ─────────────────────────────────────────────
    datasets = preprocess_all(datasets, cfg)

    # ── 3. UMAP plots (before feature selection) ──────────────────
    if not args.no_plots:
        plot_dir = os.path.join(out_dir, "plots")
        for name, adata in datasets.items():
            plot_umap(adata, plot_dir, dataset_name=name)

    # ── 4. Feature selection ──────────────────────────────────────
    all_results: dict = {}
    dl_kw = {
        "n_epochs":    cfg["preprocessing"].get("dl_n_epochs", 20),
        "sample_size": cfg["preprocessing"].get("dl_sample_size", 500),
    }

    for ds_name, adata in datasets.items():
        print(f"\n{'─'*65}")
        print(f"DATASET: {ds_name}  ({adata.n_obs} cells × {adata.n_vars} genes)")
        print(f"{'─'*65}")
        ds_results: dict = {}

        for i, (method_name, (fn, group)) in enumerate(all_methods.items(), 1):
            print(f"  [{i:02d}/{len(all_methods):02d}] {method_name} …", end=" ", flush=True)
            t0 = time.time()
            res = run_method(method_name, adata, n_feat,
                             dl_kwargs=dl_kw if group == "dl" else None)
            elapsed = time.time() - t0

            if res["success"]:
                print(f"✓  {res['n_features']} genes  [{elapsed:.1f}s]")
            else:
                print(f"✗  {res.get('error', '?')}  [{elapsed:.1f}s]")

            ds_results[method_name] = res

        all_results[ds_name] = ds_results

        # Save per-dataset checkpoint
        ckpt_dir = os.path.join(out_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(ckpt_dir, f"{ds_name}_results.pkl"), "wb") as f:
            pickle.dump(ds_results, f)
        print(f"  Checkpoint saved → {ckpt_dir}/{ds_name}_results.pkl")

    # ── 5. Evaluate ───────────────────────────────────────────────
    all_metrics: dict = {}
    if not args.no_eval:
        print("\n" + "=" * 65)
        print("EVALUATION")
        print("=" * 65)
        for ds_name, adata in datasets.items():
            print(f"\n  {ds_name}")
            all_metrics[ds_name] = evaluate_all(adata, all_results[ds_name], cfg)

    # ── 6. Save results ───────────────────────────────────────────
    df = save_results(all_results, all_metrics, out_dir)

    # ── 7. Plots ──────────────────────────────────────────────────
    if not args.no_plots:
        plot_dir = os.path.join(out_dir, "plots")
        print("\nGenerating plots …")

        if not args.no_eval:
            for metric in ["ari", "nmi", "silhouette"]:
                try:
                    plot_method_comparison(df, plot_dir, metric)
                except Exception as e:
                    print(f"  Skipped {metric} plot: {e}")
            try:
                plot_summary_heatmap(df, plot_dir)
            except Exception as e:
                print(f"  Skipped summary heatmap: {e}")

        try:
            plot_timing(df, plot_dir)
            plot_feature_counts(df, plot_dir)
        except Exception as e:
            print(f"  Skipped timing/count plot: {e}")

        for ds_name, ds_results in all_results.items():
            gene_sets = {
                m: r.get("selected_genes", [])
                for m, r in ds_results.items() if r.get("success")
            }
            try:
                plot_overlap_heatmap(gene_sets, plot_dir, ds_name)
            except Exception as e:
                print(f"  Skipped overlap heatmap for {ds_name}: {e}")

    # ── 8. Summary ────────────────────────────────────────────────
    print_leaderboard(df)
    total_ok = df["success"].sum()
    total    = len(df)
    print(f"\nOverall success: {total_ok}/{total} ({100*total_ok/total:.1f}%)")
    print(f"Results in: {os.path.abspath(out_dir)}/")


if __name__ == "__main__":
    main()
