"""
download_data.py
────────────────
Download public scRNA-seq / Visium datasets used by the benchmark.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --data_dir data --datasets pbmc3k visium_heart
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.download import download_datasets, _DOWNLOADERS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download scRNA-seq datasets for the benchmark"
    )
    parser.add_argument(
        "--data_dir", type=str, default="data",
        help="Directory to save .h5ad files (default: data/)",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=list(_DOWNLOADERS.keys()),
        help=f"Datasets to download. Available: {list(_DOWNLOADERS.keys())}",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  scRNA-seq Feature Bench — Data Download")
    print("=" * 60)
    print(f"  Output dir : {args.data_dir}")
    print(f"  Datasets   : {args.datasets}")
    print()

    loaded = download_datasets(args.datasets, args.data_dir)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, adata in loaded.items():
        print(f"  {name:<16} {adata.n_obs:>6} cells × {adata.n_vars:>6} genes")
    missing = [n for n in args.datasets if n not in loaded]
    if missing:
        print(f"\n  Could not download: {missing}")
        print("  See instructions in src/download.py for manual download.")

    print(f"\nData saved to: {os.path.abspath(args.data_dir)}/")


if __name__ == "__main__":
    main()
