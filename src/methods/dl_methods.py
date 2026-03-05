"""
dl_methods.py
─────────────
Deep learning attribution methods for scRNA-seq feature selection.
Requires: torch, captum

Methods (all use the same MLP backbone + Captum attributors):
  integrated_gradients — IG attribution (Sundararajan et al. 2017)
  deeplift             — DeepLIFT (Shrikumar et al. 2017)
  gradient_shap        — GradientSHAP (Lundberg & Lee 2017)

Each method:
  1. Trains a lightweight MLP classifier on Leiden cluster labels
  2. Computes per-cell attribution scores for n_sample cells
  3. Ranks genes by mean |attribution| and returns top n_features
"""

from __future__ import annotations

import time

import numpy as np
import scanpy as sc
import pandas as pd
from scipy.sparse import issparse


def _dense(X):
    return X.toarray() if issparse(X) else X


# ── Neural network ─────────────────────────────────────────────────────────────

def _build_classifier(n_genes: int, n_classes: int):
    import torch.nn as nn
    class GeneClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_genes, 512), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(512, 256),     nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, n_classes),
            )
        def forward(self, x):
            return self.net(x)
    return GeneClassifier()


def _train(X: np.ndarray, y: np.ndarray, n_epochs: int, device):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    import torch.optim as optim

    y = y.astype(np.int64)
    X_t = torch.FloatTensor(X).to(device)
    y_t = torch.LongTensor(y).to(device)

    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=128, shuffle=True)
    model  = _build_classifier(X.shape[1], len(np.unique(y))).to(device)
    opt    = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(n_epochs):
        for bx, by in loader:
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    return model, X_t


# ── Shared attribution runner ──────────────────────────────────────────────────

def _run_attribution(
    adata:       sc.AnnData,
    method_name: str,
    n_features:  int   = 2000,
    n_epochs:    int   = 20,
    sample_size: int   = 500,
) -> dict:
    start = time.time()
    try:
        import torch
        from captum.attr import IntegratedGradients, DeepLift, GradientShap

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        leiden_labels = adata.obs["leiden"].values
        y = pd.Categorical(leiden_labels).codes.astype(np.int64)
        n_classes = len(np.unique(y))

        if n_classes < 2:
            return dict(selected_genes=[], n_features=0, time=time.time()-start,
                        success=False, error=f"Only {n_classes} class found")

        X = _dense(adata.layers["log_normalized"]).astype(np.float32)
        model, X_tensor = _train(X, y, n_epochs, device)
        model.eval()

        # ── Attributor ────────────────────────────────────────────
        if method_name == "integrated_gradients":
            attributor = IntegratedGradients(model)
            baseline   = torch.zeros_like(X_tensor[:1])
        elif method_name == "deeplift":
            attributor = DeepLift(model)
            baseline   = torch.zeros_like(X_tensor[:1])
        elif method_name == "gradient_shap":
            attributor  = GradientShap(model)
            # Use random subset of data as stochastic baselines
            base_idx    = np.random.choice(X.shape[0], min(50, X.shape[0]), replace=False)
            baseline    = X_tensor[base_idx]
        else:
            raise ValueError(f"Unknown attribution method: {method_name}")

        # ── Attribution over random sample ──────────────────────
        sample_idx  = np.random.choice(X.shape[0], min(sample_size, X.shape[0]), replace=False)
        attrs_list  = []

        for idx in sample_idx:
            inp    = X_tensor[idx:idx+1]
            target = int(y[idx])
            attr   = attributor.attribute(inp, baseline, target=target)
            attrs_list.append(attr.cpu().detach().numpy())

        scores  = np.abs(np.vstack(attrs_list)).mean(axis=0)
        top_idx = np.argsort(scores)[-n_features:][::-1]
        genes   = adata.var_names[top_idx].tolist()

        return dict(selected_genes=genes, n_features=len(genes),
                    time=time.time()-start, success=True, method_type="dl")

    except ImportError:
        return dict(selected_genes=[], n_features=0, time=time.time()-start,
                    success=False, error="torch or captum not installed")
    except Exception as e:
        return dict(selected_genes=[], n_features=0,
                    time=time.time()-start, success=False, error=str(e))


# ── Public method functions ────────────────────────────────────────────────────

def integrated_gradients(adata, n_features: int = 2000, **kw) -> dict:
    return _run_attribution(adata, "integrated_gradients", n_features, **kw)

def deeplift(adata, n_features: int = 2000, **kw) -> dict:
    return _run_attribution(adata, "deeplift", n_features, **kw)

def gradient_shap(adata, n_features: int = 2000, **kw) -> dict:
    return _run_attribution(adata, "gradient_shap", n_features, **kw)
