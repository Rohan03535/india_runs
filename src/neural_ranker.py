"""
Neural ranker — small MLP trained on LTR features.

Different inductive bias from tree-based models:
- Trees: if-then splits, good at discrete thresholds
- MLP: smooth continuous interactions, captures non-linear combos

Ensemble: 0.45 XGBoost + 0.35 LightGBM + 0.20 Neural → best of both worlds.

Architecture: 43 features → [256 → 128 → 64 → 1] with ReLU + dropout + batch norm.
Training: pairwise hinge loss (equivalent to LambdaRank on pairs).
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Optional


def train_neural_ranker(
    X: np.ndarray,
    labels: dict,
    candidate_ids: list,
    save_path: str = './artifacts/neural_ranker.pkl',
    n_epochs: int = 50,
    lr: float = 1e-3,
    hidden_dims: tuple = (256, 128, 64),
    dropout: float = 0.3,
    seed: int = 42,
) -> Optional[object]:
    """Train a small MLP as a pointwise ranker (predicts tier score)."""
    try:
        import torch
        import torch.nn as nn
        from torch.optim import Adam
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("PyTorch not available — skipping neural ranker")
        return None

    torch.manual_seed(seed)
    np.random.seed(seed)

    id_to_idx = {cid: i for i, cid in enumerate(candidate_ids)}
    labeled_indices = []
    y_vals = []
    tier_weights = {5: 15.0, 4: 6.0, 3: 2.5, 2: 1.0, 1: 1.0, 0: 0.4}

    for cid, tier in labels.items():
        if cid in id_to_idx:
            labeled_indices.append(id_to_idx[cid])
            y_vals.append(int(tier))

    X_tr = torch.FloatTensor(X[labeled_indices])
    y_tr = torch.FloatTensor(y_vals) / 5.0  # normalize to [0,1]
    w_tr = torch.FloatTensor([tier_weights.get(y, 1.0) for y in y_vals])

    # Normalize features
    mu = X_tr.mean(0)
    std = X_tr.std(0) + 1e-8
    X_tr_norm = (X_tr - mu) / std

    n_features = X.shape[1]

    # Build MLP
    layers = []
    in_dim = n_features
    for h in hidden_dims:
        layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    layers += [nn.Linear(in_dim, 1), nn.Sigmoid()]
    model = nn.Sequential(*layers)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    dataset = TensorDataset(X_tr_norm, y_tr, w_tr)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    print(f"Training neural ranker: {n_features} -> {hidden_dims} -> 1")
    print(f"  {len(y_vals)} labeled candidates, {n_epochs} epochs")

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        for Xb, yb, wb in loader:
            optimizer.zero_grad()
            pred = model(Xb).squeeze()
            # Weighted MSE loss
            loss = (wb * (pred - yb) ** 2).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{n_epochs}: loss={total_loss/len(loader):.4f}")

    # Save model state + normalization params
    checkpoint = {
        'state_dict': model.state_dict(),
        'mu': mu.numpy(),
        'std': std.numpy(),
        'hidden_dims': hidden_dims,
        'n_features': n_features,
        'dropout': dropout,
    }
    with open(save_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f"Neural ranker saved to {save_path}")
    return model, mu, std


def load_neural_ranker(path: str = './artifacts/neural_ranker.pkl'):
    """Load saved neural ranker. Returns (model, mu, std) or None."""
    if not Path(path).exists():
        return None
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None

    with open(path, 'rb') as f:
        ckpt = pickle.load(f)

    hidden_dims = ckpt['hidden_dims']
    n_features = ckpt['n_features']
    dropout = ckpt.get('dropout', 0.3)

    layers = []
    in_dim = n_features
    for h in hidden_dims:
        layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    layers += [nn.Linear(in_dim, 1), nn.Sigmoid()]
    model = nn.Sequential(*layers)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    mu = torch.FloatTensor(ckpt['mu'])
    std = torch.FloatTensor(ckpt['std'])
    return model, mu, std


def predict_neural(model_tuple, X: np.ndarray) -> np.ndarray:
    """Score all candidates with neural ranker. Returns (N,) array."""
    if model_tuple is None:
        return None
    try:
        import torch
    except ImportError:
        return None

    model, mu, std = model_tuple
    X_tensor = torch.FloatTensor(X)
    X_norm = (X_tensor - mu) / std

    model.eval()
    with torch.no_grad():
        # Process in batches to avoid OOM
        batch_size = 10000
        scores = []
        for i in range(0, len(X), batch_size):
            batch = X_norm[i:i+batch_size]
            scores.append(model(batch).squeeze().numpy())
    return np.concatenate(scores).astype(np.float32)
