"""K-fold UCI regression evaluation script for MC Dropout (RMSE & Log-Likelihood)."""

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.mc_dropout import MCDropoutMLP, gaussian_predictive_ll


@dataclass
class FoldMetrics:
    rmse_mean: float
    rmse_std: float
    ll_mean: float
    ll_std: float


def run_kfold_mc_dropout(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 200,
    lr: float = 1e-2,
    dropout_p: float = 0.05,
    lengthscale: float = 1e-2,
    tau: float = 0.15,
    n_passes: int = 100,
    seed: int = 42,
) -> FoldMetrics:
    """Evaluate MC Dropout MLP with exact L2 weight decay from Gal & Ghahramani (2016)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rmses, lls = [], []

    for fold_idx, (tr_idx, te_idx) in enumerate(kf.split(X)):
        torch.manual_seed(seed + fold_idx)
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()

        X_tr = x_scaler.fit_transform(X[tr_idx])
        X_te = x_scaler.transform(X[te_idx])
        y_tr = y_scaler.fit_transform(y[tr_idx].reshape(-1, 1)).ravel()
        y_te_raw = y[te_idx]

        # Weight decay lambda = l^2 (1 - p) / (2 * N * tau)
        n_train = len(X_tr)
        weight_decay = (lengthscale ** 2) * (1.0 - dropout_p) / (2.0 * n_train * tau)

        model = MCDropoutMLP(in_dim=X.shape[1], hidden_dim=50, dropout_p=dropout_p)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()

        x_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
        x_te_t = torch.tensor(X_te, dtype=torch.float32)

        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(x_tr_t, mc_dropout=True), y_tr_t)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            samples_std = np.stack(
                [model(x_te_t, mc_dropout=True).cpu().numpy() for _ in range(n_passes)],
                axis=0,
            )
        # Unscale back to target units
        y_scale = float(y_scaler.scale_[0])
        y_mean = float(y_scaler.mean_[0])
        samples = samples_std * y_scale + y_mean
        pred_mean = samples.mean(axis=0)

        rmse = float(np.sqrt(np.mean((pred_mean - y_te_raw) ** 2)))
        ll = gaussian_predictive_ll(samples, y_te_raw, tau=tau / (y_scale ** 2))
        rmses.append(rmse)
        lls.append(ll)

    return FoldMetrics(
        rmse_mean=float(np.mean(rmses)),
        rmse_std=float(np.std(rmses)),
        ll_mean=float(np.mean(lls)),
        ll_std=float(np.std(lls)),
    )
