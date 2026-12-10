"""Quick CPU verification of MC Dropout epistemic uncertainty and K-fold regression."""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

from src.mc_dropout import MCDropoutMLP, MCDropoutLeNet, mc_predict_regression, mc_predict_classification
from src.uci_benchmark import run_kfold_mc_dropout


def demo_1d_ood_uncertainty() -> None:
    """Verify epistemic variance expands outside the training support."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x_train = rng.uniform(-3.0, 3.0, size=(240, 1)).astype(np.float32)
    y_train = (np.sin(x_train[:, 0]) + rng.normal(0.0, 0.12, size=240)).astype(np.float32)

    model = MCDropoutMLP(in_dim=1, hidden_dim=128, dropout_p=0.15)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    model.train()
    for _ in range(700):
        opt.zero_grad()
        loss = loss_fn(model(xt, mc_dropout=True), yt)
        loss.backward()
        opt.step()

    x_grid = np.linspace(-6.0, 6.0, 240, dtype=np.float32).reshape(-1, 1)
    mean, ep_var, _ = mc_predict_regression(model, torch.from_numpy(x_grid), n_passes=100, tau=10.0)
    ep_std = np.sqrt(ep_var)

    in_dist = np.abs(x_grid[:, 0]) <= 2.5
    ood = np.abs(x_grid[:, 0]) >= 4.0
    print(f"[1/3] 1D OOD epistemic std -> in-dist: {ep_std[in_dist].mean():.4f}, OOD: {ep_std[ood].mean():.4f}")

    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.scatter(x_train[:, 0], y_train, s=10, alpha=0.45, label="Train points")
    ax.plot(x_grid[:, 0], mean, color="#1f77b4", lw=2, label="MC mean (T=100)")
    ax.fill_between(x_grid[:, 0], mean - 2 * ep_std, mean + 2 * ep_std, alpha=0.25, label="±2 epistemic std")
    ax.set_title("MC Dropout Epistemic Uncertainty (In-Distribution vs OOD)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/mc_dropout_1d_uncertainty.png")
    plt.close(fig)


def demo_lenet_rotation_sanity() -> None:
    """Check MCDropoutLeNet forward shape and stochastic entropy over 100 passes."""
    torch.manual_seed(0)
    net = MCDropoutLeNet(dropout_p=0.5)
    dummy_batch = torch.randn(4, 1, 28, 28)
    logits, probs, entropy = mc_predict_classification(net, dummy_batch, n_passes=100)
    print(f"[2/3] MCDropoutLeNet T=100 passes -> logits {logits.shape}, mean predictive entropy: {entropy.mean():.3f} nats")


def demo_regression_benchmark() -> None:
    """Run 5-fold MC Dropout regression benchmark on sklearn Diabetes dataset."""
    X, y = load_diabetes(return_X_y=True)
    res = run_kfold_mc_dropout(X, y, n_splits=5, epochs=180, dropout_p=0.05, tau=0.2, n_passes=100)
    print(f"[3/3] 5-fold Diabetes benchmark -> RMSE: {res.rmse_mean:.2f} ± {res.rmse_std:.2f}, LL: {res.ll_mean:.2f} ± {res.ll_std:.2f}")


if __name__ == "__main__":
    demo_1d_ood_uncertainty()
    demo_lenet_rotation_sanity()
    demo_regression_benchmark()
