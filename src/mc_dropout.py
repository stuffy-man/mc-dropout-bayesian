"""Monte Carlo Dropout modules and predictive uncertainty estimators (Gal & Ghahramani, 2016)."""

from typing import Tuple
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropoutMLP(nn.Module):
    """Single- or two-hidden-layer MLP with dropout before every weight layer."""

    def __init__(self, in_dim: int, hidden_dim: int = 50, dropout_p: float = 0.05):
        super().__init__()
        self.dropout_p = dropout_p
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        use_drop = self.training or mc_dropout
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=self.dropout_p, training=use_drop)
        h = F.relu(self.fc2(h))
        h = F.dropout(h, p=self.dropout_p, training=use_drop)
        return self.fc3(h).squeeze(-1)


class MCDropoutLeNet(nn.Module):
    """LeNet-5 architecture with test-time MC Dropout for MNIST uncertainty."""

    def __init__(self, dropout_p: float = 0.5, num_classes: int = 10):
        super().__init__()
        self.dropout_p = dropout_p
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
        self.fc1 = nn.Linear(50 * 4 * 4, 500)
        self.fc2 = nn.Linear(500, num_classes)

    def forward(self, x: torch.Tensor, mc_dropout: bool = False) -> torch.Tensor:
        use_drop = self.training or mc_dropout
        h = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        h = h.view(h.size(0), -1)
        h = F.dropout(F.relu(self.fc1(h)), p=self.dropout_p, training=use_drop)
        return self.fc2(h)


@torch.no_grad()
def mc_predict_regression(
    model: nn.Module,
    x: torch.Tensor,
    n_passes: int = 100,
    tau: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run T stochastic forward passes to estimate predictive mean and variance.

    Under Gal & Ghahramani (2016) Eq. (3)-(4):
      E[y* | x*]  ~ (1/T) sum_t y_hat_t
      Var[y* | x*] ~ tau^{-1} + (1/T) sum_t (y_hat_t - mean)^2
    """
    model.eval()
    preds = []
    for _ in range(n_passes):
        preds.append(model(x, mc_dropout=True).cpu().numpy())
    samples = np.stack(preds, axis=0)  # (T, N)
    mean = samples.mean(axis=0)
    epistemic_var = samples.var(axis=0)
    total_var = epistemic_var + (1.0 / tau)
    return mean, epistemic_var, total_var


def gaussian_predictive_ll(
    samples: np.ndarray,
    y_true: np.ndarray,
    tau: float,
) -> float:
    """Compute Monte Carlo Gaussian predictive log-likelihood (log-sum-exp over T passes)."""
    # samples: (T, N), y_true: (N,)
    t_count = samples.shape[0]
    sq_err = (y_true[None, :] - samples) ** 2
    log_terms = -0.5 * tau * sq_err - 0.5 * math.log(2.0 * math.pi / tau)
    max_term = log_terms.max(axis=0, keepdims=True)
    lse = max_term.squeeze(0) + np.log(np.exp(log_terms - max_term).mean(axis=0))
    return float(lse.mean())


@torch.no_grad()
def mc_predict_classification(
    model: nn.Module,
    x: torch.Tensor,
    n_passes: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return stacked logits (T, N, C), softmax probs (T, N, C), and predictive entropy (N,)."""
    model.eval()
    logits_list = []
    probs_list = []
    for _ in range(n_passes):
        logits = model(x, mc_dropout=True)
        logits_list.append(logits.cpu().numpy())
        probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
    logits_arr = np.stack(logits_list, axis=0)
    probs_arr = np.stack(probs_list, axis=0)
    mean_probs = probs_arr.mean(axis=0)
    entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-12), axis=-1)
    return logits_arr, probs_arr, entropy
