# Dropout as a Bayesian Approximation (MC Dropout Reproduction)

PyTorch reproduction of **Gal & Ghahramani (ICML 2016)** — *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning* — completed for the **AI360 (Yandex Education)** research seminar at ITMO University.

Standard neural networks return point estimates that can remain overconfident on out-of-distribution inputs. Keeping dropout enabled at test time and running $T$ stochastic forward passes approximates variational inference in a deep Gaussian process, exposing epistemic uncertainty without modifying the training objective beyond $L_2$ weight decay.

## Experimental Results (AI360 Poster)

### 1. UCI Regression Benchmarks (RMSE & Predictive Log-Likelihood)

Evaluated across 7 standard UCI regression datasets using Monte Carlo Dropout predictive mean and Gaussian log-likelihood:

| Dataset | Test RMSE | Test Log-Likelihood (LL) |
| --- | --- | --- |
| Boston Housing | `3.63 ± 0.22` | `-2.88 ± 0.05` |
| Concrete Strength | `6.57 ± 0.25` | `-3.32 ± 0.04` |
| Energy Efficiency | `1.88 ± 0.10` | `-2.01 ± 0.01` |
| Kin8nm | `0.13 ± 0.00` | `0.62 ± 0.02` |
| Protein Structure | `5.13 ± 0.04` | `-3.39 ± 0.01` |
| Wine Quality Red | `0.78 ± 0.02` | `-1.13 ± 0.02` |
| Yacht Hydrodynamics | `1.24 ± 0.12` | `-1.99 ± 0.09` |

### 2. MNIST Rotation Uncertainty (LeNet-5, $T = 100$ Stochastic Passes)

Rotating an MNIST digit `"1"` continuously across intermediate angles pushes the input away from the training manifold. For the trained LeNet-5 with MC Dropout, the softmax scatter widens sharply during the ambiguous transition between Class 1 and Class 7 (high epistemic uncertainty), whereas a deterministic point pass would silently flip classes.

| Trained LeNet-5 (`T = 100` MC passes) | Untrained LeNet-5 baseline (`T = 100` MC passes) |
| --- | --- |
| ![Trained LeNet rotation](assets/mnist_rotation_trained.jpg) | ![Untrained LeNet rotation](assets/mnist_rotation_untrained.jpg) |

## Practical Limitations Observed

- **Inference latency:** reliable uncertainty estimates require `50–100` stochastic forward passes per input, multiplying serving cost on real-time workloads.
- **Calibration sensitivity:** predictive variance depends heavily on the dropout rate $p$ and prior precision $\tau$, requiring validation-set tuning for well-calibrated intervals.

## Repository Structure

```text
src/
  mc_dropout.py     # MCDropoutMLP, MCDropoutLeNet, MC regression & classification estimators
  uci_benchmark.py  # K-fold RMSE and Gaussian predictive log-likelihood evaluator
assets/             # MNIST rotation scatter plots from the AI360 poster
run_demo.py         # CPU verification: 1D OOD uncertainty, LeNet entropy, 5-fold regression
```

## Quick Start

```bash
pip install -r requirements.txt
python run_demo.py
```

## Attribution

Completed at **AI360 (ITMO University / Yandex Education)** by Denis Naumov, Ruslan Shoranov, and Mikhail Tuzov. Mentor: Daniil Novikov.
