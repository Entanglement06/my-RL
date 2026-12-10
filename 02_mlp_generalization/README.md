# 02 - Vectorized MLP & Generalization

A two-layer neural network implemented with NumPy matrix operations on a noisy two-moons binary classification dataset, focusing on train/validation splits and overfitting control.

## Architecture

- Input `X` of shape `(N, 2)`, standardized using training-set mean and standard deviation only.
- Hidden layer: `Z1 = X @ W1 + b1`, `A1 = tanh(Z1)` with shape `(N, H)`.
- Output layer: `Z2 = A1 @ W2 + b2`, `P = sigmoid(Z2)` with shape `(N, 1)`.
- Objective: Binary cross-entropy plus L2 regularization `0.5 * reg_lambda * (||W1||^2 + ||W2||^2)`.

## Files

- `data_utils.py` — Two-moons generator, train/val split, and leak-free standardization.
- `mlp_numpy.py` — Vectorized forward pass, loss, analytical backward pass, and parameter updates.
- `solutions/mlp_numpy_ref.py` — Reference implementation that saves decision boundary and loss plots to `output_result.png`.
- `solutions/compare_3_cases_ref.py` — Side-by-side comparison of underfitting (`hidden=1`), regularized fit (`hidden=16, L2=0.003`), and unregularized overfitting (`hidden=64, L2=0`), saved to `compare_3_cases.png`.

## Usage

```powershell
cd 02_mlp_generalization

..\.venv\Scripts\python.exe mlp_numpy.py
..\.venv\Scripts\python.exe solutions\compare_3_cases_ref.py
```

## Observations

From `compare_3_cases_ref.py` (`N=120`, `noise=0.33`):
- `hidden=1`: linear boundary, underfits both train (`89.7%`) and validation (`85.7%`).
- `hidden=16, L2=0.003`: smooth boundary, best validation accuracy (`90.5%`) and lowest validation loss (`0.3069`).
- `hidden=64, L2=0`: memorizes training noise (`100.0%` train accuracy), while validation accuracy drops to `83.3%` and validation loss diverges to `0.8648`.
