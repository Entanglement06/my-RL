# Machine Learning Notes & Implementations

Personal repository for implementing core machine learning algorithms from scratch and working through practical pipelines.

## Structure

- `Numpy Studying/` — Linear and logistic regression in NumPy.
- `Neural Network Studying/` — Introductory binary classification and regression scripts in PyTorch.
- `01_mini_autograd/` — Scalar automatic differentiation engine (`Value`) and a small MLP trained on XOR, written in plain Python.
- `02_mlp_generalization/` — Vectorized two-layer MLP in NumPy with binary cross-entropy, L2 weight decay, and decision-boundary plots comparing underfitting vs. overfitting.
- `03_tree_models/` — CART decision tree, random forest, and gradient boosted trees implemented from scratch in NumPy on a customer churn dataset.
- `04_tabular_pipeline/` — End-to-end tabular workflow covering missing-value imputation, one-hot encoding, ratio feature engineering, 5-fold cross-validation, permutation importance, and error analysis.

## Setup

All scripts run with Python 3.12 using `numpy`, `matplotlib`, and `torch` inside the local `.venv` environment.
