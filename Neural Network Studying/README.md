# PyTorch Introductory Exercises

Two self-contained tabular neural network scripts in PyTorch that generate their own CSV splits on first run.

## Usage

```powershell
cd "Neural Network Studying"

..\.venv\Scripts\python.exe 01_customer_churn_classification.py
..\.venv\Scripts\python.exe 02_house_price_regression.py
```

## Scripts

- `01_customer_churn_classification.py` — Binary classification on `data/churn/` (`1600` train / `400` val / `500` test) using `BCEWithLogitsLoss` and accuracy tracking.
- `02_house_price_regression.py` — Continuous target regression on `data/housing/` (`1800` train / `400` val / `500` test) using `MSELoss` and MAE evaluation.
