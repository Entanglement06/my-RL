# 03 - Tree Models from Scratch

NumPy implementations of a CART classification tree, a random forest, and a basic gradient boosted decision tree (GBDT) evaluated on tabular customer churn data (`1600` train / `400` validation rows, 5 features).

## Models

1. **CART Decision Tree (`DecisionTreeClassifier`)**
   Greedy axis-aligned splits minimizing weighted Gini impurity `1 - p0^2 - p1^2`. Unconstrained depth (`max_depth=14`) memorizes the training set (`99.7%` train vs. `76.5%` val).
2. **Random Forest (`RandomForestClassifier`)**
   Bootstrap row sampling combined with random feature subsampling at each split (`max_features=3`), averaging predicted probabilities across 25 trees.
3. **Gradient Boosted Trees (`SimpleGBDTClassifier`)**
   Sequential ensemble of shallow regression trees (`max_depth=3`), where each tree fits the current residual `y - pred` scaled by a learning rate (`lr=0.15`).

## Files

- `solutions/tree_ref.py` — Complete implementations, printed depth-2 decision rules, and benchmark comparison across all models.
- `tree_practice.py` — Practice stubs for Gini impurity, forest averaging, and GBDT residual fitting.

## Usage

```powershell
cd 03_tree_models

..\.venv\Scripts\python.exe solutions\tree_ref.py
..\.venv\Scripts\python.exe tree_practice.py
```

## Results

| Model | Train Acc | Val Acc |
| :--- | :---: | :---: |
| Single Tree (`depth=2`) | 80.3% | 79.5% |
| Single Tree (`depth=14`) | 99.7% | 76.5% |
| Single Tree (`depth=5`) | 85.5% | 83.8% |
| Random Forest (`25` trees) | 88.1% | 86.8% |
| Simple GBDT (`40` trees, `depth=3`) | 86.1% | 86.2% |
