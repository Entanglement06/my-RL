# 04 - Tabular Workflow & Feature Engineering

End-to-end tabular binary classification workflow on a synthetic customer churn CSV containing missing numeric entries and categorical string columns.

## Pipeline Steps

1. **Preprocessing (`TabularPipeline`)**
   Computes training-fold medians to impute `NaN` values in numeric columns and builds one-hot binary indicators for categorical columns (`contract_type`, `payment_method`), applying the stored statistics at inference time without data leakage.
2. **Feature Engineering**
   Adds two domain ratios prior to fitting:
   - `calls_per_month = support_calls / months_as_customer`
   - `fee_per_gb = monthly_fee / total_gb_used`
3. **5-Fold Cross-Validation & AUC**
   Evaluates out-of-fold accuracy and ROC-AUC across 5 splits before and after adding the engineered features.
4. **Permutation Importance & Error Analysis**
   Measures test-set AUC drop when shuffling each column independently and inspects the top 5 high-confidence misclassifications.

## Files

- `make_dirty_churn.py` — Generates `dirty_churn.csv` (`1500` rows, missing values in `age` and `monthly_fee`, string categories).
- `solutions/tabular_pipeline_ref.py` — Full pipeline, 5-fold CV benchmark, feature importance ranking, and worst-error inspection.
- `tabular_practice.py` — Practice stubs for ratio feature creation and pipeline fitting.

## Usage

```powershell
cd 04_tabular_pipeline

..\.venv\Scripts\python.exe make_dirty_churn.py
..\.venv\Scripts\python.exe solutions\tabular_pipeline_ref.py
```
