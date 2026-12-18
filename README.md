# Freight Load Rate Prediction (Spotter ML Assessment)

End-to-end machine learning pipeline for forecasting freight load rates across 12,000 validation loads (November–December 2025) and generating fixed-route daily forecasts for December 2025.

## Solution Overview

- **Validation Strategy:** Strict chronological holdout (Jan–Aug 2025 train, Sep–Oct 2025 validation) mirroring the 2-month forward forecasting horizon of `validation.csv`.
- **Target Formulation:** Models predict **rate per mile** ($\text{RPM} = \text{posted\_rate} / \text{distance}$) and multiply back by `distance` to stabilize variance across short- and long-haul loads.
- **Model Architecture:** 70% `HistGradientBoostingRegressor` + 30% `ExtraTreesRegressor` ensemble retrained on all 10 months of cleaned development data (Jan–Oct 2025).
- **Key Data-Quality Fixes:**
  - Dropped `quote_signal` (regime-shifting correlation trap that flips sign across months and collapses to noise in validation).
  - Corrected sign-flipped negative weights via `abs()` and imputed missing weights by equipment median.
  - Imputed missing `market_index` values using same-day medians (with global training median fallback).
  - Filtered corrupted training target outliers ($\text{RPM} < \$1.00$ or $\text{RPM} > \$4.00$) from training folds only.
  - Replaced city IDs with 28 continuous spatial, load, market, and cyclical temporal features to generalize to unseen cities in validation.

## Chronological Holdout Results (Sep–Oct 2025)

| Metric | Value |
| :--- | :---: |
| **Clean MAE** | **$68.75** |
| **Clean RMSE** | **$95.08** |
| **Clean MAPE** | **2.89%** |
| **Clean $R^2$** | **0.99522** |
| **Full Validation MAE** *(incl. target outliers)* | **$124.38** |

## Project Structure

```text
spotter/
├── data/
│   ├── train-test.csv
│   ├── validation.csv
│   ├── validation-predictions-template.csv
│   └── december-chart-inputs.csv
├── scorer_results/
│   └── candidate_december.png
├── train_and_predict.py
├── score.py
├── requirements.txt
└── README.md
```

## Setup & Installation

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Train, evaluate, and generate predictions

```bash
python train_and_predict.py \
  --train data/train-test.csv \
  --val data/validation.csv \
  --template data/validation-predictions-template.csv \
  --december-inputs data/december-chart-inputs.csv
```

*(On Windows PowerShell, run this on a single line without backslashes.)*

This will:
1. Evaluate the ensemble on the Sep–Oct 2025 chronological holdout and print metrics.
2. Retrain on all 10 months of cleaned development data.
3. Save `validation_predictions.csv` (12,000 rows) and `december_predictions.csv` (31 rows).

### 2. Validate outputs and generate the December chart

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

This verifies all schema/value constraints and generates `scorer_results/candidate_december.png`.
