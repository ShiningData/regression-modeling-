# End-to-End Regression Modeling — Boston Housing Prices

A hands-on workshop repository that walks you through every stage of a regression project: from raw data to a production-ready model you can score single records or entire datasets with.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Prerequisites](#prerequisites)
3. [Environment Setup](#environment-setup)
4. [Understanding the Data](#understanding-the-data)
5. [Pipeline Overview](#pipeline-overview)
6. [Option A — Interactive Notebook](#option-a--interactive-notebook)
7. [Option B — Command-Line Training](#option-b--command-line-training)
8. [Running Inference](#running-inference)
9. [Source Modules Reference](#source-modules-reference)
10. [Key Concepts Covered](#key-concepts-covered)

---

## Project Structure

```
regression-modeling/
├── data/
│   ├── raw/                 # Original boston_housing.csv (input)
│   └── processed/           # Scored predictions (output)
├── notebooks/
│   └── boston_regression_pipeline.ipynb   # Step-by-step walkthrough
├── models/
│   └── best_model.joblib    # Saved pipeline (after training)
├── src/
│   ├── main.py              # End-to-end training script
│   ├── inference.py         # Single-record & batch prediction CLI
│   ├── ingestion.py         # Repeatable CSV loading
│   ├── validation.py        # Data-quality checks
│   ├── preprocessing.py     # ColumnTransformer builder
│   ├── features.py          # Splitting & feature-name helpers
│   ├── train.py             # Baseline, model zoo, hyperparameter tuning
│   └── evaluate.py          # Metrics, residual plots, comparison tables
├── requirements.txt
└── README.md
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10.x |
| Conda (Anaconda / Miniconda) | any recent version |
| Git | any recent version |

---

## Environment Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd regression-modeling
```

### 2. Create the conda environment

```bash
conda create -n housing python=3.10.16 -y
conda activate housing
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Register the Jupyter kernel (for notebook use)

```bash
python -m ipykernel install --user --name housing --display-name "Python 3.10 (housing)"
```

You are now ready to run either the notebook or the CLI.

---

## Understanding the Data

The dataset (`data/raw/boston_housing.csv`) contains **506 records** of housing in Boston suburbs with the following features:

| Column | Type | Description |
|--------|------|-------------|
| crim | numeric | Per capita crime rate by town |
| zn | numeric | Proportion of residential land zoned for lots over 25,000 sq.ft. |
| indus | numeric | Proportion of non-retail business acres per town |
| chas | binary | Charles River dummy variable (1 if tract bounds river; 0 otherwise) |
| nox | numeric | Nitric oxides concentration (parts per 10 million) |
| rm | numeric | Average number of rooms per dwelling |
| age | numeric | Proportion of owner-occupied units built prior to 1940 |
| dis | numeric | Weighted distances to five Boston employment centres |
| rad | numeric | Index of accessibility to radial highways |
| tax | numeric | Full-value property-tax rate per $10,000 |
| ptratio | numeric | Pupil-teacher ratio by town |
| b | numeric | 1000(Bk − 0.63)² — proportion index |
| lstat | numeric | Percentage lower-status population |
| **medv** | **target** | **Median value of owner-occupied homes in $1,000s** |

---

## Pipeline Overview

The full pipeline runs through these stages:

```
 ┌─────────┐    ┌────────────┐    ┌────────────────┐    ┌──────────┐
 │ Ingest  │───▶│  Validate  │───▶│  Preprocess &  │───▶│  Split   │
 │  CSV    │    │  quality   │    │  feature eng.  │    │ 60/20/20 │
 └─────────┘    └────────────┘    └────────────────┘    └────┬─────┘
                                                             │
     ┌───────────────────────────────────────────────────────┘
     ▼
 ┌──────────┐    ┌────────────┐    ┌──────────┐    ┌──────────┐
 │ Baseline │───▶│ Regular-   │───▶│ Model Zoo│───▶│   Tune   │
 │ LinReg   │    │ ization Lab│    │ RF/GB/XGB│    │ best one │
 └──────────┘    └────────────┘    └──────────┘    └────┬─────┘
                                                        │
     ┌──────────────────────────────────────────────────┘
     ▼
 ┌──────────┐    ┌───────────────┐    ┌─────────────────────┐
 │ Evaluate │───▶│ Save pipeline │───▶│ Inference (single / │
 │ on Test  │    │ to .joblib    │    │ batch prediction)   │
 └──────────┘    └───────────────┘    └─────────────────────┘
```

---

## Option A — Interactive Notebook

Best for learning. Each section has markdown notes explaining **what** is done and **why**.

```bash
conda activate housing
jupyter notebook notebooks/boston_regression_pipeline.ipynb
```

Select the **Python 3.10 (housing)** kernel when prompted.

The notebook covers 12 sections:

| # | Section | What You'll Learn |
|----|-------------------------------|---------------------------------------------------------------------|
| 1 | Project Setup | Folder layout, imports, environment check |
| 2 | Ingestion & Validation | Repeatable loading & data-quality gates |
| 3 | EDA | Target distribution, feature correlations, outlier analysis |
| 4 | Preprocessing Pipeline | ColumnTransformer — imputation, scaling |
| 5 | Train / Val / Test Split | 60/20/20 stratified split — why three sets matter |
| 6 | Baseline & Metrics | Linear Regression + choosing RMSE as primary metric |
| 7 | Regularization Lab | Ridge vs Lasso vs ElasticNet — alpha sweeps, feature selection |
| 8 | PCA Mini-Lab | Explained variance, PCA vs non-PCA trade-off |
| 9 | Model Zoo | Random Forest, Gradient Boosting, XGBoost |
| 10 | Hyperparameter Tuning | RandomizedSearchCV on validation (never on test) |
| 11 | Evaluation & Interpretability | Test-set metrics, feature importance (gain-based), residual analysis |
| 12 | Save & Predict | best_model.joblib + single-record & batch prediction |

---

## Option B — Command-Line Training

Run the full pipeline as a single script — same steps as the notebook but automated.

```bash
conda activate housing

# Default (uses data/raw/boston_housing.csv, 20 tuning iterations):
python src/main.py

# Custom options:
python src/main.py --data data/raw/boston_housing.csv --n-iter 30

# Quick run (skip hyperparameter tuning):
python src/main.py --skip-tuning
```

**What it does:**

1. Loads and validates `data/raw/boston_housing.csv`
2. Splits data 60/20/20 (stratified by binned target)
3. Trains a Linear Regression baseline
4. Trains Ridge, Lasso, and ElasticNet models
5. Trains Random Forest, Gradient Boosting, and XGBoost
6. Tunes the best model with `RandomizedSearchCV`
7. Prints a validation comparison table
8. Evaluates the final model on the held-out test set
9. Saves the pipeline to `models/best_model.joblib`

---

## Running Inference

After training, use `inference.py` to make predictions.

### Single-Record Prediction

Predict the median home value for one suburb by passing feature values:

```bash
python src/inference.py single \
    --crim 0.06 \
    --zn 0 \
    --indus 5.0 \
    --chas 0 \
    --nox 0.45 \
    --rm 6.5 \
    --age 60 \
    --dis 4.5 \
    --rad 4 \
    --tax 300 \
    --ptratio 16.0 \
    --b 390.0 \
    --lstat 8.0
```

Output:

```
Model loaded <- models/best_model.joblib

  Predicted median value : $25,340
  (raw MEDV units)       : 25.34
```

### Batch Dataset Prediction

Score every row in a CSV and save results:

```bash
python src/inference.py batch \
    --input data/raw/boston_housing.csv \
    --output data/processed/predictions.csv
```

The output CSV will contain all original columns plus:

- `predicted_price` — model's predicted median home value (in $1,000s)

### Using Inference in Python

```python
from inference import load_model, predict_one, predict_dataset

model = load_model("models/best_model.joblib")

# Single record
result = predict_one(
    {"crim": 0.06, "zn": 0.0, "indus": 5.0, "chas": 0, "nox": 0.45,
     "rm": 6.5, "age": 60.0, "dis": 4.5, "rad": 4, "tax": 300.0,
     "ptratio": 16.0, "b": 390.0, "lstat": 8.0},
    model=model,
)
print(result)
# {'predicted_price': 25.34}

# Batch dataset
df_scored = predict_dataset(
    "data/raw/boston_housing.csv", model=model,
    output_path="data/processed/predictions.csv",
)
```

---

## Source Modules Reference

Each module in `src/` encapsulates one responsibility:

| Module | Key Functions | Purpose |
|--------|---------------|---------|
| ingestion.py | `load_data(path)` | Read CSV, normalize columns, drop IDs |
| validation.py | `validate_data(df)` | Check columns, target integrity, missing rates, duplicates, ranges |
| preprocessing.py | `build_preprocessor(num, cat)`, `get_feature_lists(df)` | Build ColumnTransformer (impute + scale) |
| features.py | `split_data(df)`, `get_feature_names_from_pipeline(pipe)` | Stratified 3-way split, post-transform feature names |
| train.py | `train_baseline()`, `train_ridge()`, `train_lasso()`, `train_model_zoo()`, `tune_xgboost()` | Train LinReg, Ridge, Lasso, ElasticNet, RF, GBM, XGBoost; hyperparameter search |
| evaluate.py | `evaluate_model()`, `compare_models()` | Metrics report, predicted-vs-actual plot, residual plot, comparison table |
| inference.py | `predict_one()`, `predict_dataset()`, `save_model()`, `load_model()` | Persist model, single & batch prediction |
| main.py | `main()` | Orchestrate the full training pipeline end-to-end |

---

## Key Concepts Covered

- **Regression metrics** — why R² alone isn't enough, and when to prefer RMSE vs MAE
- **Regularization** — Ridge (L2) shrinks coefficients, Lasso (L1) zeros them out, ElasticNet combines both
- **Feature selection** — Lasso automatically identifies and drops irrelevant features
- **Multicollinearity** — why correlated features destabilize linear models and how regularization/PCA help
- **PCA** — dimensionality reduction trade-off: performance vs interpretability
- **Ensemble methods** — bagging (Random Forest) vs boosting (Gradient Boosting, XGBoost)
- **Hyperparameter tuning** — `RandomizedSearchCV` on training CV folds, never on the test set
- **Residual analysis** — checking for patterns, heteroscedasticity, normality of errors
- **Feature importance** — gain-based importance from tree models; importance ≠ causality
- **Pipeline discipline** — `ColumnTransformer` inside `Pipeline` ensures identical transforms in training and inference
