"""Orchestrate the full Boston Housing regression pipeline end-to-end.

Usage
-----
    python src/main.py                           # defaults
    python src/main.py --data data/raw/boston_housing.csv --n-iter 30
    python src/main.py --skip-tuning             # quick run
"""

import argparse
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion import load_data
from validation import validate_data
from preprocessing import get_feature_lists, build_preprocessor
from features import split_data
from train import (
    train_baseline, train_ridge, train_lasso, train_elasticnet,
    train_model_zoo, tune_xgboost,
)
from evaluate import evaluate_model, compare_models
from inference import save_model


def main():
    parser = argparse.ArgumentParser(description="Boston Housing Regression Pipeline")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data" / "raw" / "boston_housing.csv"),
    )
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--skip-tuning", action="store_true")
    args = parser.parse_args()

    # ------------------------------------------------------------------ 1
    print("\n=== 1. Data Ingestion ===")
    df = load_data(args.data)
    print(f"Shape: {df.shape}")

    # ------------------------------------------------------------------ 2
    print("\n=== 2. Data Validation ===")
    validate_data(df)

    # ------------------------------------------------------------------ 3
    num_features, cat_features = get_feature_lists(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"\nTrain: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")

    # ------------------------------------------------------------------ 4
    print("\n=== 3. Baseline — Linear Regression ===")
    baseline = train_baseline(X_train, y_train, num_features, cat_features)
    baseline_m = evaluate_model(baseline, X_val, y_val, "Baseline LinReg – Val")

    # ------------------------------------------------------------------ 5
    print("\n=== 4. Ridge Regression ===")
    ridge = train_ridge(X_train, y_train, num_features, cat_features)
    ridge_m = evaluate_model(ridge, X_val, y_val, "Ridge – Val")

    print("\n=== 5. Lasso Regression ===")
    lasso = train_lasso(X_train, y_train, num_features, cat_features)
    lasso_m = evaluate_model(lasso, X_val, y_val, "Lasso – Val")

    print("\n=== 6. ElasticNet Regression ===")
    enet = train_elasticnet(X_train, y_train, num_features, cat_features)
    enet_m = evaluate_model(enet, X_val, y_val, "ElasticNet – Val")

    # ------------------------------------------------------------------ 6
    print("\n=== 7. Model Zoo ===")
    zoo = train_model_zoo(X_train, y_train, num_features, cat_features)
    zoo_results = {}
    for name, pipe in zoo.items():
        zoo_results[name] = evaluate_model(pipe, X_val, y_val, f"{name} – Val")

    # ------------------------------------------------------------------ 7
    if not args.skip_tuning:
        print("\n=== 8. Hyperparameter Tuning (XGBoost) ===")
        search = tune_xgboost(
            X_train, y_train, num_features, cat_features, n_iter=args.n_iter,
        )
        best_model = search.best_estimator_
        print(f"Best CV RMSE: {-search.best_score_:.4f}")
        print(f"Best params : {search.best_params_}")
    else:
        best_model = zoo["XGBoost"]

    # ------------------------------------------------------------------ 8
    print("\n=== 9. Validation Comparison ===")
    all_results = {
        "Baseline": baseline_m, "Ridge": ridge_m,
        "Lasso": lasso_m, "ElasticNet": enet_m, **zoo_results,
    }
    tuned_m = evaluate_model(best_model, X_val, y_val, "Tuned XGBoost – Val")
    all_results["Tuned XGBoost"] = tuned_m
    print(compare_models(all_results).round(4).to_string())

    # ------------------------------------------------------------------ 9
    print("\n=== 10. Final Test-Set Evaluation ===")
    evaluate_model(best_model, X_test, y_test, "FINAL — Tuned XGBoost – Test")

    # ------------------------------------------------------------------ 10
    model_path = PROJECT_ROOT / "models" / "best_model.joblib"
    save_model(best_model, model_path)
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
