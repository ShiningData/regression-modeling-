"""Metrics, residual plots, and comparison tables for regression."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
    mean_squared_log_error,
)


def evaluate_model(model, X, y, dataset_name=""):
    """Compute regression metrics and plot diagnostics.

    Metrics returned: MAE, MSE, RMSE, RMSLE, R², MAPE.
    Plots: Predicted-vs-Actual scatter, Residual plot.

    Parameters
    ----------
    model : fitted sklearn Pipeline / estimator
    X : array-like
    y : array-like
    dataset_name : str
        Label used in titles and print output.

    Returns
    -------
    dict[str, float]
    """
    y_pred = model.predict(X)

    y_pred_clipped = np.maximum(y_pred, 0)
    rmsle = np.sqrt(mean_squared_log_error(y, y_pred_clipped))

    metrics = {
        "mae": mean_absolute_error(y, y_pred),
        "mse": mean_squared_error(y, y_pred),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "rmsle": rmsle,
        "r2": r2_score(y, y_pred),
        "mape": mean_absolute_percentage_error(y, y_pred),
    }

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name}")
    print(f"{'=' * 60}")
    for k, v in metrics.items():
        print(f"  {k:<12s}: {v:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y, y_pred, alpha=0.5, s=20, edgecolors="k", linewidths=0.3)
    lims = [min(y.min(), y_pred.min()), max(y.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title(f"Predicted vs Actual — {dataset_name}")

    residuals = y - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, s=20, edgecolors="k", linewidths=0.3)
    axes[1].axhline(0, color="red", ls="--", lw=1.5)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    axes[1].set_title(f"Residuals — {dataset_name}")

    plt.tight_layout()
    plt.show()

    return metrics


def compare_models(results_dict):
    """Build a comparison DataFrame from a {name: metrics_dict} mapping."""
    return pd.DataFrame(results_dict).T
