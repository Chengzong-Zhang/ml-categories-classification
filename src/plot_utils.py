"""Plotting utilities for model evaluation figures.

This module provides reusable helpers for drawing PR curves, metric
comparison bars, and confusion matrix heatmaps.
"""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

try:
    import seaborn as sns
except ImportError:  # pragma: no cover - fallback for minimal environments
    sns = None


FIG_DPI = 150
COLOR_PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]


def _set_style() -> None:
    """Apply a consistent plotting style."""
    if sns is not None:
        sns.set_theme(style="whitegrid", palette=COLOR_PALETTE)
    else:
        plt.style.use("seaborn-v0_8-whitegrid")


def _save_and_close(save_path: str | Path) -> None:
    """Save the current figure and close it."""
    plt.tight_layout()
    plt.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def _default_confusion_matrix_path(model_name: str) -> str:
    """Build a readable default filename from the model name."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", model_name.strip()).strip("_")
    safe_name = safe_name or "model"
    return f"{safe_name}_confusion_matrix.png"


def plot_pr_curves(models_data, y_true, save_path="pr_auc_curves.png"):
    """Plot Precision-Recall curves for one or more models.

    Parameters
    ----------
    models_data : list of dict
        Each dict must contain ``{"name": str, "y_prob": array-like}``, where
        ``y_prob`` is the predicted probability or score for the positive class.
    y_true : array-like
        Ground-truth binary labels.
    save_path : str, default="pr_auc_curves.png"
        Path where the generated figure will be saved.

    Returns
    -------
    dict
        Mapping from model name to average precision score (PR-AUC).
    """
    _set_style()

    y_true = np.asarray(y_true)
    pr_auc_scores = {}

    plt.figure(figsize=(8, 6))
    for index, model_data in enumerate(models_data):
        name = model_data["name"]
        y_prob = np.asarray(model_data["y_prob"])

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        pr_auc_scores[name] = pr_auc

        color = COLOR_PALETTE[index % len(COLOR_PALETTE)]
        plt.plot(recall, precision, linewidth=2, color=color, label=f"{name} (AUC={pr_auc:.4f})")

    positive_rate = float(np.mean(y_true == 1))
    plt.axhline(
        positive_rate,
        color="#666666",
        linestyle="--",
        linewidth=1,
        label=f"Baseline ({positive_rate:.4f})",
    )
    plt.title("Precision-Recall Curves")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.legend(loc="lower left")
    _save_and_close(save_path)

    return pr_auc_scores


def plot_metrics_bar(df_metrics, save_path="comparison_bar.png"):
    """Plot a grouped bar chart comparing metrics across models.

    Parameters
    ----------
    df_metrics : pandas.DataFrame
        DataFrame whose rows are models and columns are metrics, such as
        Accuracy, Precision, Recall, and F1. If a ``Model`` column exists, it is
        used as the row index before plotting.
    save_path : str, default="comparison_bar.png"
        Path where the generated figure will be saved.

    Returns
    -------
    None
    """
    _set_style()

    metrics = df_metrics.copy()
    if "Model" in metrics.columns:
        metrics = metrics.set_index("Model")

    ax = metrics.plot(
        kind="bar",
        figsize=(9, 6),
        width=0.78,
        color=[COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(metrics.columns))],
    )
    ax.set_title("Model Metrics Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend(title="Metric", loc="lower right")
    plt.xticks(rotation=0)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    _save_and_close(save_path)


def plot_confusion_matrix(y_true, y_pred, model_name, save_path=None):
    """Plot a confusion matrix heatmap for a model.

    Parameters
    ----------
    y_true : array-like
        Ground-truth binary labels.
    y_pred : array-like
        Predicted binary labels.
    model_name : str
        Name of the model shown in the figure title.
    save_path : str or None, default=None
        Path where the generated figure will be saved. When ``None``, the file
        is saved as ``<model_name>_confusion_matrix.png``.

    Returns
    -------
    str
        The path where the figure was saved.
    """
    _set_style()

    if save_path is None:
        save_path = _default_confusion_matrix_path(model_name)

    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(6, 5))
    if sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=True,
            xticklabels=["Normal (0)", "Spam (1)"],
            yticklabels=["Normal (0)", "Spam (1)"],
        )
    else:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar()
        plt.xticks(np.arange(len(labels)), ["Normal (0)", "Spam (1)"])
        plt.yticks(np.arange(len(labels)), ["Normal (0)", "Spam (1)"])
        for row in range(cm.shape[0]):
            for col in range(cm.shape[1]):
                plt.text(col, row, str(cm[row, col]), ha="center", va="center", color="black")

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    _save_and_close(save_path)

    return str(save_path)
