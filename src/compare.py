"""Compare model metrics and draw PR-AUC curves for Task 4."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

try:
    import seaborn as sns
except ImportError:  # pragma: no cover - optional styling dependency
    sns = None


RESULT_FILES = [
    Path("results_lr.json"),
    Path("results_rf.json"),
    Path("results_svm.json"),
]
Y_TEST_PATH = Path("y_test.npy")
TABLE_CSV_PATH = Path("comparison_table.csv")
TABLE_PNG_PATH = Path("comparison_table.png")
BAR_PNG_PATH = Path("comparison_bar.png")
PR_AUC_PNG_PATH = Path("pr_auc_curves.png")

METRIC_COLUMNS = [
    "Train Accuracy",
    "Test Accuracy",
    "Precision",
    "Recall",
    "F1-score",
]
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]


def set_plot_style() -> None:
    """Apply a consistent style for all figures."""
    if sns is not None:
        sns.set_theme(style="whitegrid", palette=COLORS)
    else:
        plt.style.use("seaborn-v0_8-whitegrid")


def check_required_files() -> None:
    """Fail early if Task 3 outputs are missing."""
    required_paths = [*RESULT_FILES, Y_TEST_PATH]
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required file(s): " + ", ".join(missing_paths)
        )


def load_results() -> list[dict]:
    """Load evaluation JSON files."""
    results = []
    for path in RESULT_FILES:
        with path.open("r", encoding="utf-8") as f:
            result = json.load(f)
        results.append(result)
    return results


def positive_class_scores(y_prob: list | np.ndarray) -> np.ndarray:
    """Return one score per sample for the positive class."""
    scores = np.asarray(y_prob, dtype=float)
    if scores.ndim == 2:
        if scores.shape[1] < 2:
            raise ValueError("Two-dimensional y_prob must contain class columns.")
        return scores[:, 1]
    if scores.ndim == 1:
        return scores
    raise ValueError(f"Unsupported y_prob shape: {scores.shape}")


def build_comparison_table(results: list[dict]) -> pd.DataFrame:
    """Build a pandas DataFrame with the requested metric columns."""
    rows = []
    for result in results:
        rows.append(
            {
                "Model": result["model_name"],
                "Train Accuracy": result["train_acc"],
                "Test Accuracy": result["test_acc"],
                "Precision": result["precision"],
                "Recall": result["recall"],
                "F1-score": result["f1"],
            }
        )
    return pd.DataFrame(rows)


def save_table_image(df_metrics: pd.DataFrame, save_path: Path = TABLE_PNG_PATH) -> None:
    """Save the comparison table as a PNG image."""
    set_plot_style()

    display_df = df_metrics.copy()
    for column in METRIC_COLUMNS:
        display_df[column] = display_df[column].map(lambda value: f"{value:.4f}")

    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.axis("off")
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.35)

    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#D7DEE8")
        if row == 0:
            cell.set_facecolor("#2F4B7C")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if row % 2 == 0 else "white")

    ax.set_title("Model Metrics Comparison Table", fontsize=14, weight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_bar(df_metrics: pd.DataFrame, save_path: Path = BAR_PNG_PATH) -> None:
    """Draw a grouped bar chart where each metric is a group."""
    set_plot_style()

    plot_df = df_metrics.set_index("Model")[METRIC_COLUMNS].T
    ax = plot_df.plot(kind="bar", figsize=(10, 6), width=0.76, color=COLORS[: len(df_metrics)])
    ax.set_title("Model Metrics Comparison", fontsize=15, weight="bold")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend(title="Model", loc="lower right")
    plt.xticks(rotation=15, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_pr_auc_curves(
    results: list[dict], y_test: np.ndarray, save_path: Path = PR_AUC_PNG_PATH
) -> dict[str, float]:
    """Compute and plot Precision-Recall curves with average precision scores."""
    set_plot_style()

    fig, ax = plt.subplots(figsize=(8, 6))
    pr_auc_scores = {}

    for index, result in enumerate(results):
        model_name = result["model_name"]
        y_score = positive_class_scores(result["y_prob"])
        if len(y_score) != len(y_test):
            raise ValueError(
                f"{model_name} y_prob length {len(y_score)} does not match "
                f"y_test length {len(y_test)}."
            )

        precision, recall, _ = precision_recall_curve(y_test, y_score)
        pr_auc = average_precision_score(y_test, y_score)
        pr_auc_scores[model_name] = float(pr_auc)

        color = COLORS[index % len(COLORS)]
        ax.plot(
            recall,
            precision,
            color=color,
            linewidth=2.2,
            label=f"{model_name} (PR-AUC={pr_auc:.4f})",
        )

    baseline = float(np.mean(y_test == 1))
    ax.axhline(
        baseline,
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        label=f"Baseline ({baseline:.4f})",
    )
    ax.set_title("Precision-Recall Curves", fontsize=15, weight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pr_auc_scores


def main() -> None:
    """Run Task 4 comparison workflow."""
    print("========== Task 4: Model Comparison ==========")
    check_required_files()

    print("\n1. Loading results JSON files and y_test.npy")
    results = load_results()
    y_test = np.load(Y_TEST_PATH)
    print(f"Loaded {len(results)} result files")
    print(f"y_test shape: {y_test.shape}")

    print("\n2. Building comparison table")
    df_metrics = build_comparison_table(results)
    print(df_metrics.to_string(index=False, float_format=lambda value: f"{value:.6f}"))

    print("\n3. Saving comparison table")
    df_metrics.to_csv(TABLE_CSV_PATH, index=False)
    save_table_image(df_metrics, TABLE_PNG_PATH)
    print(f"Saved CSV: {TABLE_CSV_PATH}")
    print(f"Saved table image: {TABLE_PNG_PATH}")

    print("\n4. Drawing metric comparison bar chart")
    plot_metrics_bar(df_metrics, BAR_PNG_PATH)
    print(f"Saved bar chart: {BAR_PNG_PATH}")

    print("\n5. Drawing PR-AUC curves")
    pr_auc_scores = plot_pr_auc_curves(results, y_test, PR_AUC_PNG_PATH)
    for model_name, score in pr_auc_scores.items():
        print(f"{model_name} PR-AUC: {score:.6f}")
    print(f"Saved PR-AUC curves: {PR_AUC_PNG_PATH}")

    print("\n========== Task 4 Done ==========")


if __name__ == "__main__":
    main()
