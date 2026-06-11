import random

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


RANDOM_STATE = 42
DATA_PATH = "spambase.data"
LABEL_DIST_FIG = "eda_label_dist.png"
FEATURE_BOXPLOT_FIG = "eda_feature_boxplot.png"


def load_dataset(path: str) -> pd.DataFrame:
    """Load the spambase CSV file and assign column names."""
    feature_columns = [f"feature_{i}" for i in range(57)]
    columns = feature_columns + ["label"]
    return pd.read_csv(path, header=None, names=columns)


def print_basic_info(df: pd.DataFrame) -> None:
    print("\n========== 1. 数据集基本信息 ==========")
    sample_count = df.shape[0]
    feature_count = df.shape[1] - 1
    print(f"样本总数: {sample_count}")
    print(f"特征数: {feature_count}")

    print("\n缺失值统计:")
    missing_counts = df.isnull().sum()
    print(missing_counts)
    print(f"\n缺失值总数: {missing_counts.sum()}")


def print_label_distribution(df: pd.DataFrame) -> None:
    print("\n========== 2. 标签分布 ==========")
    label_counts = df["label"].value_counts().sort_index()
    label_ratios = df["label"].value_counts(normalize=True).sort_index()

    label_summary = pd.DataFrame(
        {
            "count": label_counts,
            "ratio": label_ratios,
        }
    )
    print(label_summary)

    min_ratio = label_ratios.min()
    max_ratio = label_ratios.max()
    imbalance_ratio = max_ratio / min_ratio if min_ratio > 0 else float("inf")

    print("\n类别不平衡判断:")
    if imbalance_ratio >= 2:
        print(f"存在类别不平衡，最大类与最小类比例约为 {imbalance_ratio:.2f}:1")
    else:
        print(f"未发现明显类别不平衡，最大类与最小类比例约为 {imbalance_ratio:.2f}:1")


def print_feature_summary(df: pd.DataFrame) -> None:
    print("\n========== 3. 特征统计摘要 ==========")
    feature_columns = [f"feature_{i}" for i in range(57)]
    print(df[feature_columns].describe())


def plot_label_distribution(df: pd.DataFrame, output_path: str) -> None:
    print("\n========== 4. 绘制标签分布柱状图 ==========")
    label_counts = df["label"].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    bars = plt.bar(
        ["Normal (0)", "Spam (1)"],
        [label_counts.get(0, 0), label_counts.get(1, 0)],
        color=["#4C78A8", "#F58518"],
    )
    plt.title("Label Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{int(height)}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"已保存: {output_path}")


def plot_feature_boxplot(df: pd.DataFrame, output_path: str) -> None:
    print("\n========== 5. 绘制前10个特征箱线图 ==========")
    feature_columns = [f"feature_{i}" for i in range(10)]

    plt.figure(figsize=(12, 6))
    df[feature_columns].boxplot(rot=45)
    plt.title("Boxplot of First 10 Features")
    plt.xlabel("Feature")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"已保存: {output_path}")


def main() -> None:
    random.seed(RANDOM_STATE)

    print("========== Spambase EDA 开始 ==========")
    print(f"使用 random_state={RANDOM_STATE}")
    print(f"正在加载数据文件: {DATA_PATH}")

    df = load_dataset(DATA_PATH)
    print("数据加载完成，并已为列命名: feature_0 到 feature_56, label")

    print_basic_info(df)
    print_label_distribution(df)
    print_feature_summary(df)
    plot_label_distribution(df, LABEL_DIST_FIG)
    plot_feature_boxplot(df, FEATURE_BOXPLOT_FIG)

    print("\n========== Spambase EDA 完成 ==========")


if __name__ == "__main__":
    main()
