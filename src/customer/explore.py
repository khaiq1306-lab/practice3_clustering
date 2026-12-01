"""EDA cho dữ liệu khách hàng: thống kê, outlier theo IQR, biểu đồ phân phối/scatter/tương quan."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.customer.data_loader import FEATURE_COLS


def summarize(df: pd.DataFrame) -> dict:
    """Tóm tắt dữ liệu: shape, dtype, missing theo cột, số dòng trùng, describe của feature."""
    return {
        "shape": tuple(df.shape),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {c: int(v) for c, v in df.isna().sum().items()},
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df[FEATURE_COLS].describe().to_dict(),
    }


def detect_outliers_iqr(df: pd.DataFrame, cols: list[str] = FEATURE_COLS) -> pd.DataFrame:
    """Đếm outlier theo quy tắc IQR (1.5*IQR) cho từng cột, trả DataFrame
    gồm cột, số outlier, ngưỡng dưới/trên."""
    rows = []
    for c in cols:
        q1 = float(df[c].quantile(0.25))
        q3 = float(df[c].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = int(((df[c] < lower) | (df[c] > upper)).sum())
        rows.append(
            {"column": c, "n_outliers": n_out, "lower_bound": lower, "upper_bound": upper, "iqr": iqr}
        )
    return pd.DataFrame(rows)


def _save(fig, out_dir: str, name: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, out_dir: str) -> None:
    """Histogram (KHÔNG bật KDE vì KDE của seaborn cần thư viện tính mật độ bị cấm)
    và boxplot cho 3 feature, kèm countplot của gender."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, c in enumerate(FEATURE_COLS):
        sns.histplot(df[c], bins=20, kde=False, ax=axes[0, i])
        axes[0, i].set_title(f"Histogram - {c}")
        sns.boxplot(y=df[c], ax=axes[1, i])
        axes[1, i].set_title(f"Boxplot - {c}")
    fig.tight_layout()
    _save(fig, out_dir, "distributions.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x="gender", ax=ax)
    ax.set_title("Phân bố giới tính")
    _save(fig, out_dir, "gender_count.png")


def plot_scatter_pairs(df: pd.DataFrame, out_dir: str) -> None:
    """Pairplot 3 feature (diag_kind='hist', hue=gender) và 3 scatter theo cặp."""
    g = sns.pairplot(df, vars=FEATURE_COLS, hue="gender", diag_kind="hist", height=2.5)
    g.fig.suptitle("Pairplot các feature", y=1.02)
    os.makedirs(out_dir, exist_ok=True)
    g.fig.savefig(os.path.join(out_dir, "pairplot.png"), dpi=150, bbox_inches="tight")
    plt.close(g.fig)

    pairs = [("age", "annual_income"), ("age", "spending_score"), ("annual_income", "spending_score")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (x, y) in zip(axes, pairs):
        sns.scatterplot(data=df, x=x, y=y, hue="gender", ax=ax)
        ax.set_title(f"{x} vs {y}")
    fig.tight_layout()
    _save(fig, out_dir, "scatter_pairs.png")


def plot_correlation(df: pd.DataFrame, out_dir: str) -> None:
    """Heatmap ma trận tương quan của 3 feature."""
    corr = df[FEATURE_COLS].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Tương quan giữa các feature")
    _save(fig, out_dir, "correlation.png")
