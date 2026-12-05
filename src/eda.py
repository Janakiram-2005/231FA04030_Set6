"""Exploratory Data Analysis (EDA) for Set 6 Water Quality Classification."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "set6_water_quality.csv"
DEFAULT_EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "evidence"


def run_eda(
    data_path: str | Path = DEFAULT_DATA_PATH,
    evidence_dir: str | Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, object]:
    """Run complete EDA and save summary report and plots to evidence/."""
    data_path = Path(data_path)
    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    shape = df.shape
    dtypes = df.dtypes.astype(str).to_dict()
    missing = df.isna().sum().to_dict()
    duplicates = int(df.duplicated().sum())
    class_counts = df["water_quality"].value_counts().to_dict()
    summary_stats = df.describe().T

    report_lines = [
        "=== SET 6: WATER QUALITY CLASSIFICATION - EDA REPORT ===",
        f"Dataset Path: {data_path}",
        f"Dataset Shape: {shape[0]} rows x {shape[1]} columns",
        f"Duplicate Records: {duplicates}",
        "",
        "--- Data Types ---",
    ]
    for col, dtype in dtypes.items():
        report_lines.append(f"  {col}: {dtype}")

    report_lines.extend(["", "--- Missing Values ---"])
    for col, cnt in missing.items():
        pct = (cnt / shape[0]) * 100.0
        report_lines.append(f"  {col}: {cnt} ({pct:.2f}%)")

    report_lines.extend(["", "--- Class Distribution (water_quality) ---"])
    for cls, cnt in class_counts.items():
        pct = (cnt / shape[0]) * 100.0
        report_lines.append(f"  {cls}: {cnt} ({pct:.2f}%)")

    report_lines.extend(["", "--- Summary Statistics ---", summary_stats.to_string()])

    group_means = df.drop_duplicates().groupby("water_quality").mean(numeric_only=True).T
    report_lines.extend(["", "--- Feature Means by Target Class (Deduplicated) ---", group_means.to_string()])

    report_path = evidence_dir / "eda_summary.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    # 1. Class distribution plot
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    order = ["potable", "non_potable"]
    palette = {"potable": "#2e8b57", "non_potable": "#c0392b"}
    sns.countplot(data=df, x="water_quality", hue="water_quality", order=order, palette=palette, legend=False, ax=ax)
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(
            f"{int(height)}",
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Water Quality Class Distribution (Set 6)")
    ax.set_xlabel("Water Quality")
    ax.set_ylabel("Sample Count")
    plt.tight_layout()
    class_plot_path = evidence_dir / "eda_class_distribution.png"
    fig.savefig(class_plot_path, dpi=150)
    plt.close(fig)

    # 2. Relationship between key water-quality features and target
    df_dedup = df.drop_duplicates().copy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    key_features = [
        ("ph", "pH Level vs Water Quality"),
        ("hardness", "Hardness (mg/L) vs Water Quality"),
        ("turbidity", "Turbidity (NTU) vs Water Quality"),
        ("organic_carbon", "Organic Carbon (ppm) vs Water Quality"),
    ]
    for ax, (feat, title) in zip(axes.ravel(), key_features):
        sns.boxplot(
            data=df_dedup,
            x="water_quality",
            y=feat,
            hue="water_quality",
            order=order,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Water Quality")
        ax.set_ylabel(feat)
    plt.suptitle("Water-Quality Feature Relationships with Target Class", fontsize=13, y=1.01)
    plt.tight_layout()
    rel_plot_path = evidence_dir / "eda_feature_relationship.png"
    fig.savefig(rel_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n".join(report_lines))
    return {
        "shape": shape,
        "duplicates": duplicates,
        "missing": missing,
        "class_counts": class_counts,
        "report_path": str(report_path),
        "class_plot_path": str(class_plot_path),
        "rel_plot_path": str(rel_plot_path),
    }


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    run_eda()
