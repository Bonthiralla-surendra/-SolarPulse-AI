"""
multivariate_analysis.py
------------------------
Module for multivariate exploratory data analysis, correlation matrices,
heatmaps, pair plots, and multi-feature interaction diagrams.

Author: Solar Power Generation Team
Phase: 4 - Exploratory Data Analysis
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "figures" / "phase4" / "multivariate"


def run_multivariate_analysis(
    data_path: Path = MASTER_DATA_PATH, output_dir: Path = OUTPUT_DIR
) -> pd.DataFrame:
    """
    Generate correlation matrix, heatmaps, pairplots, and multi-feature interactions.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    num_cols = [
        "DC_POWER",
        "AC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    ]

    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Master Correlation Matrix
    master_corr = df[num_cols].corr().round(4)
    master_corr.to_csv(PROJECT_ROOT / "docs" / "figures" / "phase4" / "correlation_matrix.csv")

    # Visualization 1: Master Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    mask = np.triu(np.ones_like(master_corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        master_corr, annot=True, fmt=".2f", cmap=cmap, vmin=-1.0, vmax=1.0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Multivariate Analysis: Master Pearson Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_dir / "01_correlation_matrix_heatmap.png")
    plt.close(fig)

    # Visualization 2: Side-by-Side Correlation Heatmaps (Plant 1 vs Plant 2)
    p1 = df[df["PLANT_ID"] == 4135001][num_cols].corr().round(2)
    p2 = df[df["PLANT_ID"] == 4136001][num_cols].corr().round(2)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
    sns.heatmap(p1, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=axes[0], cbar=False)
    axes[0].set_title("Plant 1: Inter-Feature Correlation Heatmap", fontweight="bold", fontsize=12)

    sns.heatmap(p2, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=axes[1])
    axes[1].set_title("Plant 2: Inter-Feature Correlation Heatmap", fontweight="bold", fontsize=12)

    plt.suptitle("Comparative Multivariate Heatmaps: Plant 1 vs Plant 2", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(output_dir / "02_plant_correlation_heatmaps.png")
    plt.close(fig)

    # Visualization 3: Pair Plot of Key Features Sample
    pair_features = ["AC_POWER", "IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]
    sample_df = df.sample(n=2500, random_state=42).copy()
    sample_df["PLANT"] = sample_df["PLANT_ID"].map({4135001: "Plant 1", 4136001: "Plant 2"})

    pair_grid = sns.pairplot(
        sample_df, vars=pair_features, hue="PLANT", palette=["#1f77b4", "#2ca02c"],
        plot_kws={"alpha": 0.4, "s": 15}, diag_kind="kde", corner=True
    )
    pair_grid.fig.suptitle("Multivariate Pair Plot: Primary Generation Drivers (2,500 Sampled Observations)", fontsize=13, fontweight="bold", y=1.02)
    pair_grid.fig.savefig(output_dir / "03_multivariate_pairplot.png", dpi=150)
    plt.close(pair_grid.fig)

    # Visualization 4: Multivariable Scatter: Irradiation vs AC Power colored by Module Temp
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    scatter = ax.scatter(
        sample_df["IRRADIATION"], sample_df["AC_POWER"],
        c=sample_df["MODULE_TEMPERATURE"], cmap="viridis",
        alpha=0.6, s=25, edgecolors="none"
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("PV Module Temperature (°C)", fontsize=11)
    ax.set_title("Multivariable Interaction: Irradiation vs AC Power colored by Panel Heat", fontsize=12, fontweight="bold")
    ax.set_xlabel("Solar Irradiation (kW/m²)", fontsize=11)
    ax.set_ylabel("AC Power Output (kW)", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_dir / "04_multivariable_scatter_heat_interaction.png")
    plt.close(fig)

    print(f"All 4 multivariate figures generated and saved to: {output_dir}")
    return master_corr


if __name__ == "__main__":
    corr = run_multivariate_analysis()
    print("Multivariate analysis completed successfully.")
