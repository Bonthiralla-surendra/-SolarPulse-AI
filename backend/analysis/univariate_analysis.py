"""
univariate_analysis.py
----------------------
Module for univariate exploratory data analysis of solar power generation
and meteorological variables.

Author: Solar Power Generation Team
Phase: 4 - Exploratory Data Analysis
"""

from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "figures" / "phase4" / "univariate"


def run_univariate_analysis(
    data_path: Path = MASTER_DATA_PATH, output_dir: Path = OUTPUT_DIR
) -> pd.DataFrame:
    """
    Generate univariate statistical metrics and diagnostic visualizations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Calculate statistical summary metrics
    num_cols = [
        "DC_POWER",
        "AC_POWER",
        "DAILY_YIELD",
        "TOTAL_YIELD",
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
    ]
    
    summary_records = []
    for col in num_cols:
        series = df[col].dropna()
        summary_records.append({
            "variable": col,
            "count": int(len(series)),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "median": round(float(series.median()), 2),
            "q1": round(float(series.quantile(0.25)), 2),
            "q3": round(float(series.quantile(0.75)), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "skewness": round(float(series.skew()), 2),
            "kurtosis": round(float(series.kurtosis()), 2),
            "zero_percentage": round(float((series == 0).mean() * 100), 2),
        })
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(PROJECT_ROOT / "docs" / "figures" / "phase4" / "univariate_summary.csv", index=False)

    # Visualization 1: AC Power Distribution (Histogram + KDE)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    sns.histplot(df["AC_POWER"], bins=40, kde=True, ax=ax, color="#1f77b4", edgecolor="black", alpha=0.6)
    ax.set_title("Univariate Analysis: AC Power Distribution (Zero-Inflated Diurnal Pattern)", fontsize=12, fontweight="bold")
    ax.set_xlabel("AC Power Output (kW)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.axvline(df["AC_POWER"].median(), color="red", linestyle="--", linewidth=1.5, label=f"Median: {df['AC_POWER'].median():.1f} kW")
    ax.axvline(df["AC_POWER"].mean(), color="green", linestyle="-.", linewidth=1.5, label=f"Mean: {df['AC_POWER'].mean():.1f} kW")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_dir / "01_ac_power_distribution.png")
    plt.close(fig)

    # Visualization 2: DC Power Distribution
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    sns.histplot(df["DC_POWER"], bins=40, kde=True, ax=ax, color="#ff7f0e", edgecolor="black", alpha=0.6)
    ax.set_title("Univariate Analysis: DC Power Distribution (Combined Plants)", fontsize=12, fontweight="bold")
    ax.set_xlabel("DC Power Output (W or scaled kW)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.axvline(df["DC_POWER"].median(), color="red", linestyle="--", linewidth=1.5, label=f"Median: {df['DC_POWER'].median():.1f}")
    ax.axvline(df["DC_POWER"].mean(), color="green", linestyle="-.", linewidth=1.5, label=f"Mean: {df['DC_POWER'].mean():.1f}")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_dir / "02_dc_power_distribution.png")
    plt.close(fig)

    # Visualization 3: Daily Yield Distribution
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    sns.histplot(df["DAILY_YIELD"], bins=40, kde=True, ax=ax, color="#2ca02c", edgecolor="black", alpha=0.6)
    ax.set_title("Univariate Analysis: Daily Yield Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Daily Yield (kWh)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.axvline(df["DAILY_YIELD"].median(), color="red", linestyle="--", linewidth=1.5, label=f"Median: {df['DAILY_YIELD'].median():.1f} kWh")
    ax.axvline(df["DAILY_YIELD"].mean(), color="green", linestyle="-.", linewidth=1.5, label=f"Mean: {df['DAILY_YIELD'].mean():.1f} kWh")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_dir / "03_daily_yield_distribution.png")
    plt.close(fig)

    # Visualization 4: Weather Sensor Variables Histograms (Ambient, Module, Irradiance)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    sns.histplot(df["AMBIENT_TEMPERATURE"].dropna(), bins=30, kde=True, ax=axes[0], color="#9467bd", edgecolor="black", alpha=0.6)
    axes[0].set_title("Ambient Temperature (°C)", fontweight="bold")
    axes[0].set_xlabel("Ambient Temp (°C)")
    axes[0].set_ylabel("Frequency")

    sns.histplot(df["MODULE_TEMPERATURE"].dropna(), bins=30, kde=True, ax=axes[1], color="#d62728", edgecolor="black", alpha=0.6)
    axes[1].set_title("PV Module Temperature (°C)", fontweight="bold")
    axes[1].set_xlabel("Module Temp (°C)")
    axes[1].set_ylabel("Frequency")

    sns.histplot(df["IRRADIATION"].dropna(), bins=30, kde=True, ax=axes[2], color="#e377c2", edgecolor="black", alpha=0.6)
    axes[2].set_title("Solar Irradiation (kW/m²)", fontweight="bold")
    axes[2].set_xlabel("Irradiation (kW/m²)")
    axes[2].set_ylabel("Frequency")

    plt.suptitle("Univariate Analysis: Meteorological Sensor Distributions", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_dir / "04_weather_variables_histograms.png")
    plt.close(fig)

    # Visualization 5: Boxplots of Generation and Weather Features
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    sns.boxplot(y=df["AC_POWER"], ax=axes[0, 0], color="#1f77b4")
    axes[0, 0].set_title("AC Power Boxplot", fontweight="bold")
    axes[0, 0].set_ylabel("AC Power (kW)")

    sns.boxplot(y=df["DAILY_YIELD"], ax=axes[0, 1], color="#2ca02c")
    axes[0, 1].set_title("Daily Yield Boxplot", fontweight="bold")
    axes[0, 1].set_ylabel("Daily Yield (kWh)")

    sns.boxplot(y=df["MODULE_TEMPERATURE"], ax=axes[1, 0], color="#d62728")
    axes[1, 0].set_title("Module Temperature Boxplot", fontweight="bold")
    axes[1, 0].set_ylabel("Module Temperature (°C)")

    sns.boxplot(y=df["IRRADIATION"], ax=axes[1, 1], color="#e377c2")
    axes[1, 1].set_title("Irradiation Boxplot", fontweight="bold")
    axes[1, 1].set_ylabel("Irradiation (kW/m²)")

    plt.suptitle("Univariate Analysis: Feature Spread, Quartiles, and Outlier Boundaries", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "05_all_numerical_boxplots.png")
    plt.close(fig)

    # Visualization 6: Categorical Plant Distribution Countplot
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    plant_labels = {4135001: "Plant 1 (ID: 4135001)", 4136001: "Plant 2 (ID: 4136001)"}
    df_plant_str = df["PLANT_ID"].map(plant_labels)
    sns.countplot(x=df_plant_str, ax=ax, palette=["#386cb0", "#7fc97f"], edgecolor="black")
    ax.set_title("Categorical Distribution: Observation Count per Plant", fontsize=12, fontweight="bold")
    ax.set_xlabel("Solar Facility", fontsize=11)
    ax.set_ylabel("Total Number of Telemetry Records", fontsize=11)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2., p.get_height() + 1200),
                    ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 80000)
    plt.tight_layout()
    fig.savefig(output_dir / "06_plant_distribution_countplot.png")
    plt.close(fig)

    print(f"All 6 univariate figures generated and saved to: {output_dir}")
    return summary_df


if __name__ == "__main__":
    summary_table = run_univariate_analysis()
    print("\n=== UNIVARIATE ANALYSIS SUMMARY TABLE ===")
    print(summary_table.to_string(index=False))
