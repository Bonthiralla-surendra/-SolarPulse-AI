"""
bivariate_analysis.py
---------------------
Module for bivariate exploratory data analysis of solar power generation
against meteorological variables and inter-variable relationships.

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
OUTPUT_DIR = PROJECT_ROOT / "docs" / "figures" / "phase4" / "bivariate"


def run_bivariate_analysis(
    data_path: Path = MASTER_DATA_PATH, output_dir: Path = OUTPUT_DIR
) -> pd.DataFrame:
    """
    Generate bivariate scatter and regression plots and compute correlation statistics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])

    # Sample 10,000 points for crisp, non-cluttered scatter plots
    sample_df = df.sample(n=10000, random_state=42).copy()
    sample_df["PLANT_LABEL"] = sample_df["PLANT_ID"].map({4135001: "Plant 1", 4136001: "Plant 2"})

    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Bivariate Correlation Table
    pairs = [
        ("IRRADIATION", "AC_POWER"),
        ("IRRADIATION", "DC_POWER"),
        ("MODULE_TEMPERATURE", "AC_POWER"),
        ("AMBIENT_TEMPERATURE", "AC_POWER"),
        ("DC_POWER", "AC_POWER"),
        ("IRRADIATION", "DAILY_YIELD"),
    ]
    records = []
    p1 = df[df["PLANT_ID"] == 4135001].dropna(subset=["IRRADIATION"])
    p2 = df[df["PLANT_ID"] == 4136001].dropna(subset=["IRRADIATION"])

    for x_col, y_col in pairs:
        r_all = df[[x_col, y_col]].corr().iloc[0, 1]
        r_p1 = p1[[x_col, y_col]].corr().iloc[0, 1]
        r_p2 = p2[[x_col, y_col]].corr().iloc[0, 1]
        records.append({
            "feature_x": x_col,
            "feature_y": y_col,
            "overall_pearson_r": round(float(r_all), 4),
            "plant1_pearson_r": round(float(r_p1), 4),
            "plant2_pearson_r": round(float(r_p2), 4),
            "relationship_nature": "Strong Positive" if r_all > 0.7 else ("Moderate Positive" if r_all > 0.4 else "Weak / Non-linear"),
        })
    bivariate_summary = pd.DataFrame(records)
    bivariate_summary.to_csv(PROJECT_ROOT / "docs" / "figures" / "phase4" / "bivariate_summary.csv", index=False)

    # Visualization 1: Irradiation vs AC Power
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.scatterplot(
        data=sample_df, x="IRRADIATION", y="AC_POWER", hue="PLANT_LABEL",
        alpha=0.4, palette=["#1f77b4", "#2ca02c"], ax=ax
    )
    sns.regplot(data=sample_df[sample_df["PLANT_ID"] == 4135001], x="IRRADIATION", y="AC_POWER", scatter=False, ax=ax, color="#1f77b4", label="Plant 1 Trendline (r=+0.989)")
    sns.regplot(data=sample_df[sample_df["PLANT_ID"] == 4136001], x="IRRADIATION", y="AC_POWER", scatter=False, ax=ax, color="#2ca02c", label="Plant 2 Trendline (r=+0.781)")
    ax.set_title("Bivariate Analysis: Solar Irradiation vs AC Power Output", fontsize=12, fontweight="bold")
    ax.set_xlabel("Solar Irradiation (kW/m²)", fontsize=11)
    ax.set_ylabel("AC Power Output (kW)", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "01_irradiation_vs_ac_power.png")
    plt.close(fig)

    # Visualization 2: Irradiation vs DC Power (Illustrating Multi-Plant Scale Divergence)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    sns.scatterplot(
        data=sample_df[sample_df["PLANT_ID"] == 4135001], x="IRRADIATION", y="DC_POWER",
        alpha=0.4, color="#1f77b4", ax=axes[0]
    )
    sns.regplot(data=sample_df[sample_df["PLANT_ID"] == 4135001], x="IRRADIATION", y="DC_POWER", scatter=False, ax=axes[0], color="navy")
    axes[0].set_title("Plant 1: Irradiation vs DC Power (Scaled up to ~14,000 W)", fontweight="bold")
    axes[0].set_xlabel("Solar Irradiation (kW/m²)")
    axes[0].set_ylabel("DC Power Output (W / Scaled)")

    sns.scatterplot(
        data=sample_df[sample_df["PLANT_ID"] == 4136001], x="IRRADIATION", y="DC_POWER",
        alpha=0.4, color="#2ca02c", ax=axes[1]
    )
    sns.regplot(data=sample_df[sample_df["PLANT_ID"] == 4136001], x="IRRADIATION", y="DC_POWER", scatter=False, ax=axes[1], color="darkgreen")
    axes[1].set_title("Plant 2: Irradiation vs DC Power (Standard kW Scale up to ~1,400 kW)", fontweight="bold")
    axes[1].set_xlabel("Solar Irradiation (kW/m²)")
    axes[1].set_ylabel("DC Power Output (kW)")
    plt.suptitle("Bivariate Analysis: Irradiation vs DC Power Across Plants", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "02_irradiation_vs_dc_power.png")
    plt.close(fig)

    # Visualization 3: Module Temperature vs AC Power
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.scatterplot(
        data=sample_df, x="MODULE_TEMPERATURE", y="AC_POWER", hue="PLANT_LABEL",
        alpha=0.4, palette=["#1f77b4", "#2ca02c"], ax=ax
    )
    ax.set_title("Bivariate Analysis: PV Module Temperature vs AC Power Output (r=+0.852)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Module Surface Temperature (°C)", fontsize=11)
    ax.set_ylabel("AC Power Output (kW)", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "03_module_temp_vs_ac_power.png")
    plt.close(fig)

    # Visualization 4: Ambient Temperature vs AC Power
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.scatterplot(
        data=sample_df, x="AMBIENT_TEMPERATURE", y="AC_POWER", hue="PLANT_LABEL",
        alpha=0.4, palette=["#1f77b4", "#2ca02c"], ax=ax
    )
    ax.set_title("Bivariate Analysis: Ambient Air Temperature vs AC Power Output (r=+0.574)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Ambient Air Temperature (°C)", fontsize=11)
    ax.set_ylabel("AC Power Output (kW)", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "04_ambient_temp_vs_ac_power.png")
    plt.close(fig)

    # Visualization 5: DC Power vs AC Power Conversion Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150)
    sns.scatterplot(
        data=sample_df[sample_df["PLANT_ID"] == 4135001], x="DC_POWER", y="AC_POWER",
        alpha=0.5, color="#1f77b4", ax=axes[0]
    )
    axes[0].set_title("Plant 1: DC vs AC Power (Linear Ratio ~10:1, r=1.000)", fontweight="bold")
    axes[0].set_xlabel("DC Power (W or scaled)")
    axes[0].set_ylabel("AC Power (kW)")

    sns.scatterplot(
        data=sample_df[sample_df["PLANT_ID"] == 4136001], x="DC_POWER", y="AC_POWER",
        alpha=0.5, color="#2ca02c", ax=axes[1]
    )
    axes[1].set_title("Plant 2: DC vs AC Power (Inverter Efficiency ~97.5%, r=1.000)", fontweight="bold")
    axes[1].set_xlabel("DC Power (kW)")
    axes[1].set_ylabel("AC Power (kW)")
    plt.suptitle("Bivariate Analysis: Inverter DC-to-AC Power Conversion Physics", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_dir / "05_dc_power_vs_ac_power.png")
    plt.close(fig)

    # Visualization 6: Daily Yield vs Solar Irradiation (Cumulative Hysteresis)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sns.scatterplot(
        data=sample_df, x="IRRADIATION", y="DAILY_YIELD", hue="PLANT_LABEL",
        alpha=0.3, palette=["#1f77b4", "#2ca02c"], ax=ax
    )
    ax.set_title("Bivariate Analysis: Solar Irradiation vs Cumulative Daily Yield (r ≈ 0)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Instantaneous Solar Irradiation (kW/m²)", fontsize=11)
    ax.set_ylabel("Cumulative Daily Yield (kWh)", fontsize=11)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "06_daily_yield_vs_irradiation.png")
    plt.close(fig)

    print(f"All 6 bivariate figures generated and saved to: {output_dir}")
    return bivariate_summary


if __name__ == "__main__":
    summary_table = run_bivariate_analysis()
    print("\n=== BIVARIATE CORRELATION SUMMARY TABLE ===")
    print(summary_table.to_string(index=False))
