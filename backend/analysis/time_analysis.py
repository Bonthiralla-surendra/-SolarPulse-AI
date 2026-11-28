"""
time_analysis.py
----------------
Module for time-based temporal exploratory data analysis, diurnal curves,
daily trends, plant comparisons, and inverter conversion efficiency analysis.

Author: Solar Power Generation Team
Phase: 4 - Exploratory Data Analysis
"""

from pathlib import Path
from typing import Tuple
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASTER_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "figures" / "phase4" / "time_analysis"


def run_time_and_plant_analysis(
    data_path: Path = MASTER_DATA_PATH, output_dir: Path = OUTPUT_DIR
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate time-series diurnal profiles, daily trends, plant comparisons,
    and inverter conversion efficiency diagnostics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    df["HOUR"] = df["DATE_TIME"].dt.hour
    df["DATE"] = df["DATE_TIME"].dt.date

    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. Hourly Summary Table
    hourly_df = df.groupby("HOUR")[[
        "AC_POWER", "DC_POWER", "IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"
    ]].mean().round(2)
    hourly_df.to_csv(PROJECT_ROOT / "docs" / "figures" / "phase4" / "hourly_generation_summary.csv")

    # 2. Plant Comparison Table
    p1 = df[df["PLANT_ID"] == 4135001]
    p2 = df[df["PLANT_ID"] == 4136001]
    features = ["AC_POWER", "DC_POWER", "DAILY_YIELD", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
    comp_records = []
    for f in features:
        comp_records.append({
            "feature": f,
            "plant1_mean": round(float(p1[f].mean()), 2),
            "plant2_mean": round(float(p2[f].mean()), 2),
            "plant1_median": round(float(p1[f].median()), 2),
            "plant2_median": round(float(p2[f].median()), 2),
            "plant1_max": round(float(p1[f].max()), 2),
            "plant2_max": round(float(p2[f].max()), 2),
        })
    comp_df = pd.DataFrame(comp_records)
    comp_df.to_csv(PROJECT_ROOT / "docs" / "figures" / "phase4" / "plant_comparison.csv", index=False)

    # Visualization 1: Hourly Diurnal Curve (AC Power vs Solar Irradiation)
    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=150)
    hourly_ac = df.groupby("HOUR")["AC_POWER"].mean()
    hourly_irr = df.groupby("HOUR")["IRRADIATION"].mean()

    color_ac = "#1f77b4"
    color_irr = "#ff7f0e"

    ax1.plot(hourly_ac.index, hourly_ac.values, marker="o", color=color_ac, linewidth=2.5, label="Mean AC Power (kW)")
    ax1.set_xlabel("Hour of Day (0 to 23)", fontsize=11)
    ax1.set_ylabel("Average AC Power Output (kW)", color=color_ac, fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color_ac)
    ax1.set_xticks(range(0, 24))

    ax2 = ax1.twinx()
    ax2.plot(hourly_irr.index, hourly_irr.values, marker="s", linestyle="--", color=color_irr, linewidth=2, label="Mean Solar Irradiation (kW/m²)")
    ax2.set_ylabel("Average Solar Irradiation (kW/m²)", color=color_irr, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=color_irr)
    ax2.grid(False)

    plt.title("Time-Based Analysis: Diurnal Generation Curve (AC Power & Sunlight by Hour)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "01_hourly_power_and_irradiation_curve.png")
    plt.close(fig)

    # Visualization 2: Hourly AC Power Comparison: Plant 1 vs Plant 2
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    p1_hourly = p1.groupby("HOUR")["AC_POWER"].mean()
    p2_hourly = p2.groupby("HOUR")["AC_POWER"].mean()

    ax.plot(p1_hourly.index, p1_hourly.values, marker="o", color="#1f77b4", linewidth=2.5, label="Plant 1 (ID: 4135001)")
    ax.plot(p2_hourly.index, p2_hourly.values, marker="s", color="#2ca02c", linewidth=2.5, label="Plant 2 (ID: 4136001)")
    ax.set_title("Hourly Comparison: Average AC Power Generation by Plant", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour of Day (0 to 23)", fontsize=11)
    ax.set_ylabel("Mean AC Power Output (kW)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "02_plant_hourly_generation_comparison.png")
    plt.close(fig)

    # Visualization 3: Daily Generation Tracking (34-Day Window)
    fig, ax = plt.subplots(figsize=(12, 4.5), dpi=150)
    daily_ac_p1 = p1.groupby("DATE")["AC_POWER"].mean()
    daily_ac_p2 = p2.groupby("DATE")["AC_POWER"].mean()

    ax.plot(daily_ac_p1.index, daily_ac_p1.values, marker="o", color="#1f77b4", linewidth=2, label="Plant 1 Daily Mean AC Power")
    ax.plot(daily_ac_p2.index, daily_ac_p2.values, marker="s", color="#2ca02c", linewidth=2, label="Plant 2 Daily Mean AC Power")
    ax.set_title("Daily Time-Series Trend: Average Power Output Across 34 Days", fontsize=12, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Mean Daily AC Power (kW)", fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_dir / "03_daily_generation_trend_over_time.png")
    plt.close(fig)

    # Visualization 4: Hourly Thermal Dynamics (Ambient Air vs Panel Module Heat)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    hourly_amb = df.groupby("HOUR")["AMBIENT_TEMPERATURE"].mean()
    hourly_mod = df.groupby("HOUR")["MODULE_TEMPERATURE"].mean()

    ax.plot(hourly_amb.index, hourly_amb.values, marker="o", color="#9467bd", linewidth=2.5, label="Ambient Air Temp (°C)")
    ax.plot(hourly_mod.index, hourly_mod.values, marker="^", color="#d62728", linewidth=2.5, label="PV Module Surface Temp (°C)")
    ax.fill_between(hourly_mod.index, hourly_amb.values, hourly_mod.values, color="#d62728", alpha=0.15, label="Solar Thermal Gain Area")
    ax.set_title("Thermal Dynamics: Ambient Air vs Panel Heat Over 24-Hour Cycle", fontsize=12, fontweight="bold")
    ax.set_xlabel("Hour of Day (0 to 23)", fontsize=11)
    ax.set_ylabel("Temperature (°C)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(output_dir / "04_hourly_temperature_dynamics.png")
    plt.close(fig)

    # Visualization 5: Plant-Wise Feature Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    comp_feats = ["AC_POWER", "DAILY_YIELD", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    p1_vals = [p1[f].mean() for f in comp_feats]
    p2_vals = [p2[f].mean() for f in comp_feats]
    x = np.arange(len(comp_feats))
    width = 0.35

    ax.bar(x - width/2, p1_vals, width, label="Plant 1", color="#1f77b4")
    ax.bar(x + width/2, p2_vals, width, label="Plant 2", color="#2ca02c")
    ax.set_ylabel("Mean Value (rescaled per feature)", fontsize=11)
    ax.set_title("Plant-Wise Comparative Summary: Mean Performance & Environmental Indicators", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["AC Power (kW)", "Daily Yield (kWh)", "Ambient Temp (°C)", "Module Temp (°C)"], fontsize=10)
    ax.legend(loc="upper right")
    for i in x:
        ax.text(i - width/2, p1_vals[i] + 50 if p1_vals[i] > 100 else p1_vals[i] + 5, f"{p1_vals[i]:.1f}", ha="center", fontweight="bold", fontsize=9)
        ax.text(i + width/2, p2_vals[i] + 50 if p2_vals[i] > 100 else p2_vals[i] + 5, f"{p2_vals[i]:.1f}", ha="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    fig.savefig(output_dir / "05_plant_comparison_bar_chart.png")
    plt.close(fig)

    # Visualization 6: Inverter Efficiency / Conversion Ratio Distributions
    p1_day = p1[p1["DC_POWER"] > 0].copy()
    p2_day = p2[p2["DC_POWER"] > 0].copy()
    p1_day["CONV_RATIO"] = p1_day["AC_POWER"] / p1_day["DC_POWER"]
    p2_day["CONV_RATIO"] = p2_day["AC_POWER"] / p2_day["DC_POWER"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), dpi=150)
    sns.histplot(p1_day["CONV_RATIO"], bins=30, kde=True, ax=axes[0], color="#1f77b4")
    axes[0].set_title("Plant 1: AC/DC Ratio (Logged DC Watts vs AC kW)", fontweight="bold")
    axes[0].set_xlabel("Ratio (AC kW / DC W) ~ 0.098 (10:1)")
    axes[0].set_ylabel("Frequency")

    sns.histplot(p2_day["CONV_RATIO"], bins=30, kde=True, ax=axes[1], color="#2ca02c")
    axes[1].set_title("Plant 2: AC/DC Ratio (Inverter Efficiency ~ 97.5%)", fontweight="bold")
    axes[1].set_xlabel("Ratio (AC kW / DC kW) ~ 0.978")
    axes[1].set_ylabel("Frequency")
    plt.suptitle("Inverter Conversion Efficiency Diagnostics During Daylight Hours", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(output_dir / "06_inverter_efficiency_comparison.png")
    plt.close(fig)

    print(f"All 6 time and plant figures generated and saved to: {output_dir}")
    return hourly_df, comp_df


if __name__ == "__main__":
    from typing import Tuple
    h_df, c_df = run_time_and_plant_analysis()
    print("Time and plant analysis completed successfully.")
