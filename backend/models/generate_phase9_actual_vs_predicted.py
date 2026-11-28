"""
Phase 9 Task 4: Actual vs Predicted Analysis
Generates diagnostic scatter plots with 1:1 reference lines and time-series tracking curves.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    split_chronological_data,
    get_dc_modeling_data,
    get_ac_modeling_data,
    TARGET_DC,
    TARGET_AC
)

# Plotting configuration
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "phase9"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def generate_actual_vs_predicted_analysis():
    print("=" * 75)
    print("PHASE 9 - TASK 4: ACTUAL VS PREDICTED DIAGNOSTIC ANALYSIS")
    print("=" * 75)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)

    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    # 2. Load Models
    models_dir = PROJECT_ROOT / "saved_models"
    lr_dc = joblib.load(models_dir / "linear_regression_dc.pkl")
    ridge_dc = joblib.load(models_dir / "ridge_regression_dc.pkl")
    rf_dc = joblib.load(models_dir / "random_forest_dc.pkl")
    dummy_dc = joblib.load(models_dir / "dummy_regressor_dc.pkl")

    lr_ac = joblib.load(models_dir / "linear_regression_ac.pkl")
    ridge_ac = joblib.load(models_dir / "ridge_regression_ac.pkl")
    rf_ac = joblib.load(models_dir / "random_forest_ac.pkl")
    dummy_ac = joblib.load(models_dir / "dummy_regressor_ac.pkl")

    # 3. Generate Predictions on full test set
    y_pred_lr_dc = lr_dc.predict(X_test_dc)
    y_pred_ridge_dc = ridge_dc.predict(X_test_dc)
    y_pred_rf_dc = rf_dc.predict(X_test_dc)
    y_pred_dummy_dc = dummy_dc.predict(X_test_dc)

    y_pred_lr_ac = lr_ac.predict(X_test_ac)
    y_pred_ridge_ac = ridge_ac.predict(X_test_ac)
    y_pred_rf_ac = rf_ac.predict(X_test_ac)
    y_pred_dummy_ac = dummy_ac.predict(X_test_ac)

    # Sample 3,000 points for crisp, non-cluttered scatter visualization
    np.random.seed(42)
    sample_idx = np.random.choice(len(y_test_dc), size=3000, replace=False)

    palette = {'Linear Regression': '#3498db', 'Ridge Regression': '#9b59b6', 'Random Forest': '#2ecc71', 'Dummy Regressor': '#e74c3c'}

    # -------------------------------------------------------------
    # Plot 1: DC Power Actual vs Predicted Multi-Panel
    # -------------------------------------------------------------
    print("Generating Chart 1: DC Power Actual vs Predicted Scatter Subplots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    dc_plots = [
        ('Linear Regression', y_pred_lr_dc, axes[0, 0]),
        ('Ridge Regression', y_pred_ridge_dc, axes[0, 1]),
        ('Random Forest', y_pred_rf_dc, axes[1, 0]),
        ('Dummy Regressor', y_pred_dummy_dc, axes[1, 1])
    ]

    for name, preds, ax in dc_plots:
        ax.scatter(y_test_dc.iloc[sample_idx], preds[sample_idx],
                   color=palette[name], alpha=0.35, s=18, edgecolors='none')
        ax.plot([0, 1100], [0, 1100], 'r--', lw=2.0, label='Ideal 1:1 Line (y=x)')
        ax.set_title(f'{name} (DC Power)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Actual DC Power (kW)', fontsize=11)
        ax.set_ylabel('Predicted DC Power (kW)', fontsize=11)
        ax.set_xlim(-50, 1150)
        ax.set_ylim(-100, 1150)
        ax.legend(loc='upper left', frameon=True)

    plt.suptitle('Actual vs. Predicted DC Power across Test Set (N=3,000 Sample)', fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig1_path = FIG_DIR / "01_actual_vs_predicted_dc.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # -------------------------------------------------------------
    # Plot 2: AC Power Actual vs Predicted Multi-Panel
    # -------------------------------------------------------------
    print("Generating Chart 2: AC Power Actual vs Predicted Scatter Subplots...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    ac_plots = [
        ('Linear Regression', y_pred_lr_ac, axes[0, 0]),
        ('Ridge Regression', y_pred_ridge_ac, axes[0, 1]),
        ('Random Forest', y_pred_rf_ac, axes[1, 0]),
        ('Dummy Regressor', y_pred_dummy_ac, axes[1, 1])
    ]

    for name, preds, ax in ac_plots:
        ax.scatter(y_test_ac.iloc[sample_idx], preds[sample_idx],
                   color=palette[name], alpha=0.35, s=18, edgecolors='none')
        ax.plot([0, 1100], [0, 1100], 'r--', lw=2.0, label='Ideal 1:1 Line (y=x)')
        ax.set_title(f'{name} (AC Power)', fontsize=13, fontweight='bold')
        ax.set_xlabel('Actual AC Power (kW)', fontsize=11)
        ax.set_ylabel('Predicted AC Power (kW)', fontsize=11)
        ax.set_xlim(-50, 1150)
        ax.set_ylim(-100, 1150)
        ax.legend(loc='upper left', frameon=True)

    plt.suptitle('Actual vs. Predicted AC Power across Test Set (N=3,000 Sample)', fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig2_path = FIG_DIR / "02_actual_vs_predicted_ac.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # -------------------------------------------------------------
    # Plot 3: 48-Hour Continuous Time-Series Tracking Curve
    # -------------------------------------------------------------
    print("Generating Chart 3: 48-Hour Continuous Time-Series Tracking Curve...")
    # Select first 2 days of test set (June 11 & 12, 2020) for a single inverter
    test_sub = test_df.copy()
    first_inverter = test_sub['SOURCE_KEY'].iloc[0]
    inv_mask = (test_sub['SOURCE_KEY'] == first_inverter) & (test_sub['DATE_TIME'] < "2020-06-13 00:00:00")
    inv_df = test_sub[inv_mask].sort_values('DATE_TIME')

    X_inv_ac, y_inv_ac = get_ac_modeling_data(inv_df)
    times = pd.to_datetime(inv_df['DATE_TIME'])

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    ax.plot(times, y_inv_ac, 'k-', lw=2.5, label='Actual AC Power (Ground Truth)', alpha=0.9)
    ax.plot(times, rf_ac.predict(X_inv_ac), color='#2ecc71', lw=2.0, label='Random Forest (Ensemble)')
    ax.plot(times, lr_ac.predict(X_inv_ac), color='#3498db', lw=1.5, linestyle='--', label='Linear Regression')
    ax.plot(times, dummy_ac.predict(X_inv_ac), color='#e74c3c', lw=1.2, linestyle=':', label='Dummy Regressor (Mean)')

    ax.set_title(f'48-Hour Continuous Power Tracking: June 11–12, 2020 (Inverter: {first_inverter})',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('AC Power (kW)', fontsize=12)
    ax.set_xlabel('Timestamp (15-Minute Interval)', fontsize=12)
    ax.legend(loc='upper right', frameon=True)
    plt.xticks(rotation=20)
    plt.tight_layout()

    fig3_path = FIG_DIR / "03_time_series_tracking_48h.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"  Saved: {fig3_path.name}")

    print("\nTask 4 visualizations completed successfully in docs/figures/phase9/")

if __name__ == "__main__":
    generate_actual_vs_predicted_analysis()
