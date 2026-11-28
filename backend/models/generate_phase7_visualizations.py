"""
Phase 7 Diagnostic Visualizations Module
Generates and saves diagnostic plots for Linear Regression models in docs/figures/phase7/.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    INPUT_FEATURES,
    extract_model_coefficients
)
from backend.models.train_dc_model import train_dc_linear_regression
from backend.models.train_ac_model import train_ac_linear_regression

def generate_visualizations():
    fig_dir = PROJECT_ROOT / "docs" / "figures" / "phase7"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TASK 10: GENERATING PHASE 7 LINEAR REGRESSION VISUALIZATIONS")
    print("=" * 70)

    # 1. Retrieve Models and Predictions
    dc_pipe, _, _, _, y_test_dc, dc_pred = train_dc_linear_regression()
    ac_pipe, _, _, _, y_test_ac, ac_pred = train_ac_linear_regression()

    dc_residuals = y_test_dc.values - dc_pred
    ac_residuals = y_test_ac.values - ac_pred

    sns.set_theme(style="whitegrid", palette="tab10")

    # Sample points for clean scatter rendering
    sample_idx = np.random.choice(len(y_test_dc), size=5000, replace=False)

    # -------------------------------------------------------------
    # Figure 1: Actual vs Predicted DC_POWER (Scatter + Parity Line)
    # -------------------------------------------------------------
    fig_path1 = fig_dir / "01_dc_actual_vs_predicted.png"
    plt.figure(figsize=(8, 7))
    plt.scatter(y_test_dc.iloc[sample_idx], dc_pred[sample_idx], alpha=0.3, color='#1f77b4', s=18, label="Test Observations")
    # Parity Line (y = x)
    max_val = max(y_test_dc.max(), dc_pred.max())
    plt.plot([0, max_val], [0, max_val], color='red', linestyle='--', linewidth=2, label="Ideal Fit (y = x)")
    plt.title("DC Power: Actual vs. Predicted Output (Linear Regression)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Actual DC Power (Standardized kW)", fontsize=11)
    plt.ylabel("Predicted DC Power (Standardized kW)", fontsize=11)
    plt.xlim(0, max_val + 50)
    plt.ylim(0, max_val + 50)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_path1, dpi=300)
    plt.close()
    print(f"Saved: {fig_path1.name}")

    # -------------------------------------------------------------
    # Figure 2: Actual vs Predicted AC_POWER (Scatter + Parity Line)
    # -------------------------------------------------------------
    fig_path2 = fig_dir / "02_ac_actual_vs_predicted.png"
    plt.figure(figsize=(8, 7))
    plt.scatter(y_test_ac.iloc[sample_idx], ac_pred[sample_idx], alpha=0.3, color='#ff7f0e', s=18, label="Test Observations")
    max_val_ac = max(y_test_ac.max(), ac_pred.max())
    plt.plot([0, max_val_ac], [0, max_val_ac], color='red', linestyle='--', linewidth=2, label="Ideal Fit (y = x)")
    plt.title("AC Power: Actual vs. Predicted Grid Feed-in (Linear Regression)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Actual AC Power Output (kW)", fontsize=11)
    plt.ylabel("Predicted AC Power Output (kW)", fontsize=11)
    plt.xlim(0, max_val_ac + 50)
    plt.ylim(0, max_val_ac + 50)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_path2, dpi=300)
    plt.close()
    print(f"Saved: {fig_path2.name}")

    # -------------------------------------------------------------
    # Figure 3: DC Model Residuals Distribution
    # -------------------------------------------------------------
    fig_path3 = fig_dir / "03_dc_residuals_distribution.png"
    plt.figure(figsize=(10, 5))
    sns.histplot(dc_residuals, kde=True, bins=60, color='#1f77b4', alpha=0.6)
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label=f"Zero Error line")
    plt.title(f"DC Model Residual Error Distribution (Mean: {np.mean(dc_residuals):.2f} kW, Std: {np.std(dc_residuals):.2f} kW)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Residual Prediction Error e = Actual - Predicted (kW)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path3, dpi=300)
    plt.close()
    print(f"Saved: {fig_path3.name}")

    # -------------------------------------------------------------
    # Figure 4: AC Model Residuals Distribution
    # -------------------------------------------------------------
    fig_path4 = fig_dir / "04_ac_residuals_distribution.png"
    plt.figure(figsize=(10, 5))
    sns.histplot(ac_residuals, kde=True, bins=60, color='#ff7f0e', alpha=0.6)
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label="Zero Error line")
    plt.title(f"AC Model Residual Error Distribution (Mean: {np.mean(ac_residuals):.2f} kW, Std: {np.std(ac_residuals):.2f} kW)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Residual Prediction Error e = Actual - Predicted (kW)", fontsize=11)
    plt.ylabel("Frequency", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path4, dpi=300)
    plt.close()
    print(f"Saved: {fig_path4.name}")

    # -------------------------------------------------------------
    # Figure 5: Standardized Model Coefficients Comparison Bar Chart
    # -------------------------------------------------------------
    fig_path5 = fig_dir / "05_model_coefficients_barplot.png"
    dc_coefs_df, _, _ = extract_model_coefficients(dc_pipe, INPUT_FEATURES)
    ac_coefs_df, _, _ = extract_model_coefficients(ac_pipe, INPUT_FEATURES)

    coef_plot_df = pd.DataFrame({
        'Feature': INPUT_FEATURES * 2,
        'Standardized_Coefficient': list(dc_coefs_df['Standardized_Coefficient']) + list(ac_coefs_df['Standardized_Coefficient']),
        'Model': ['DC Power Model'] * len(INPUT_FEATURES) + ['AC Power Model'] * len(INPUT_FEATURES)
    })

    plt.figure(figsize=(11, 7))
    sns.barplot(
        data=coef_plot_df,
        y='Feature',
        x='Standardized_Coefficient',
        hue='Model',
        palette=['#1f77b4', '#ff7f0e']
    )
    plt.axvline(0, color='black', linewidth=1)
    plt.title("Comparison of Standardized Linear Regression Coefficients (Weights)", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Standardized Coefficient Weight (Effect of 1 Std Dev)", fontsize=11)
    plt.ylabel("Engineered Feature", fontsize=11)
    plt.tight_layout()
    plt.savefig(fig_path5, dpi=300)
    plt.close()
    print(f"Saved: {fig_path5.name}")

if __name__ == "__main__":
    generate_visualizations()
