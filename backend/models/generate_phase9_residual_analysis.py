"""
Phase 9 Task 5: Residual Analysis
Computes residual distributions, heteroscedasticity, temporal patterns, and Q-Q normality.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    split_chronological_data,
    get_ac_modeling_data,
    TARGET_AC
)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "phase9"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def perform_residual_analysis():
    print("=" * 75)
    print("PHASE 9 - TASK 5: IN-DEPTH RESIDUAL ANALYSIS")
    print("=" * 75)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)

    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)
    test_dates = pd.to_datetime(test_df['DATE_TIME'])

    # 2. Load Models
    models_dir = PROJECT_ROOT / "saved_models"
    rf_ac = joblib.load(models_dir / "random_forest_ac.pkl")
    lr_ac = joblib.load(models_dir / "linear_regression_ac.pkl")

    # 3. Compute Residuals: e = y_true - y_pred
    y_pred_rf = rf_ac.predict(X_test_ac)
    y_pred_lr = lr_ac.predict(X_test_ac)

    res_rf = y_test_ac.values - y_pred_rf
    res_lr = y_test_ac.values - y_pred_lr

    # 4. Statistical Summary
    stats_data = [
        {
            'Model': 'Random Forest (AC)',
            'Mean_Residual': np.mean(res_rf),
            'Std_Residual': np.std(res_rf),
            'Median_Residual': np.median(res_rf),
            'Min_Residual (Underprediction)': np.min(res_rf),
            'Max_Residual (Overprediction)': np.max(res_rf),
            'Skewness': stats.skew(res_rf),
            'Kurtosis': stats.kurtosis(res_rf)
        },
        {
            'Model': 'Linear Regression (AC)',
            'Mean_Residual': np.mean(res_lr),
            'Std_Residual': np.std(res_lr),
            'Median_Residual': np.median(res_lr),
            'Min_Residual (Underprediction)': np.min(res_lr),
            'Max_Residual (Overprediction)': np.max(res_lr),
            'Skewness': stats.skew(res_lr),
            'Kurtosis': stats.kurtosis(res_lr)
        }
    ]
    df_stats = pd.DataFrame(stats_data)
    print("\n--- Residual Statistical Properties ---")
    print(df_stats.to_string(index=False))

    # Sample for scatter plots
    np.random.seed(42)
    sample_idx = np.random.choice(len(res_rf), size=4000, replace=False)

    # -------------------------------------------------------------
    # Plot 1: Residual Distribution Histogram & KDE
    # -------------------------------------------------------------
    print("\nGenerating Chart 1: Residual Distribution Histogram & KDE...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    sns.histplot(res_rf, bins=60, kde=True, color='#2ecc71', ax=ax1, stat='density')
    ax1.axvline(0, color='red', linestyle='--', lw=1.5, label='Zero Error')
    ax1.set_title(f'Random Forest Residuals\nMean: {np.mean(res_rf):.2f} kW, Std: {np.std(res_rf):.2f} kW', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Residual (Actual - Predicted) [kW]', fontsize=11)
    ax1.set_xlim(-400, 400)
    ax1.legend()

    sns.histplot(res_lr, bins=60, kde=True, color='#3498db', ax=ax2, stat='density')
    ax2.axvline(0, color='red', linestyle='--', lw=1.5, label='Zero Error')
    ax2.set_title(f'Linear Regression Residuals\nMean: {np.mean(res_lr):.2f} kW, Std: {np.std(res_lr):.2f} kW', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Residual (Actual - Predicted) [kW]', fontsize=11)
    ax2.set_xlim(-400, 400)
    ax2.legend()

    plt.suptitle('Residual Distribution Histograms on Test Set', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig1_path = FIG_DIR / "04_residual_distribution_hist.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # -------------------------------------------------------------
    # Plot 2: Residuals vs Predicted Values
    # -------------------------------------------------------------
    print("Generating Chart 2: Residuals vs. Predicted Values...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    ax1.scatter(y_pred_rf[sample_idx], res_rf[sample_idx], color='#2ecc71', alpha=0.3, s=15, edgecolors='none')
    ax1.axhline(0, color='red', linestyle='--', lw=1.5)
    ax1.set_title('Random Forest: Residuals vs. Predicted AC Power', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Predicted AC Power (kW)', fontsize=11)
    ax1.set_ylabel('Residual (Actual - Predicted) [kW]', fontsize=11)
    ax1.set_ylim(-450, 450)

    ax2.scatter(y_pred_lr[sample_idx], res_lr[sample_idx], color='#3498db', alpha=0.3, s=15, edgecolors='none')
    ax2.axhline(0, color='red', linestyle='--', lw=1.5)
    ax2.set_title('Linear Regression: Residuals vs. Predicted AC Power', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Predicted AC Power (kW)', fontsize=11)
    ax2.set_ylabel('Residual (Actual - Predicted) [kW]', fontsize=11)
    ax2.set_ylim(-450, 450)

    plt.suptitle('Residuals vs. Predicted Diagnostic (Heteroscedasticity Analysis)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig2_path = FIG_DIR / "05_residuals_vs_predicted.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # -------------------------------------------------------------
    # Plot 3: Residuals vs. Time
    # -------------------------------------------------------------
    print("Generating Chart 3: Residuals vs. Time across 7 Test Days...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), dpi=300, sharex=True)

    ax1.scatter(test_dates.iloc[sample_idx], res_rf[sample_idx], color='#2ecc71', alpha=0.35, s=12, edgecolors='none')
    ax1.axhline(0, color='red', linestyle='--', lw=1.5)
    ax1.set_title('Random Forest: Test Residuals across Chronological Test Week', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Residual [kW]', fontsize=11)
    ax1.set_ylim(-450, 450)

    ax2.scatter(test_dates.iloc[sample_idx], res_lr[sample_idx], color='#3498db', alpha=0.35, s=12, edgecolors='none')
    ax2.axhline(0, color='red', linestyle='--', lw=1.5)
    ax2.set_title('Linear Regression: Test Residuals across Chronological Test Week', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Residual [kW]', fontsize=11)
    ax2.set_xlabel('Date and Time (June 11 - June 17, 2020)', fontsize=11)
    ax2.set_ylim(-450, 450)

    plt.suptitle('Temporal Residual Tracking across Prospective Week', fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig3_path = FIG_DIR / "06_residuals_vs_time.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"  Saved: {fig3_path.name}")

    # -------------------------------------------------------------
    # Plot 4: Q-Q Plot of Residuals
    # -------------------------------------------------------------
    print("Generating Chart 4: Normal Q-Q Plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    stats.probplot(res_rf, dist="norm", plot=ax1)
    ax1.get_lines()[0].set_color('#2ecc71')
    ax1.get_lines()[0].set_markersize(2)
    ax1.get_lines()[0].set_alpha(0.3)
    ax1.set_title('Random Forest Residual Q-Q Plot', fontsize=12, fontweight='bold')

    stats.probplot(res_lr, dist="norm", plot=ax2)
    ax2.get_lines()[0].set_color('#3498db')
    ax2.get_lines()[0].set_markersize(2)
    ax2.get_lines()[0].set_alpha(0.3)
    ax2.set_title('Linear Regression Residual Q-Q Plot', fontsize=12, fontweight='bold')

    plt.suptitle('Normal Q-Q Plot of Residuals (Testing Normality of Errors)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig4_path = FIG_DIR / "07_residual_qq_plot.png"
    plt.savefig(fig4_path)
    plt.close()
    print(f"  Saved: {fig4_path.name}")

    # Save residual summary metrics
    out_csv = PROJECT_ROOT / "data" / "processed" / "residual_analysis_summary.csv"
    df_stats.to_csv(out_csv, index=False)
    print(f"\nResidual statistical metrics saved to: {out_csv}")

if __name__ == "__main__":
    perform_residual_analysis()
