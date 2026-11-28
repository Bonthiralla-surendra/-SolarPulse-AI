"""
Phase 8 Task 8: Model Comparison Visualizations
Generates high-resolution comparative diagnostic plots and metric benchmarks.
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

# Styling setup
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "phase8"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def generate_visualizations():
    print("=" * 70)
    print("TASK 8: GENERATING PHASE 8 VISUALIZATION SUITE")
    print("=" * 70)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)

    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    # 2. Load Models
    models_dir = PROJECT_ROOT / "saved_models"
    lr_dc = joblib.load(models_dir / "linear_regression_dc.pkl")
    lr_ac = joblib.load(models_dir / "linear_regression_ac.pkl")
    ridge_dc = joblib.load(models_dir / "ridge_regression_dc.pkl")
    ridge_ac = joblib.load(models_dir / "ridge_regression_ac.pkl")
    rf_dc = joblib.load(models_dir / "random_forest_dc.pkl")
    rf_ac = joblib.load(models_dir / "random_forest_ac.pkl")
    dummy_dc = joblib.load(models_dir / "dummy_regressor_dc.pkl")
    dummy_ac = joblib.load(models_dir / "dummy_regressor_ac.pkl")

    # 3. Load Comparison CSV
    csv_path = PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"
    comp_df = pd.read_csv(csv_path)

    # -------------------------------------------------------------
    # Plot 1: MAE Comparison
    # -------------------------------------------------------------
    print("Generating Chart 1: MAE Comparison...")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    palette = {'Linear Regression': '#3498db', 'Ridge Regression': '#9b59b6', 'Random Forest': '#2ecc71', 'Dummy Regressor': '#e74c3c'}
    
    sns.barplot(data=comp_df, x='Target', y='Test_MAE', hue='Model', palette=palette, ax=ax)
    ax.set_title('Test Mean Absolute Error (MAE) Comparison across Models', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Test MAE (kW) - Lower is Better', fontsize=12)
    ax.set_xlabel('Prediction Target', fontsize=12)
    ax.legend(title='Model Family', frameon=True)
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(f'{height:.1f} kW',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=10, xytext=(0, 3),
                        textcoords='offset points', fontweight='semibold')
    
    plt.tight_layout()
    fig1_path = FIG_DIR / "01_mae_comparison.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # -------------------------------------------------------------
    # Plot 2: RMSE Comparison
    # -------------------------------------------------------------
    print("Generating Chart 2: RMSE Comparison...")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sns.barplot(data=comp_df, x='Target', y='Test_RMSE', hue='Model', palette=palette, ax=ax)
    ax.set_title('Test Root Mean Squared Error (RMSE) Comparison across Models', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Test RMSE (kW) - Lower is Better', fontsize=12)
    ax.set_xlabel('Prediction Target', fontsize=12)
    ax.legend(title='Model Family', frameon=True)

    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(f'{height:.1f} kW',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=10, xytext=(0, 3),
                        textcoords='offset points', fontweight='semibold')

    plt.tight_layout()
    fig2_path = FIG_DIR / "02_rmse_comparison.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # -------------------------------------------------------------
    # Plot 3: R2 Score Comparison
    # -------------------------------------------------------------
    print("Generating Chart 3: R2 Score Comparison...")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sns.barplot(data=comp_df, x='Target', y='Test_R2', hue='Model', palette=palette, ax=ax)
    ax.set_title('Test R² Score (Coefficient of Determination) Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Test R² Score - Higher is Better', fontsize=12)
    ax.set_xlabel('Prediction Target', fontsize=12)
    ax.set_ylim(-0.1, 1.05)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.legend(title='Model Family', frameon=True, loc='lower right')

    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height):
            y_pos = height if height >= 0 else 0.02
            va = 'bottom' if height >= 0 else 'top'
            ax.annotate(f'{height:.4f}',
                        (p.get_x() + p.get_width() / 2., y_pos),
                        ha='center', va=va, fontsize=10, xytext=(0, 4 if height >= 0 else -12),
                        textcoords='offset points', fontweight='semibold')

    plt.tight_layout()
    fig3_path = FIG_DIR / "03_r2_comparison.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"  Saved: {fig3_path.name}")

    # -------------------------------------------------------------
    # Plot 4: Actual vs Predicted Comparison Subplots (DC Power)
    # -------------------------------------------------------------
    print("Generating Chart 4: Actual vs Predicted Multi-Panel Scatter Plots...")
    # Generate sample of test points for clean rendering (sample 2,500 points)
    sample_indices = np.random.RandomState(42).choice(len(X_test_dc), size=2500, replace=False)
    X_sample_dc = X_test_dc.iloc[sample_indices]
    y_sample_dc = y_test_dc.iloc[sample_indices]

    preds = {
        'Linear Regression': lr_dc.predict(X_sample_dc),
        'Ridge Regression': ridge_dc.predict(X_sample_dc),
        'Random Forest': rf_dc.predict(X_sample_dc),
        'Dummy Regressor': dummy_dc.predict(X_sample_dc)
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    axes = axes.flatten()

    for idx, (m_name, pred_vals) in enumerate(preds.items()):
        ax = axes[idx]
        ax.scatter(y_sample_dc, pred_vals, alpha=0.3, s=15, color=palette[m_name], edgecolors='none')
        ax.plot([0, 1100], [0, 1100], 'r--', lw=1.5, label='Ideal 1:1 Line')
        ax.set_title(f'{m_name} (DC Power)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual DC Power (kW)', fontsize=10)
        ax.set_ylabel('Predicted DC Power (kW)', fontsize=10)
        ax.set_xlim(-50, 1100)
        ax.set_ylim(-100, 1100)
        ax.legend(loc='upper left', frameon=True)

    plt.suptitle('Actual vs Predicted DC Power on Test Set (N=2,500 sample)', fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig4_path = FIG_DIR / "04_actual_vs_predicted_comparison.png"
    plt.savefig(fig4_path)
    plt.close()
    print(f"  Saved: {fig4_path.name}")

    # -------------------------------------------------------------
    # Plot 5: DC vs AC Performance Comparison
    # -------------------------------------------------------------
    print("Generating Chart 5: Model Performance Comparison for DC vs AC Power...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # MAE Comparison
    sns.barplot(data=comp_df, x='Model', y='Test_MAE', hue='Target', palette=['#16a085', '#2980b9'], ax=ax1)
    ax1.set_title('Test MAE: DC Power vs. AC Power', fontsize=12, fontweight='bold')
    ax1.set_ylabel('MAE (kW) - Lower is Better', fontsize=11)
    ax1.set_xlabel('Model Architecture', fontsize=11)
    ax1.tick_params(axis='x', rotation=20)
    ax1.legend(title='Target')

    # R2 Comparison
    sns.barplot(data=comp_df, x='Model', y='Test_R2', hue='Target', palette=['#16a085', '#2980b9'], ax=ax2)
    ax2.set_title('Test R² Score: DC Power vs. AC Power', fontsize=12, fontweight='bold')
    ax2.set_ylabel('R² Score - Higher is Better', fontsize=11)
    ax2.set_xlabel('Model Architecture', fontsize=11)
    ax2.set_ylim(-0.1, 1.05)
    ax2.axhline(0, color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    ax2.tick_params(axis='x', rotation=20)
    ax2.legend(title='Target', loc='lower right')

    plt.suptitle('Cross-Target Performance Benchmark (DC vs. AC Output)', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig5_path = FIG_DIR / "05_dc_vs_ac_performance_comparison.png"
    plt.savefig(fig5_path)
    plt.close()
    print(f"  Saved: {fig5_path.name}")

    print("\nAll 5 figures generated successfully in docs/figures/phase8/")

if __name__ == "__main__":
    generate_visualizations()
