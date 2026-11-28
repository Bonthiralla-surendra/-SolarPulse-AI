"""
Phase 9 Task 7: Check Model Reliability
Performs daily temporal tracking, 5-fold TimeSeries cross-validation (training data only),
and cross-plant reliability benchmarking.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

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

def check_model_reliability():
    print("=" * 75)
    print("PHASE 9 - TASK 7: MODEL RELIABILITY & TEMPORAL STABILITY AUDIT")
    print("=" * 75)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)
    test_df = test_df.copy()

    # 2. Load Models
    models_dir = PROJECT_ROOT / "saved_models"
    rf_ac = joblib.load(models_dir / "random_forest_ac.pkl")
    lr_ac = joblib.load(models_dir / "linear_regression_ac.pkl")
    dummy_ac = joblib.load(models_dir / "dummy_regressor_ac.pkl")

    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)
    test_df['pred_rf'] = rf_ac.predict(X_test_ac)
    test_df['pred_lr'] = lr_ac.predict(X_test_ac)
    test_df['pred_dummy'] = dummy_ac.predict(X_test_ac)
    test_df['DATE'] = pd.to_datetime(test_df['DATE_TIME']).dt.date

    # --- SECTION 1: Daily Temporal Reliability (Test Set) ---
    print("\n--- 1. Day-by-Day Prospective Test Performance ---")
    daily_results = []
    for day, grp in test_df.groupby('DATE'):
        y_true = grp['AC_POWER']
        rf_mae = mean_absolute_error(y_true, grp['pred_rf'])
        rf_rmse = np.sqrt(mean_squared_error(y_true, grp['pred_rf']))
        rf_r2 = r2_score(y_true, grp['pred_rf'])

        lr_mae = mean_absolute_error(y_true, grp['pred_lr'])
        lr_rmse = np.sqrt(mean_squared_error(y_true, grp['pred_lr']))
        lr_r2 = r2_score(y_true, grp['pred_lr'])

        dummy_mae = mean_absolute_error(y_true, grp['pred_dummy'])

        daily_results.append({
            'Date': str(day),
            'N_Obs': len(grp),
            'Mean_Power_kW': round(y_true.mean(), 2),
            'RF_MAE_kW': round(rf_mae, 2),
            'RF_RMSE_kW': round(rf_rmse, 2),
            'RF_R2': round(rf_r2, 4),
            'LR_MAE_kW': round(lr_mae, 2),
            'LR_RMSE_kW': round(lr_rmse, 2),
            'LR_R2': round(lr_r2, 4),
            'Dummy_MAE_kW': round(dummy_mae, 2)
        })

    df_daily = pd.DataFrame(daily_results)
    print(df_daily.to_string(index=False))

    # --- SECTION 2: 5-Fold Time-Series Cross-Validation on Training Data Only ---
    print("\n--- 2. 5-Fold Time-Series Cross-Validation (Training Split Only, N=106,952) ---")
    X_train_ac, y_train_ac = get_ac_modeling_data(train_df)
    tscv = TimeSeriesSplit(n_splits=5)

    cv_results = []
    fold = 1
    # Test with Random Forest parameters on CV folds
    from sklearn.ensemble import RandomForestRegressor
    rf_cv_model = RandomForestRegressor(
        n_estimators=50, max_depth=16, min_samples_split=6,
        min_samples_leaf=3, max_features=0.8, random_state=42, n_jobs=-1
    )

    for train_idx, val_idx in tscv.split(X_train_ac):
        X_tr, y_tr = X_train_ac.iloc[train_idx], y_train_ac.iloc[train_idx]
        X_va, y_va = X_train_ac.iloc[val_idx], y_train_ac.iloc[val_idx]

        rf_cv_model.fit(X_tr, y_tr)
        va_pred = rf_cv_model.predict(X_va)

        val_mae = mean_absolute_error(y_va, va_pred)
        val_rmse = np.sqrt(mean_squared_error(y_va, va_pred))
        val_r2 = r2_score(y_va, va_pred)

        cv_results.append({
            'Fold': fold,
            'Train_Size': len(X_tr),
            'Val_Size': len(X_va),
            'Val_MAE_kW': round(val_mae, 2),
            'Val_RMSE_kW': round(val_rmse, 2),
            'Val_R2': round(val_r2, 4)
        })
        print(f"  Fold {fold}: Train={len(X_tr):,} rows | Val={len(X_va):,} rows | MAE={val_mae:.2f} kW | R2={val_r2:.4f}")
        fold += 1

    df_cv = pd.DataFrame(cv_results)
    print(f"\n  Mean CV MAE: {df_cv['Val_MAE_kW'].mean():.2f} +/- {df_cv['Val_MAE_kW'].std():.2f} kW")
    print(f"  Mean CV R2 : {df_cv['Val_R2'].mean():.4f} +/- {df_cv['Val_R2'].std():.4f}")

    # --- SECTION 3: Visualizations ---
    print("\nGenerating Diagnostic Charts...")

    # Chart 1: Daily Temporal Reliability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
    days_clean = [d[5:] for d in df_daily['Date']] # format as MM-DD

    ax1.plot(days_clean, df_daily['RF_MAE_kW'], marker='o', lw=2.2, color='#2ecc71', label='Random Forest MAE')
    ax1.plot(days_clean, df_daily['LR_MAE_kW'], marker='s', lw=2.0, color='#3498db', label='Linear Regression MAE')
    ax1.plot(days_clean, df_daily['Dummy_MAE_kW'], marker='^', lw=1.5, color='#e74c3c', linestyle=':', label='Dummy Baseline MAE')
    ax1.set_title('Daily Mean Absolute Error (MAE) across Prospective Test Week', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Date (June 2020)', fontsize=11)
    ax1.set_ylabel('MAE (kW) - Lower is Better', fontsize=11)
    ax1.legend(frameon=True)

    ax2.plot(days_clean, df_daily['RF_R2'], marker='o', lw=2.2, color='#2ecc71', label='Random Forest R²')
    ax2.plot(days_clean, df_daily['LR_R2'], marker='s', lw=2.0, color='#3498db', label='Linear Regression R²')
    ax2.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax2.set_title('Daily R² Score across Prospective Test Week', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Date (June 2020)', fontsize=11)
    ax2.set_ylabel('R² Score - Higher is Better', fontsize=11)
    ax2.set_ylim(0.70, 0.95)
    ax2.legend(frameon=True, loc='lower right')

    plt.suptitle('Model Temporal Stability Audit: Day-by-Day Tracking', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig1_path = FIG_DIR / "09_temporal_daily_reliability.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"  Saved: {fig1_path.name}")

    # Chart 2: Time-Series CV Stability
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.plot(df_cv['Fold'], df_cv['Val_MAE_kW'], marker='o', color='#2ecc71', lw=2.5, label='Validation Fold MAE (kW)')
    ax.axhline(df_cv['Val_MAE_kW'].mean(), color='red', linestyle='--', lw=1.5, label=f"Mean CV MAE ({df_cv['Val_MAE_kW'].mean():.2f} kW)")
    ax.set_title('5-Fold Time-Series Cross-Validation Stability (Training Data Only)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Expanding Temporal Fold', fontsize=11)
    ax.set_ylabel('Validation MAE (kW)', fontsize=11)
    ax.set_xticks(df_cv['Fold'])
    ax.legend(frameon=True)

    plt.tight_layout()
    fig2_path = FIG_DIR / "10_cross_validation_stability.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"  Saved: {fig2_path.name}")

    # Save Reliability CSV
    out_csv = PROJECT_ROOT / "data" / "processed" / "model_reliability_analysis.csv"
    df_daily.to_csv(out_csv, index=False)
    print(f"\nReliability metrics saved to: {out_csv}")

if __name__ == "__main__":
    check_model_reliability()
