"""
Phase 9 Task 3: Calculate Final Evaluation Metrics
Calculates MAE, MSE, RMSE, and R2 score for all trained models on the untouched test dataset.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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

def calculate_final_metrics():
    print("=" * 75)
    print("PHASE 9 - TASK 3: FINAL METRICS CALCULATION (MAE, MSE, RMSE, R2)")
    print("=" * 75)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)

    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    print(f"Test Set Loaded: {len(test_df):,} rows (Untouched prospective evaluation period)")

    # 2. Models to evaluate
    models_dir = PROJECT_ROOT / "saved_models"
    model_entries = [
        ('Linear Regression', 'linear_regression_dc.pkl', 'linear_regression_ac.pkl'),
        ('Ridge Regression', 'ridge_regression_dc.pkl', 'ridge_regression_ac.pkl'),
        ('Random Forest', 'random_forest_dc.pkl', 'random_forest_ac.pkl'),
        ('Dummy Regressor', 'dummy_regressor_dc.pkl', 'dummy_regressor_ac.pkl'),
    ]

    dc_results = []
    ac_results = []
    all_results = []

    # 3. Calculate DC Metrics
    for name, dc_file, ac_file in model_entries:
        model_dc = joblib.load(models_dir / dc_file)
        y_pred_dc = model_dc.predict(X_test_dc)

        mae_dc = mean_absolute_error(y_test_dc, y_pred_dc)
        mse_dc = mean_squared_error(y_test_dc, y_pred_dc)
        rmse_dc = np.sqrt(mse_dc)
        r2_dc = r2_score(y_test_dc, y_pred_dc)

        res_dc = {
            'Model': name,
            'Target': TARGET_DC,
            'MAE': round(mae_dc, 4),
            'MSE': round(mse_dc, 4),
            'RMSE': round(rmse_dc, 4),
            'R2': round(r2_dc, 4)
        }
        dc_results.append(res_dc)
        all_results.append(res_dc)

        # Calculate AC Metrics
        model_ac = joblib.load(models_dir / ac_file)
        y_pred_ac = model_ac.predict(X_test_ac)

        mae_ac = mean_absolute_error(y_test_ac, y_pred_ac)
        mse_ac = mean_squared_error(y_test_ac, y_pred_ac)
        rmse_ac = np.sqrt(mse_ac)
        r2_ac = r2_score(y_test_ac, y_pred_ac)

        res_ac = {
            'Model': name,
            'Target': TARGET_AC,
            'MAE': round(mae_ac, 4),
            'MSE': round(mse_ac, 4),
            'RMSE': round(rmse_ac, 4),
            'R2': round(r2_ac, 4)
        }
        ac_results.append(res_ac)
        all_results.append(res_ac)

    df_dc = pd.DataFrame(dc_results)
    df_ac = pd.DataFrame(ac_results)
    df_all = pd.DataFrame(all_results)

    print("\n" + "=" * 60)
    print("DC_POWER Evaluation Table (Target: DC_POWER_KW)")
    print("=" * 60)
    print(df_dc[['Model', 'MAE', 'MSE', 'RMSE', 'R2']].to_string(index=False))

    print("\n" + "=" * 60)
    print("AC_POWER Evaluation Table (Target: AC_POWER)")
    print("=" * 60)
    print(df_ac[['Model', 'MAE', 'MSE', 'RMSE', 'R2']].to_string(index=False))

    # Save to data/processed/final_model_evaluation.csv
    out_csv = PROJECT_ROOT / "data" / "processed" / "final_model_evaluation.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"\nFinal evaluation metrics saved to: {out_csv}")

    return df_dc, df_ac

if __name__ == "__main__":
    calculate_final_metrics()
