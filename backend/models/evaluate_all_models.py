"""
Phase 8 Task 7: Comprehensive Model Comparison
Evaluates Linear Regression, Ridge Regression, Random Forest, and Dummy Regressor
on the exact same prospective test dataset.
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

def evaluate_and_compare_models():
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    print(f"Loading featured dataset from: {data_path.name}")
    df = pd.read_csv(data_path)

    # 1. Chronological Split
    train_df, test_df = split_chronological_data(df)

    # 2. Extract Data Matrices
    X_train_dc, y_train_dc = get_dc_modeling_data(train_df)
    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)

    X_train_ac, y_train_ac = get_ac_modeling_data(train_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    # 3. Model Registry Paths
    models_dir = PROJECT_ROOT / "saved_models"
    
    model_configs = [
        {
            'name': 'Linear Regression',
            'dc_file': 'linear_regression_dc.pkl',
            'ac_file': 'linear_regression_ac.pkl'
        },
        {
            'name': 'Ridge Regression',
            'dc_file': 'ridge_regression_dc.pkl',
            'ac_file': 'ridge_regression_ac.pkl'
        },
        {
            'name': 'Random Forest',
            'dc_file': 'random_forest_dc.pkl',
            'ac_file': 'random_forest_ac.pkl'
        },
        {
            'name': 'Dummy Regressor',
            'dc_file': 'dummy_regressor_dc.pkl',
            'ac_file': 'dummy_regressor_ac.pkl'
        }
    ]

    print("\n" + "=" * 75)
    print("TASK 7: COMPREHENSIVE MODEL EVALUATION ON UNSEEN TEST SET (N = 29,524)")
    print("=" * 75)

    results = []

    # Evaluate DC Models
    for cfg in model_configs:
        model_path = models_dir / cfg['dc_file']
        model = joblib.load(model_path)
        
        y_pred_test = model.predict(X_test_dc)
        y_pred_train = model.predict(X_train_dc)
        
        test_mae = mean_absolute_error(y_test_dc, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test_dc, y_pred_test))
        test_r2 = r2_score(y_test_dc, y_pred_test)
        
        train_mae = mean_absolute_error(y_train_dc, y_pred_train)
        train_rmse = np.sqrt(mean_squared_error(y_train_dc, y_pred_train))
        train_r2 = r2_score(y_train_dc, y_pred_train)

        results.append({
            'Model': cfg['name'],
            'Target': TARGET_DC,
            'Train_MAE': round(train_mae, 4),
            'Train_RMSE': round(train_rmse, 4),
            'Train_R2': round(train_r2, 4),
            'Test_MAE': round(test_mae, 4),
            'Test_RMSE': round(test_rmse, 4),
            'Test_R2': round(test_r2, 4)
        })

    # Evaluate AC Models
    for cfg in model_configs:
        model_path = models_dir / cfg['ac_file']
        model = joblib.load(model_path)
        
        y_pred_test = model.predict(X_test_ac)
        y_pred_train = model.predict(X_train_ac)
        
        test_mae = mean_absolute_error(y_test_ac, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test_ac, y_pred_test))
        test_r2 = r2_score(y_test_ac, y_pred_test)
        
        train_mae = mean_absolute_error(y_train_ac, y_pred_train)
        train_rmse = np.sqrt(mean_squared_error(y_train_ac, y_pred_train))
        train_r2 = r2_score(y_train_ac, y_pred_train)

        results.append({
            'Model': cfg['name'],
            'Target': TARGET_AC,
            'Train_MAE': round(train_mae, 4),
            'Train_RMSE': round(train_rmse, 4),
            'Train_R2': round(train_r2, 4),
            'Test_MAE': round(test_mae, 4),
            'Test_RMSE': round(test_rmse, 4),
            'Test_R2': round(test_r2, 4)
        })

    comparison_df = pd.DataFrame(results)

    # Separate tables for DC and AC
    dc_table = comparison_df[comparison_df['Target'] == TARGET_DC][['Model', 'Target', 'Test_MAE', 'Test_RMSE', 'Test_R2']]
    ac_table = comparison_df[comparison_df['Target'] == TARGET_AC][['Model', 'Target', 'Test_MAE', 'Test_RMSE', 'Test_R2']]

    print("\n>>> DC_POWER_KW MODEL PERFORMANCE (TEST SET):")
    print(dc_table.to_string(index=False))

    print("\n>>> AC_POWER MODEL PERFORMANCE (TEST SET):")
    print(ac_table.to_string(index=False))

    # Save comparison dataframe to CSV
    output_csv = PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"
    comparison_df.to_csv(output_csv, index=False)
    print(f"\nSaved comparison results to: {output_csv}")

    return comparison_df

if __name__ == "__main__":
    evaluate_and_compare_models()
