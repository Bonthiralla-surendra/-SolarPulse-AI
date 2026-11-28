"""
Phase 8 Task 4: Ridge Regression Model Training
Trains regularized Ridge Regression models using Scikit-learn Pipeline and Cross-Validation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    split_chronological_data,
    get_dc_modeling_data,
    get_ac_modeling_data,
    INPUT_FEATURES,
    TARGET_DC,
    TARGET_AC
)

def train_ridge_models():
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    print(f"Loading featured dataset from: {data_path.name}")
    df = pd.read_csv(data_path)

    # 1. Chronological Split
    train_df, test_df = split_chronological_data(df)
    
    # 2. Extract Data Splits
    X_train_dc, y_train_dc = get_dc_modeling_data(train_df)
    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)
    
    X_train_ac, y_train_ac = get_ac_modeling_data(train_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    # 3. Define Ridge Pipeline with StandardScaler
    base_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])

    # 4. Alpha Search Grid (evaluated strictly on Training data using TimeSeriesSplit)
    alpha_grid = {'ridge__alpha': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]}
    tscv = TimeSeriesSplit(n_splits=5)

    print("\n" + "=" * 70)
    print("TASK 4: TRAINING RIDGE REGRESSION (L2 REGULARIZATION)")
    print("=" * 70)

    # --- MODEL 1: DC POWER ---
    print("\n>>> Tuning and Training Ridge Regression for DC_POWER_KW...")
    grid_dc = GridSearchCV(
        base_pipeline,
        param_grid=alpha_grid,
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )
    grid_dc.fit(X_train_dc, y_train_dc)
    best_ridge_dc = grid_dc.best_estimator_
    best_alpha_dc = grid_dc.best_params_['ridge__alpha']
    print(f"  Best Alpha for DC Power: {best_alpha_dc}")

    # Evaluate DC Model on Train and Test
    y_pred_train_dc = best_ridge_dc.predict(X_train_dc)
    y_pred_test_dc = best_ridge_dc.predict(X_test_dc)

    train_mae_dc = mean_absolute_error(y_train_dc, y_pred_train_dc)
    train_rmse_dc = np.sqrt(mean_squared_error(y_train_dc, y_pred_train_dc))
    train_r2_dc = r2_score(y_train_dc, y_pred_train_dc)

    test_mae_dc = mean_absolute_error(y_test_dc, y_pred_test_dc)
    test_rmse_dc = np.sqrt(mean_squared_error(y_test_dc, y_pred_test_dc))
    test_r2_dc = r2_score(y_test_dc, y_pred_test_dc)

    print(f"  [Train] MAE: {train_mae_dc:.4f} kW | RMSE: {train_rmse_dc:.4f} kW | R2: {train_r2_dc:.4f}")
    print(f"  [Test]  MAE: {test_mae_dc:.4f} kW | RMSE: {test_rmse_dc:.4f} kW | R2: {test_r2_dc:.4f}")

    # --- MODEL 2: AC POWER ---
    print("\n>>> Tuning and Training Ridge Regression for AC_POWER...")
    grid_ac = GridSearchCV(
        base_pipeline,
        param_grid=alpha_grid,
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1
    )
    grid_ac.fit(X_train_ac, y_train_ac)
    best_ridge_ac = grid_ac.best_estimator_
    best_alpha_ac = grid_ac.best_params_['ridge__alpha']
    print(f"  Best Alpha for AC Power: {best_alpha_ac}")

    # Evaluate AC Model on Train and Test
    y_pred_train_ac = best_ridge_ac.predict(X_train_ac)
    y_pred_test_ac = best_ridge_ac.predict(X_test_ac)

    train_mae_ac = mean_absolute_error(y_train_ac, y_pred_train_ac)
    train_rmse_ac = np.sqrt(mean_squared_error(y_train_ac, y_pred_train_ac))
    train_r2_ac = r2_score(y_train_ac, y_pred_train_ac)

    test_mae_ac = mean_absolute_error(y_test_ac, y_pred_test_ac)
    test_rmse_ac = np.sqrt(mean_squared_error(y_test_ac, y_pred_test_ac))
    test_r2_ac = r2_score(y_test_ac, y_pred_test_ac)

    print(f"  [Train] MAE: {train_mae_ac:.4f} kW | RMSE: {train_rmse_ac:.4f} kW | R2: {train_r2_ac:.4f}")
    print(f"  [Test]  MAE: {test_mae_ac:.4f} kW | RMSE: {test_rmse_ac:.4f} kW | R2: {test_r2_ac:.4f}")

    # 5. Save Trained Pipelines
    save_dir = PROJECT_ROOT / "saved_models"
    save_dir.mkdir(exist_ok=True)
    dc_model_path = save_dir / "ridge_regression_dc.pkl"
    ac_model_path = save_dir / "ridge_regression_ac.pkl"

    joblib.dump(best_ridge_dc, dc_model_path)
    joblib.dump(best_ridge_ac, ac_model_path)

    print("\n--- Model Serialization Complete ---")
    print(f"  Saved DC Ridge Pipeline: {dc_model_path.name}")
    print(f"  Saved AC Ridge Pipeline: {ac_model_path.name}")

    # Display Learned Coefficients vs Features
    scaler_dc = best_ridge_dc.named_steps['scaler']
    ridge_dc = best_ridge_dc.named_steps['ridge']
    coef_df = pd.DataFrame({
        'Feature': INPUT_FEATURES,
        'Ridge_DC_Coef': ridge_dc.coef_,
        'Ridge_AC_Coef': best_ridge_ac.named_steps['ridge'].coef_
    })
    print("\n--- Standardized Feature Coefficients ---")
    print(coef_df.to_string(index=False))

    return {
        'dc': {
            'best_alpha': best_alpha_dc,
            'train_metrics': {'MAE': train_mae_dc, 'RMSE': train_rmse_dc, 'R2': train_r2_dc},
            'test_metrics': {'MAE': test_mae_dc, 'RMSE': test_rmse_dc, 'R2': test_r2_dc}
        },
        'ac': {
            'best_alpha': best_alpha_ac,
            'train_metrics': {'MAE': train_mae_ac, 'RMSE': train_rmse_ac, 'R2': train_r2_ac},
            'test_metrics': {'MAE': test_mae_ac, 'RMSE': test_rmse_ac, 'R2': test_r2_ac}
        }
    }

if __name__ == "__main__":
    train_ridge_models()
