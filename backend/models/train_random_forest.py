"""
Phase 8 Task 5: Random Forest Regression Model Training
Trains ensemble Decision Forest models for non-linear power prediction.
"""

import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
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

def train_random_forest_models():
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

    # Hyperparameter configuration
    # n_estimators=100: Ensemble of 100 decorrelated trees
    # max_depth=16: Limits tree complexity to prevent overfitting
    # min_samples_split=6: Prevents splitting small clusters
    # min_samples_leaf=3: Ensures leaves average at least 3 samples to smooth noise
    # max_features=0.8: Randomly considers 80% of features at each split to decorrelate trees
    rf_params = {
        'n_estimators': 100,
        'max_depth': 16,
        'min_samples_split': 6,
        'min_samples_leaf': 3,
        'max_features': 0.8,
        'random_state': 42,
        'n_jobs': -1
    }

    print("\n" + "=" * 70)
    print("TASK 5: TRAINING RANDOM FOREST REGRESSION (NON-LINEAR ENSEMBLE)")
    print("=" * 70)
    print(f"Configured Hyperparameters:")
    for k, v in rf_params.items():
        print(f"  {k}: {v}")

    # --- MODEL 1: DC POWER ---
    print("\n>>> Training Random Forest for DC_POWER_KW...")
    t0 = time.time()
    rf_dc = RandomForestRegressor(**rf_params)
    rf_dc.fit(X_train_dc, y_train_dc)
    t_dc = time.time() - t0
    print(f"  DC Training completed in {t_dc:.2f} seconds.")

    y_pred_train_dc = rf_dc.predict(X_train_dc)
    y_pred_test_dc = rf_dc.predict(X_test_dc)

    train_mae_dc = mean_absolute_error(y_train_dc, y_pred_train_dc)
    train_rmse_dc = np.sqrt(mean_squared_error(y_train_dc, y_pred_train_dc))
    train_r2_dc = r2_score(y_train_dc, y_pred_train_dc)

    test_mae_dc = mean_absolute_error(y_test_dc, y_pred_test_dc)
    test_rmse_dc = np.sqrt(mean_squared_error(y_test_dc, y_pred_test_dc))
    test_r2_dc = r2_score(y_test_dc, y_pred_test_dc)

    print(f"  [Train] MAE: {train_mae_dc:.4f} kW | RMSE: {train_rmse_dc:.4f} kW | R2: {train_r2_dc:.4f}")
    print(f"  [Test]  MAE: {test_mae_dc:.4f} kW | RMSE: {test_rmse_dc:.4f} kW | R2: {test_r2_dc:.4f}")

    # --- MODEL 2: AC POWER ---
    print("\n>>> Training Random Forest for AC_POWER...")
    t0 = time.time()
    rf_ac = RandomForestRegressor(**rf_params)
    rf_ac.fit(X_train_ac, y_train_ac)
    t_ac = time.time() - t0
    print(f"  AC Training completed in {t_ac:.2f} seconds.")

    y_pred_train_ac = rf_ac.predict(X_train_ac)
    y_pred_test_ac = rf_ac.predict(X_test_ac)

    train_mae_ac = mean_absolute_error(y_train_ac, y_pred_train_ac)
    train_rmse_ac = np.sqrt(mean_squared_error(y_train_ac, y_pred_train_ac))
    train_r2_ac = r2_score(y_train_ac, y_pred_train_ac)

    test_mae_ac = mean_absolute_error(y_test_ac, y_pred_test_ac)
    test_rmse_ac = np.sqrt(mean_squared_error(y_test_ac, y_pred_test_ac))
    test_r2_ac = r2_score(y_test_ac, y_pred_test_ac)

    print(f"  [Train] MAE: {train_mae_ac:.4f} kW | RMSE: {train_rmse_ac:.4f} kW | R2: {train_r2_ac:.4f}")
    print(f"  [Test]  MAE: {test_mae_ac:.4f} kW | RMSE: {test_rmse_ac:.4f} kW | R2: {test_r2_ac:.4f}")

    # 4. Save Models
    save_dir = PROJECT_ROOT / "saved_models"
    save_dir.mkdir(exist_ok=True)
    dc_model_path = save_dir / "random_forest_dc.pkl"
    ac_model_path = save_dir / "random_forest_ac.pkl"

    joblib.dump(rf_dc, dc_model_path)
    joblib.dump(rf_ac, ac_model_path)

    print("\n--- Model Serialization Complete ---")
    print(f"  Saved DC Random Forest: {dc_model_path.name}")
    print(f"  Saved AC Random Forest: {ac_model_path.name}")

    # Feature Importance Analysis
    feat_importance_df = pd.DataFrame({
        'Feature': INPUT_FEATURES,
        'DC_Importance_%': rf_dc.feature_importances_ * 100,
        'AC_Importance_%': rf_ac.feature_importances_ * 100
    }).sort_values(by='DC_Importance_%', ascending=False)

    print("\n--- Gini Feature Importances (%) ---")
    print(feat_importance_df.to_string(index=False, float_format=lambda x: f"{x:.2f}%"))

    return {
        'dc': {
            'train_metrics': {'MAE': train_mae_dc, 'RMSE': train_rmse_dc, 'R2': train_r2_dc},
            'test_metrics': {'MAE': test_mae_dc, 'RMSE': test_rmse_dc, 'R2': test_r2_dc}
        },
        'ac': {
            'train_metrics': {'MAE': train_mae_ac, 'RMSE': train_rmse_ac, 'R2': train_r2_ac},
            'test_metrics': {'MAE': test_mae_ac, 'RMSE': test_rmse_ac, 'R2': test_r2_ac}
        }
    }

if __name__ == "__main__":
    train_random_forest_models()
