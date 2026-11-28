"""
Phase 8 Task 6: Baseline Model Training (Dummy Regressor)
Trains a naive baseline regressor (mean strategy) to establish performance benchmark.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyRegressor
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

def train_dummy_models():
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

    print("\n" + "=" * 70)
    print("TASK 6: TRAINING DUMMY REGRESSOR (NAIVE MEAN BASELINE)")
    print("=" * 70)

    # --- MODEL 1: DC POWER DUMMY ---
    print("\n>>> Training Dummy Regressor (strategy='mean') for DC_POWER_KW...")
    dummy_dc = DummyRegressor(strategy='mean')
    dummy_dc.fit(X_train_dc, y_train_dc)
    constant_pred_dc = dummy_dc.constant_[0][0]
    print(f"  Training Set Mean DC Power: {constant_pred_dc:.4f} kW")

    y_pred_train_dc = dummy_dc.predict(X_train_dc)
    y_pred_test_dc = dummy_dc.predict(X_test_dc)

    train_mae_dc = mean_absolute_error(y_train_dc, y_pred_train_dc)
    train_rmse_dc = np.sqrt(mean_squared_error(y_train_dc, y_pred_train_dc))
    train_r2_dc = r2_score(y_train_dc, y_pred_train_dc)

    test_mae_dc = mean_absolute_error(y_test_dc, y_pred_test_dc)
    test_rmse_dc = np.sqrt(mean_squared_error(y_test_dc, y_pred_test_dc))
    test_r2_dc = r2_score(y_test_dc, y_pred_test_dc)

    print(f"  [Train] MAE: {train_mae_dc:.4f} kW | RMSE: {train_rmse_dc:.4f} kW | R2: {train_r2_dc:.4f}")
    print(f"  [Test]  MAE: {test_mae_dc:.4f} kW | RMSE: {test_rmse_dc:.4f} kW | R2: {test_r2_dc:.4f}")

    # --- MODEL 2: AC POWER DUMMY ---
    print("\n>>> Training Dummy Regressor (strategy='mean') for AC_POWER...")
    dummy_ac = DummyRegressor(strategy='mean')
    dummy_ac.fit(X_train_ac, y_train_ac)
    constant_pred_ac = dummy_ac.constant_[0][0]
    print(f"  Training Set Mean AC Power: {constant_pred_ac:.4f} kW")

    y_pred_train_ac = dummy_ac.predict(X_train_ac)
    y_pred_test_ac = dummy_ac.predict(X_test_ac)

    train_mae_ac = mean_absolute_error(y_train_ac, y_pred_train_ac)
    train_rmse_ac = np.sqrt(mean_squared_error(y_train_ac, y_pred_train_ac))
    train_r2_ac = r2_score(y_train_ac, y_pred_train_ac)

    test_mae_ac = mean_absolute_error(y_test_ac, y_pred_test_ac)
    test_rmse_ac = np.sqrt(mean_squared_error(y_test_ac, y_pred_test_ac))
    test_r2_ac = r2_score(y_test_ac, y_pred_test_ac)

    print(f"  [Train] MAE: {train_mae_ac:.4f} kW | RMSE: {train_rmse_ac:.4f} kW | R2: {train_r2_ac:.4f}")
    print(f"  [Test]  MAE: {test_mae_ac:.4f} kW | RMSE: {test_rmse_ac:.4f} kW | R2: {test_r2_ac:.4f}")

    # 3. Save Baseline Models
    save_dir = PROJECT_ROOT / "saved_models"
    save_dir.mkdir(exist_ok=True)
    dc_model_path = save_dir / "dummy_regressor_dc.pkl"
    ac_model_path = save_dir / "dummy_regressor_ac.pkl"

    joblib.dump(dummy_dc, dc_model_path)
    joblib.dump(dummy_ac, ac_model_path)

    print("\n--- Model Serialization Complete ---")
    print(f"  Saved DC Dummy Regressor: {dc_model_path.name}")
    print(f"  Saved AC Dummy Regressor: {ac_model_path.name}")

    return {
        'dc': {
            'constant_mean': constant_pred_dc,
            'train_metrics': {'MAE': train_mae_dc, 'RMSE': train_rmse_dc, 'R2': train_r2_dc},
            'test_metrics': {'MAE': test_mae_dc, 'RMSE': test_rmse_dc, 'R2': test_r2_dc}
        },
        'ac': {
            'constant_mean': constant_pred_ac,
            'train_metrics': {'MAE': train_mae_ac, 'RMSE': train_rmse_ac, 'R2': train_r2_ac},
            'test_metrics': {'MAE': test_mae_ac, 'RMSE': test_rmse_ac, 'R2': test_r2_ac}
        }
    }

if __name__ == "__main__":
    train_dummy_models()
