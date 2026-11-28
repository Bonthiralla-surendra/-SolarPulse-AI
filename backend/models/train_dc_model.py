"""
Training Module for DC_POWER Linear Regression Model
Builds, trains, and validates the DC_POWER_KW prediction pipeline using chronological splitting.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    INPUT_FEATURES,
    TARGET_DC,
    split_chronological_data,
    get_dc_modeling_data,
    build_linear_regression_pipeline
)

def train_dc_linear_regression(data_path: Path = None):
    if data_path is None:
        data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"

    print("=" * 70)
    print("TASK 6: DC_POWER LINEAR REGRESSION MODEL TRAINING")
    print("=" * 70)

    # 1. Load dataset
    print(f"Loading featured dataset from: {data_path.name}")
    df = pd.read_csv(data_path)

    # 2. Chronological Split (May 15-June 10 Train / June 11-June 17 Test)
    train_df, test_df = split_chronological_data(df)
    print(f"Chronological Split: {len(train_df):,} Train rows | {len(test_df):,} Test rows")

    # 3. Extract Features and Target
    X_train, y_train = get_dc_modeling_data(train_df)
    X_test, y_test = get_dc_modeling_data(test_df)
    print(f"Feature Matrix Shape: X_train = {X_train.shape}, X_test = {X_test.shape}")
    print(f"Target Vector Shape:  y_train = {y_train.shape}, y_test = {y_test.shape}")

    # 4. Build Pipeline
    pipeline = build_linear_regression_pipeline()

    # 5. Model Training (Fitting)
    print("\nFitting Linear Regression Pipeline on Training Data...")
    pipeline.fit(X_train, y_train)
    print("Model Training Complete! (Parameters learned successfully)")

    # 6. Generate Predictions
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    # Physical clipping: Solar power cannot be negative
    y_train_pred_clipped = np.maximum(0.0, y_train_pred)
    y_test_pred_clipped = np.maximum(0.0, y_test_pred)

    # 7. Sample Prediction Comparison Table
    test_results = pd.DataFrame({
        'DATE_TIME': test_df['DATE_TIME'],
        'IRRADIATION': test_df['IRRADIATION'],
        'Actual_DC_kW': y_test,
        'Predicted_DC_kW': y_test_pred_clipped,
        'Absolute_Error_kW': np.abs(y_test - y_test_pred_clipped)
    })

    print("\n--- Sample Test Predictions (Midday Active Generation) ---")
    active_samples = test_results[test_results['IRRADIATION'] > 0.5].head(8)
    print(active_samples.to_string(index=False))

    print("\n--- Sample Test Predictions (Nighttime Zero Generation) ---")
    night_samples = test_results[test_results['IRRADIATION'] == 0.0].head(5)
    print(night_samples.to_string(index=False))

    return pipeline, X_train, y_train, X_test, y_test, y_test_pred_clipped

if __name__ == "__main__":
    train_dc_linear_regression()
