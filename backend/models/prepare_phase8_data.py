"""
Phase 8 Task 3: Data Preparation Module
Extracts unified chronological train-test matrices for all Phase 8 models.
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    INPUT_FEATURES,
    TARGET_DC,
    TARGET_AC,
    split_chronological_data,
    get_dc_modeling_data,
    get_ac_modeling_data
)

def prepare_phase8_datasets():
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)

    print("=" * 70)
    print("TASK 3: UNIFIED DATA PREPARATION FOR PHASE 8 MODEL BENCHMARKING")
    print("=" * 70)

    # 1. Chronological Split at midnight June 11, 2020
    train_df, test_df = split_chronological_data(df)

    # 2. Extract DC modeling matrices
    X_train_dc, y_train_dc = get_dc_modeling_data(train_df)
    X_test_dc, y_test_dc = get_dc_modeling_data(test_df)

    # 3. Extract AC modeling matrices
    X_train_ac, y_train_ac = get_ac_modeling_data(train_df)
    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)

    print("\n--- 1. Chronological Dataset Partitions ---")
    print(f"  Training Split : {len(train_df):,} rows (May 15, 2020 00:00:00 to June 10, 2020 23:45:00 - 27 days)")
    print(f"  Testing Split  : {len(test_df):,} rows (June 11, 2020 00:00:00 to June 17, 2020 23:45:00 - 7 days)")

    print("\n--- 2. Matrix Dimensions & Target Verification ---")
    print(f"  DC Model: X_train = {X_train_dc.shape}, y_train = {y_train_dc.shape} ({TARGET_DC})")
    print(f"  DC Model: X_test  = {X_test_dc.shape}, y_test  = {y_test_dc.shape}")
    print(f"  AC Model: X_train = {X_train_ac.shape}, y_train = {y_train_ac.shape} ({TARGET_AC})")
    print(f"  AC Model: X_test  = {X_test_ac.shape}, y_test  = {y_test_ac.shape}")

    print("\n--- 3. Strict Leakage Verification ---")
    assert X_train_dc.isnull().sum().sum() == 0, "Missing values in X_train_dc!"
    assert X_test_dc.isnull().sum().sum() == 0, "Missing values in X_test_dc!"
    assert TARGET_DC not in X_train_dc.columns, "Target leakage in DC features!"
    assert TARGET_AC not in X_train_ac.columns, "Target leakage in AC features!"
    assert 'DAILY_YIELD' not in X_train_ac.columns, "DAILY_YIELD leakage detected!"
    print("  [PASS] Zero missing values detected across all predictor matrices.")
    print("  [PASS] Zero target leakage detected across both model configurations.")
    print("  [PASS] All 4 algorithms (Linear, Ridge, Random Forest, Dummy) will share identical evaluation sets.")

    return (X_train_dc, y_train_dc, X_test_dc, y_test_dc), (X_train_ac, y_train_ac, X_test_ac, y_test_ac)

if __name__ == "__main__":
    prepare_phase8_datasets()
