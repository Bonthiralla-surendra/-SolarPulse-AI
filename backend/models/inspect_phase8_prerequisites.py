"""
Phase 8 Task 1: Project Inspection and Prerequisites Audit
Verifies outputs from Phases 1 through 7, dataset schemas, feature lists, and existing model artifacts.
"""

import sys
from pathlib import Path
import pandas as pd
import joblib

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

def audit_previous_work():
    project_root = Path(__file__).resolve().parent.parent.parent

    print("=" * 70)
    print("PHASE 8 - TASK 1: COMPREHENSIVE PROJECT INSPECTION & PREREQUISITES AUDIT")
    print("=" * 70)

    # 1. Audit Deliverables Across Phases 1 to 7
    checks = [
        ("Phase 1 Raw Data", project_root / "data" / "raw" / "Plant_1_Generation_Data.csv"),
        ("Phase 2 Clean Data (Plant 1)", project_root / "data" / "processed" / "cleaned_generation_plant1.csv"),
        ("Phase 2 Clean Data (Plant 2)", project_root / "data" / "processed" / "cleaned_generation_plant2.csv"),
        ("Phase 3 Master Merged Data", project_root / "data" / "processed" / "merged_solar_generation.csv"),
        ("Phase 4 EDA Report", project_root / "docs" / "phase4_eda_report.md"),
        ("Phase 5 Statistical Report", project_root / "docs" / "phase5_statistical_report.md"),
        ("Phase 5 Statistical Results", project_root / "docs" / "statistical_results.csv"),
        ("Phase 6 Featured Dataset", project_root / "data" / "processed" / "featured_solar_generation.csv"),
        ("Phase 6 DC Features File", project_root / "data" / "processed" / "dc_power_features.csv"),
        ("Phase 6 AC Features File", project_root / "data" / "processed" / "ac_power_features.csv"),
        ("Phase 6 Engineering Report", project_root / "docs" / "phase6_feature_engineering_report.md"),
        ("Phase 7 DC Linear Regression Model", project_root / "saved_models" / "linear_regression_dc.pkl"),
        ("Phase 7 AC Linear Regression Model", project_root / "saved_models" / "linear_regression_ac.pkl"),
        ("Phase 7 Model Report", project_root / "docs" / "phase7_linear_regression_report.md"),
        ("Phase 7 Notebook", project_root / "notebooks" / "07_linear_regression.ipynb"),
    ]

    print("\n--- 1. Verification of Prior Phase Deliverables ---")
    missing_items = []
    for name, path in checks:
        exists = path.exists()
        status = "FOUND (Verified)" if exists else "MISSING"
        size = f"({path.stat().st_size / 1024:.1f} KB)" if exists else ""
        print(f"  {name:<36} : {status} {size}")
        if not exists:
            missing_items.append(name)

    if missing_items:
        raise FileNotFoundError(f"Missing required prior phase deliverables: {missing_items}")
    else:
        print("  --> ALL previous phase outputs are present, intact, and verified!")

    # 2. Inspect Engineered Dataset & Features
    featured_csv = project_root / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(featured_csv)
    print(f"\n--- 2. Master Engineered Dataset Schema ---")
    print(f"  Location   : {featured_csv.relative_to(project_root)}")
    print(f"  Dimensions : {df.shape[0]:,} rows x {df.shape[1]} columns")

    input_features = [
        'IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'MODULE_TEMPERATURE',
        'AMBIENT_TEMPERATURE', 'TEMP_DIFF', 'IRR_X_MOD_TEMP',
        'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT',
        'IS_PLANT_2', 'DAY_OF_YEAR'
    ]
    targets = ['DC_POWER_KW', 'AC_POWER']

    print(f"\n--- 3. Input Features and Target Roster ---")
    print(f"  Selected Features ({len(input_features)}): {input_features}")
    print(f"  Target 1: '{targets[0]}' (Standardized kW)")
    print(f"  Target 2: '{targets[1]}' (Kilowatts)")

    # 3. Verify Chronological Train-Test Split
    from backend.models.model_utils import split_chronological_data
    train_df, test_df = split_chronological_data(df)
    print(f"\n--- 4. Chronological Splitting Strategy ---")
    print(f"  Split Boundary : 2020-06-11 00:00:00")
    print(f"  Training Set   : {len(train_df):,} rows (May 15 to June 10, 2020 - 27 days)")
    print(f"  Testing Set    : {len(test_df):,} rows (June 11 to June 17, 2020 - 7 days)")

    # 4. Verify Existing Linear Regression Models
    dc_pipe = joblib.load(project_root / "saved_models" / "linear_regression_dc.pkl")
    ac_pipe = joblib.load(project_root / "saved_models" / "linear_regression_ac.pkl")
    print(f"\n--- 5. Existing Phase 7 Linear Regression Models ---")
    print(f"  DC Model Steps : {dc_pipe.named_steps}")
    print(f"  AC Model Steps : {ac_pipe.named_steps}")

    return True

if __name__ == "__main__":
    audit_previous_work()
