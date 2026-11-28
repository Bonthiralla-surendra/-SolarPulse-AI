"""
Categorical Encoding Strategy Module
Evaluates and implements One-Hot, Binary, and Ordinal encoding schemes for nominal and ordinal features.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

def encode_categorical_features(df: pd.DataFrame, include_source_key: bool = False) -> pd.DataFrame:
    """
    Applies mathematically rigorous encoding strategies:
      1. PLANT_ID: Binary Encoding (IS_PLANT_2 = 1 if 4136001 else 0).
         Prevents the dummy variable trap (perfect collinearity) in Linear Regression.
      2. IRRADIATION_TIER: Ordinal Encoding (Zero=0, Low=1, Medium=2, High=3).
         Preserves the true physical monotonic ordering of sunlight intensity.
      3. MODULE_TEMP_TIER: Ordinal Encoding (Cool=0, Moderate=1, Hot=2).
         Preserves monotonic thermal degradation stages.
      4. TIME_OF_DAY: One-Hot Encoding with Night as reference base (drop_first=True).
         Captures non-linear diurnal periods without imposing false ordinal scales.
      5. SOURCE_KEY: High-cardinality identifier (44 unique inverters).
         Excluded by default to prevent high-dimensional sparsity.
    """
    df = df.copy()

    # 1. Binary Encoding for PLANT_ID
    # Plant 1 (4135001) = 0 (Reference baseline)
    # Plant 2 (4136001) = 1
    df['IS_PLANT_2'] = (df['PLANT_ID'] == 4136001).astype(int)

    # 2. Ordinal Encoding for Tiers (Natural physical order)
    irr_order = {'Zero': 0, 'Low': 1, 'Medium': 2, 'High': 3}
    if 'IRRADIATION_TIER' in df.columns:
        df['IRRADIATION_TIER_ORD'] = df['IRRADIATION_TIER'].map(irr_order).fillna(0).astype(int)

    temp_order = {'Cool': 0, 'Moderate': 1, 'Hot': 2}
    if 'MODULE_TEMP_TIER' in df.columns:
        df['MODULE_TEMP_TIER_ORD'] = df['MODULE_TEMP_TIER'].map(temp_order).fillna(0).astype(int)

    # 3. One-Hot Encoding for TIME_OF_DAY (with 'Night' as dropped reference base)
    if 'TIME_OF_DAY' in df.columns:
        # Create dummy variables
        tod_dummies = pd.get_dummies(df['TIME_OF_DAY'], prefix='TOD', drop_first=False, dtype=int)
        # Drop 'TOD_Night' as the reference baseline to prevent the dummy variable trap
        if 'TOD_Night' in tod_dummies.columns:
            tod_dummies = tod_dummies.drop(columns=['TOD_Night'])
        df = pd.concat([df, tod_dummies], axis=1)

    # 4. Optional SOURCE_KEY Inverter Encoding
    if include_source_key and 'SOURCE_KEY' in df.columns:
        inverter_dummies = pd.get_dummies(df['SOURCE_KEY'], prefix='INV', drop_first=True, dtype=int)
        df = pd.concat([df, inverter_dummies], axis=1)

    return df

def audit_categorical_encoding():
    from backend.feature_engineering.time_features import extract_time_features
    from backend.feature_engineering.weather_features import extract_weather_features
    from backend.feature_engineering.generation_features import standardize_generation_units

    data_path = Path("data/processed/merged_solar_generation.csv")
    df_raw = pd.read_csv(data_path, nrows=5000)
    df_step1 = extract_time_features(df_raw)
    df_step2 = extract_weather_features(df_step1)
    df_step3 = standardize_generation_units(df_step2)
    df_encoded = encode_categorical_features(df_step3)

    print("=" * 70)
    print("TASK 6: CATEGORICAL ENCODING STRATEGY AUDIT")
    print("=" * 70)

    print("\n--- 1. Evaluated Categorical Features & Encoding Selection ---")
    eval_table = [
        {
            "Variable": "PLANT_ID",
            "Cardinality": 2,
            "Type": "Nominal",
            "Selected Method": "Binary Dummy (IS_PLANT_2)",
            "Reasoning": "Avoids dummy variable trap. Single column represents both plants perfectly."
        },
        {
            "Variable": "IRRADIATION_TIER",
            "Cardinality": 4,
            "Type": "Ordinal",
            "Selected Method": "Ordinal Integer (0, 1, 2, 3)",
            "Reasoning": "Preserves physical hierarchy: Zero < Low < Med < High."
        },
        {
            "Variable": "MODULE_TEMP_TIER",
            "Cardinality": 3,
            "Type": "Ordinal",
            "Selected Method": "Ordinal Integer (0, 1, 2)",
            "Reasoning": "Preserves thermal progression: Cool < Moderate < Hot."
        },
        {
            "Variable": "TIME_OF_DAY",
            "Cardinality": 6,
            "Type": "Nominal / Cyclic",
            "Selected Method": "One-Hot (Drop 'Night' base)",
            "Reasoning": "5 dummy variables capture diurnal stages without assuming artificial linear slope."
        },
        {
            "Variable": "SOURCE_KEY",
            "Cardinality": 44,
            "Type": "Nominal Identifier",
            "Selected Method": "Excluded from Global Base Model",
            "Reasoning": "Adding 43 sparse columns risks overfitting. Preserved for grouping / diagnostics."
        }
    ]
    eval_df = pd.DataFrame(eval_table)
    print(eval_df.to_string(index=False))

    print("\n--- 2. Sample of Encoded Categorical Columns ---")
    encoded_cols = ['PLANT_ID', 'IS_PLANT_2', 'IRRADIATION_TIER', 'IRRADIATION_TIER_ORD', 'MODULE_TEMP_TIER', 'MODULE_TEMP_TIER_ORD']
    tod_cols = [c for c in df_encoded.columns if c.startswith('TOD_')]
    print(df_encoded[encoded_cols + tod_cols].iloc[20:25].to_string())

if __name__ == "__main__":
    audit_categorical_encoding()
