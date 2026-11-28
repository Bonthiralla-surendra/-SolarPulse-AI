"""
Feature Importance and Mutual Information Module
Calculates non-parametric Shannon Mutual Information I(X; Y) for continuous regression.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.feature_engineering.generation_features import standardize_generation_units
from backend.feature_engineering.categorical_encoding import encode_categorical_features

def compute_mutual_information_ranking(df: pd.DataFrame, sample_size: int = 25000, random_state: int = 42) -> pd.DataFrame:
    """
    Computes Mutual Information (MI) regression scores for candidate features against AC_POWER and DC_POWER_KW.
    
    Mutual Information:
      I(X; Y) = H(Y) - H(Y | X)
    Measures the reduction in uncertainty of power output given knowledge of the feature.
    Unlike Pearson r, MI captures arbitrary non-linear and non-monotonic dependencies.
    """
    candidate_features = [
        # Weather & Thermodynamic
        'IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'TEMP_DIFF', 'MODULE_TEMPERATURE',
        'AMBIENT_TEMPERATURE', 'IRR_X_MOD_TEMP', 'IRR_X_AMB_TEMP', 'IRR_X_TEMP_DIFF',
        # Time & Diurnal
        'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'DAY_OF_YEAR', 'IS_DAYLIGHT', 'IS_WEEKEND',
        # Categorical Encodings
        'IS_PLANT_2', 'IRRADIATION_TIER_ORD', 'MODULE_TEMP_TIER_ORD',
        'TOD_Morning', 'TOD_Midday', 'TOD_Afternoon', 'TOD_Early_Morning', 'TOD_Evening'
    ]
    
    # Filter available features
    feature_cols = [c for c in candidate_features if c in df.columns]
    
    # Stratified or uniform sample for fast k-NN estimation
    if len(df) > sample_size:
        sample_df = df.sample(n=sample_size, random_state=random_state).copy()
    else:
        sample_df = df.copy()
        
    X = sample_df[feature_cols].fillna(0)
    y_ac = sample_df['AC_POWER']
    y_dc = sample_df['DC_POWER_KW']
    
    # Discrete feature mask for mutual_info_regression
    discrete_features = [
        col in ['IS_WEEKEND', 'IS_DAYLIGHT', 'IS_PLANT_2', 'IRRADIATION_TIER_ORD', 'MODULE_TEMP_TIER_ORD']
        or col.startswith('TOD_')
        for col in feature_cols
    ]
    
    print("Computing Mutual Information against AC_POWER...")
    mi_ac = mutual_info_regression(X, y_ac, discrete_features=discrete_features, random_state=random_state)
    
    print("Computing Mutual Information against DC_POWER_KW...")
    mi_dc = mutual_info_regression(X, y_dc, discrete_features=discrete_features, random_state=random_state)
    
    # Calculate Pearson correlations on same sample for comparison
    pearson_ac = [abs(sample_df[col].corr(y_ac)) for col in feature_cols]
    
    results = pd.DataFrame({
        'Feature': feature_cols,
        'MI Score (AC_POWER)': mi_ac,
        'Pearson |r| (AC_POWER)': pearson_ac,
        'MI Score (DC_POWER_KW)': mi_dc
    }).sort_values(by='MI Score (AC_POWER)', ascending=False).reset_index(drop=True)
    
    return results

def run_feature_importance_audit():
    data_path = Path("data/processed/merged_solar_generation.csv")
    df_raw = pd.read_csv(data_path)
    df_step1 = extract_time_features(df_raw)
    df_step2 = extract_weather_features(df_step1)
    df_step3 = standardize_generation_units(df_step2)
    df_step4 = encode_categorical_features(df_step3)
    
    print("=" * 70)
    print("TASK 9: FEATURE IMPORTANCE VIA MUTUAL INFORMATION")
    print("=" * 70)
    
    mi_results = compute_mutual_information_ranking(df_step4, sample_size=25000, random_state=42)
    print("\n--- Mutual Information vs Linear Correlation Ranking ---")
    print(mi_results.to_string(index=False))

if __name__ == "__main__":
    run_feature_importance_audit()
