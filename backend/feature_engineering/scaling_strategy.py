"""
Feature Scaling Strategy and Leakage-Safe Pipeline Module
Compares StandardScaler, MinMaxScaler, and RobustScaler, and demonstrates train-test leakage safeguards.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.feature_engineering.generation_features import standardize_generation_units

def compare_scalers_on_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compares the statistical behavior of StandardScaler, MinMaxScaler, and RobustScaler
    on primary continuous input features.
    """
    cont_cols = ['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'TEMP_DIFF', 'EFFECTIVE_IRRADIANCE']
    
    # Isolate active sample
    sample_df = df[cont_cols].dropna().copy()
    
    std_scaler = StandardScaler()
    minmax_scaler = MinMaxScaler()
    robust_scaler = RobustScaler()
    
    std_data = std_scaler.fit_transform(sample_df)
    minmax_data = minmax_scaler.fit_transform(sample_df)
    robust_data = robust_scaler.fit_transform(sample_df)
    
    comparison = []
    for i, col in enumerate(cont_cols):
        # Raw
        raw_vals = sample_df[col]
        comparison.append({
            'Feature': col,
            'Raw Min': f"{raw_vals.min():.2f}",
            'Raw Mean': f"{raw_vals.mean():.2f}",
            'Raw Max': f"{raw_vals.max():.2f}",
            'StdScaler Mean, Std': f"{std_data[:, i].mean():.2f}, {std_data[:, i].std():.2f}",
            'MinMax Range': f"[{minmax_data[:, i].min():.2f}, {minmax_data[:, i].max():.2f}]",
            'Robust Med, IQR': f"{np.median(robust_data[:, i]):.2f}, {np.percentile(robust_data[:, i], 75) - np.percentile(robust_data[:, i], 25):.2f}"
        })
        
    return pd.DataFrame(comparison)

def demonstrate_pipeline_leakage_safeguard(df: pd.DataFrame):
    """
    Demonstrates the difference between improper global scaling (data leakage)
    and proper pipeline transformation (leakage-free).
    """
    cont_cols = ['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'TEMP_DIFF']
    X = df[cont_cols].dropna()
    
    # Chronological or split train-test
    X_train, X_test = train_test_split(X, test_size=0.20, shuffle=False)
    
    # 1. INCORRECT METHOD (Global Fit Leakage)
    bad_scaler = StandardScaler()
    bad_scaler.fit(X) # FITTED ON FULL DATASET! LEAKS TEST DISTRIBUTION INTO SCALER!
    leaked_train_mean = bad_scaler.mean_[0]
    
    # 2. CORRECT METHOD (Fitted strictly on Training set)
    proper_scaler = StandardScaler()
    proper_scaler.fit(X_train) # ONLY LOOKS AT TRAIN DATA
    clean_train_mean = proper_scaler.mean_[0]
    test_transformed = proper_scaler.transform(X_test)
    
    return {
        'leaked_mean_irradiation': leaked_train_mean,
        'clean_train_mean_irradiation': clean_train_mean,
        'test_records': len(X_test),
        'difference': abs(leaked_train_mean - clean_train_mean)
    }

def audit_scaling_strategy():
    data_path = Path("data/processed/merged_solar_generation.csv")
    df_raw = pd.read_csv(data_path, nrows=10000)
    df_step1 = extract_time_features(df_raw)
    df_step2 = extract_weather_features(df_step1)
    df_step3 = standardize_generation_units(df_step2)
    
    print("=" * 70)
    print("TASK 7: FEATURE SCALING STRATEGY AUDIT")
    print("=" * 70)
    
    comp_df = compare_scalers_on_features(df_step3)
    print("\n--- 1. Comparison of Scaling Techniques on Continuous Features ---")
    print(comp_df.to_string(index=False))
    
    leakage_demo = demonstrate_pipeline_leakage_safeguard(df_step3)
    print("\n--- 2. Data Leakage Safeguard Simulation ---")
    print(f"  Training Set Size                 : {int(len(df_step3)*0.8):,} records")
    print(f"  Test Set Size                     : {leakage_demo['test_records']:,} records")
    print(f"  Clean Train Mean (Irradiation)    : {leakage_demo['clean_train_mean_irradiation']:.6f}")
    print(f"  Contaminated Global Mean          : {leakage_demo['leaked_mean_irradiation']:.6f}")
    print(f"  Leakage Shift Magnitude           : {leakage_demo['difference']:.6f}")
    print("  Conclusion: Fitting a scaler before splitting alters feature parameters by incorporating future test statistics.")
    
    print("\n--- 3. Recommendation for Model Architectures ---")
    recs = [
        {"Model Family": "Linear Regression / Ridge / Lasso", "Scaling Needed?": "YES (StandardScaler)", "Reason": "Regularization penalizes beta_j^2; features with larger scales get unfairly penalized."},
        {"Model Family": "Support Vector Regression (SVR) / KNN", "Scaling Needed?": "YES (StandardScaler / MinMax)", "Reason": "Distance metrics (Euclidean) are dominated by features with largest absolute range."},
        {"Model Family": "Artificial Neural Networks (MLP)", "Scaling Needed?": "YES (StandardScaler / MinMax)", "Reason": "Gradient descent converges exponentially faster when loss contours are spherical."},
        {"Model Family": "Random Forest / Extra Trees / XGBoost", "Scaling Needed?": "NO (Invariant)", "Reason": "Tree splits evaluate rank order: x_i > threshold. Monotonic scaling does not change split points."},
        {"Model Family": "Target Variables (DC_POWER, AC_POWER)", "Scaling Needed?": "NO (Keep in kW)", "Reason": "Leaving targets unscaled allows RMSE and MAE to directly report error in physical Kilowatts."}
    ]
    recs_df = pd.DataFrame(recs)
    print(recs_df.to_string(index=False))

if __name__ == "__main__":
    audit_scaling_strategy()
