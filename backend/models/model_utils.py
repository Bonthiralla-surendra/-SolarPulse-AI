"""
Central Model Utilities Module for Phase 7
Defines feature sets, targets, chronological train-test splits, pipeline builders, and coefficient extraction.
"""

from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# 12 Mathematically and Physically Validated Predictors from Phase 6
INPUT_FEATURES: List[str] = [
    'IRRADIATION',           # Solar photon flux (kW/m2)
    'EFFECTIVE_IRRADIANCE', # Temperature-derated irradiance
    'MODULE_TEMPERATURE',    # Panel surface temperature (°C)
    'AMBIENT_TEMPERATURE',   # Ambient air temperature (°C)
    'TEMP_DIFF',             # Thermal gradient Delta T = T_mod - T_amb (°C)
    'IRR_X_MOD_TEMP',        # Non-linear thermal interaction
    'TIME_DECIMAL',          # Continuous decimal hour [0.0 - 23.75]
    'HOUR_SIN',              # Cyclical sine wave on unit circle
    'HOUR_COS',              # Cyclical cosine wave on unit circle
    'IS_DAYLIGHT',           # Binary astronomical day/night gate
    'IS_PLANT_2',            # Binary plant indicator (0=Plant 1, 1=Plant 2)
    'DAY_OF_YEAR'            # Seasonal progression day [136 - 169]
]

TARGET_DC: str = 'DC_POWER_KW'
TARGET_AC: str = 'AC_POWER'

# Calendar split boundary: 27 days Train (May 15 - June 10) / 7 days Test (June 11 - June 17)
SPLIT_DATE_THRESHOLD: str = '2020-06-11 00:00:00'

def split_chronological_data(df: pd.DataFrame, split_threshold: str = SPLIT_DATE_THRESHOLD) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs a clean chronological train-test split at a midnight calendar boundary.
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['DATE_TIME']):
        df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
        
    df = df.sort_values(by='DATE_TIME').reset_index(drop=True)
    cutoff = pd.to_datetime(split_threshold)
    
    train_df = df[df['DATE_TIME'] < cutoff].copy()
    test_df = df[df['DATE_TIME'] >= cutoff].copy()
    
    return train_df, test_df

def get_dc_modeling_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts feature matrix X and target y for DC Power prediction.
    Enforces strict target leakage prevention.
    """
    assert TARGET_DC not in INPUT_FEATURES, "Target DC cannot be in input features!"
    assert 'AC_POWER' not in INPUT_FEATURES, "Downstream AC_POWER cannot be in DC input features!"
    assert 'DAILY_YIELD' not in INPUT_FEATURES, "DAILY_YIELD causes target leakage!"
    
    X = df[INPUT_FEATURES].copy()
    y = df[TARGET_DC].copy()
    return X, y

def get_ac_modeling_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts feature matrix X and target y for AC Power prediction (Weather-to-Grid).
    Enforces strict target leakage prevention.
    """
    assert TARGET_AC not in INPUT_FEATURES, "Target AC cannot be in input features!"
    assert 'DC_POWER' not in INPUT_FEATURES, "DC_POWER excluded in Weather-to-Grid forecasting!"
    assert 'DC_POWER_KW' not in INPUT_FEATURES, "DC_POWER_KW excluded in Weather-to-Grid forecasting!"
    assert 'DAILY_YIELD' not in INPUT_FEATURES, "DAILY_YIELD causes target leakage!"
    
    X = df[INPUT_FEATURES].copy()
    y = df[TARGET_AC].copy()
    return X, y

def build_linear_regression_pipeline() -> Pipeline:
    """
    Constructs a Scikit-Learn Pipeline combining StandardScaler and LinearRegression.
    
    Pipeline Architecture:
      Step 1: StandardScaler - Centers features to mean=0 and scales to unit variance.
              Parameters (mean and std) are learned strictly on X_train during fit().
      Step 2: LinearRegression - Solves Ordinary Least Squares (OLS) via Singular Value Decomposition.
    """
    return Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression(fit_intercept=True))
    ])

def extract_model_coefficients(pipeline: Pipeline, feature_names: List[str]) -> pd.DataFrame:
    """
    Extracts both standardized and unstandardized (physical unit) regression coefficients.
    
    Formulas:
      - Standardized weight beta_std: Effect of 1-standard-deviation change in feature.
      - Physical weight beta_raw = beta_std / sigma_j: Effect of 1 physical unit change.
    """
    scaler: StandardScaler = pipeline.named_steps['scaler']
    regressor: LinearRegression = pipeline.named_steps['regressor']
    
    means = scaler.mean_
    stds = scaler.scale_
    std_coefs = regressor.coef_
    intercept_std = regressor.intercept_
    
    # Mathematical unstandardization
    raw_coefs = std_coefs / stds
    raw_intercept = intercept_std - np.sum((std_coefs * means) / stds)
    
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Standardized_Coefficient': std_coefs,
        'Physical_Coefficient': raw_coefs,
        'Train_Mean': means,
        'Train_Std': stds
    })
    
    return coef_df, raw_intercept, intercept_std
