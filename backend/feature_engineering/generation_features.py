"""
Solar Generation Features and Data Leakage Audit Module
Standardizes DC units, computes physical inverter efficiency, and implements leakage-safe time lags.
"""

from pathlib import Path
import numpy as np
import pandas as pd

def standardize_generation_units(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes DC Power units across plants.
    
    Plant 1 (4135001) recorded DC_POWER in deci-kW (factor of 10 higher).
    Plant 2 (4136001) recorded DC_POWER in standard kW.
    
    Creates:
      - DC_POWER_KW: Standardized DC Power in Kilowatts for both plants
      - INVERTER_EFFICIENCY: AC_POWER / DC_POWER_KW * 100 (%) during active daytime generation (> 5 kW)
    """
    df = df.copy()
    
    # Standardize Plant 1 by dividing by 10.0, leaving Plant 2 intact
    df['DC_POWER_KW'] = np.where(
        df['PLANT_ID'] == 4135001,
        df['DC_POWER'] / 10.0,
        df['DC_POWER']
    )
    
    # Inverter conversion efficiency: (P_AC / P_DC) * 100
    # Only meaningful when DC_POWER_KW > 5 kW to prevent division by zero or sensor noise at dawn/dusk
    active_mask = df['DC_POWER_KW'] > 5.0
    df['INVERTER_EFFICIENCY'] = np.where(
        active_mask,
        (df['AC_POWER'] / df['DC_POWER_KW']) * 100.0,
        np.nan
    )
    # Clip physically impossible efficiencies to [0.0, 100.0]
    df['INVERTER_EFFICIENCY'] = np.clip(df['INVERTER_EFFICIENCY'], 0.0, 100.0)

    return df

def create_lagged_features(df: pd.DataFrame, lag_steps: list = [1, 2]) -> pd.DataFrame:
    """
    Creates time-lagged generation features strictly for time-series forecasting scenarios.
    
    Guarantees:
      1. Data is sorted chronologically: ['PLANT_ID', 'SOURCE_KEY', 'DATE_TIME'].
      2. Lag operations are grouped by ['PLANT_ID', 'SOURCE_KEY'] so observations never cross inverters.
      3. Lags only look backward in time (strictly preventing look-ahead leakage).
      
    Lags:
      - lag_1 = t - 15 minutes
      - lag_2 = t - 30 minutes
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['DATE_TIME']):
        df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
        
    df = df.sort_values(by=['PLANT_ID', 'SOURCE_KEY', 'DATE_TIME']).reset_index(drop=True)
    
    group = df.groupby(['PLANT_ID', 'SOURCE_KEY'])
    for step in lag_steps:
        # Lagged AC Power
        df[f'AC_POWER_LAG_{step*15}M'] = group['AC_POWER'].shift(step)
        # Lagged Irradiance
        df[f'IRRADIATION_LAG_{step*15}M'] = group['IRRADIATION'].shift(step)
        
    return df

def audit_generation_features_and_leakage(df: pd.DataFrame):
    """
    Audits generation features and explains data leakage risks.
    """
    df_std = standardize_generation_units(df)
    
    print("=" * 70)
    print("TASK 5: GENERATION FEATURES AUDIT AND DATA LEAKAGE ANALYSIS")
    print("=" * 70)
    
    print("\n--- 1. Unit Standardization Audit (Plant 1 vs Plant 2) ---")
    p1 = df_std[df_std['PLANT_ID'] == 4135001]
    p2 = df_std[df_std['PLANT_ID'] == 4136001]
    
    print(f"Plant 1 Raw DC_POWER max  : {p1['DC_POWER'].max():.2f} (Deci-kW / Tens of Watts)")
    print(f"Plant 1 DC_POWER_KW max   : {p1['DC_POWER_KW'].max():.2f} kW")
    print(f"Plant 1 AC_POWER max      : {p1['AC_POWER'].max():.2f} kW")
    print(f"Plant 1 Mean Active Eff   : {p1['INVERTER_EFFICIENCY'].mean():.2f}%")
    
    print(f"\nPlant 2 Raw DC_POWER max  : {p2['DC_POWER'].max():.2f} kW")
    print(f"Plant 2 DC_POWER_KW max   : {p2['DC_POWER_KW'].max():.2f} kW")
    print(f"Plant 2 AC_POWER max      : {p2['AC_POWER'].max():.2f} kW")
    print(f"Plant 2 Mean Active Eff   : {p2['INVERTER_EFFICIENCY'].mean():.2f}%")
    
    print("\n--- 2. Data Leakage Assessment for Candidate Generation Features ---")
    leakage_rules = [
        {
            "Feature": "DAILY_YIELD",
            "Leakage Severity": "CRITICAL LEAKAGE",
            "Mechanism": "Cumulative sum of daily energy. At 14:00, it contains the integral of power from 06:00 to 14:00.",
            "Operational Availability": "Unavailable prior to real-time execution; cannot be used in forecasting."
        },
        {
            "Feature": "TOTAL_YIELD",
            "Leakage Severity": "HIGH LEAKAGE / SPURIOUS",
            "Mechanism": "Odometer-like lifetime counter. Varies monotonically with time and plant age, causing non-stationary leakage.",
            "Operational Availability": "Available as a sensor state, but causes spurious correlations."
        },
        {
            "Feature": "AC_POWER -> DC_POWER",
            "Leakage Severity": "FATAL TARGET LEAKAGE",
            "Mechanism": "AC power is the downstream product of DC power conversion. Using it inverts physical causality.",
            "Operational Availability": "Unavailable when estimating solar array DC generation."
        },
        {
            "Feature": "DC_POWER -> AC_POWER",
            "Leakage Severity": "CONTEXT DEPENDENT",
            "Mechanism": "Valid ONLY in an Inverter Diagnostic Model (testing inverter health). Strictly FORBIDDEN in Weather Forecasting.",
            "Operational Availability": "Measured at the inverter input busbar during live operations."
        }
    ]
    leakage_df = pd.DataFrame(leakage_rules)
    print(leakage_df.to_string(index=False))

    return df_std

if __name__ == "__main__":
    data_path = Path("data/processed/merged_solar_generation.csv")
    df_raw = pd.read_csv(data_path)
    df_std = audit_generation_features_and_leakage(df_raw)
