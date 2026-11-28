"""
Weather-based Feature Engineering Module
Handles weather sensor imputation, thermodynamic thermal gradients, and interaction terms.
"""

from pathlib import Path
import numpy as np
import pandas as pd

def extract_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts weather and thermodynamic features.
    
    Operations:
      1. Forward-fill/Interpolate the 4 missing sensor values chronologically.
      2. TEMP_DIFF: Module Temperature - Ambient Temperature (Thermal gradient)
      3. IRRADIATION_TIER: Categorical sunlight intensity ('Zero', 'Low', 'Medium', 'High')
      4. MODULE_TEMP_TIER: Categorical module temperature ('Cool', 'Moderate', 'Hot')
      5. IRR_X_MOD_TEMP: Interaction of Irradiation and Module Temperature
      6. IRR_X_AMB_TEMP: Interaction of Irradiation and Ambient Temperature
      7. IRR_X_TEMP_DIFF: Interaction of Irradiation and Thermal Difference
      8. EFFECTIVE_IRRADIANCE: Temperature-corrected irradiance based on the standard PV temperature coefficient (-0.4%/°C)
    """
    df = df.copy()

    # 1. Clean missing values in weather sensor columns via chronological interpolation within plant
    weather_cols = ['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE']
    if df[weather_cols].isnull().sum().sum() > 0:
        # Sort chronologically by plant and date_time before interpolating
        df = df.sort_values(by=['PLANT_ID', 'DATE_TIME']).reset_index(drop=True)
        for col in weather_cols:
            df[col] = df.groupby('PLANT_ID')[col].transform(lambda group: group.interpolate(method='linear').ffill().bfill())

    # 2. Thermal Difference: Module Temp - Ambient Temp
    # Represents the heat gained by panels exclusively from absorbed sunlight and resistive losses
    df['TEMP_DIFF'] = df['MODULE_TEMPERATURE'] - df['AMBIENT_TEMPERATURE']

    # 3. Irradiation Tiers based on Phase 4 EDA and Phase 5 Kruskal-Wallis testing
    # - Zero: Exactly 0.0 W/m2 (Nighttime)
    # - Low: >0.0 to < 0.2 kW/m2 (Overcast / Dawn / Dusk)
    # - Medium: 0.2 to < 0.6 kW/m2 (Moderate sunlight)
    # - High: >= 0.6 kW/m2 (Peak direct sunlight)
    irr_conditions = [
        (df['IRRADIATION'] == 0.0),
        (df['IRRADIATION'] > 0.0) & (df['IRRADIATION'] < 0.2),
        (df['IRRADIATION'] >= 0.2) & (df['IRRADIATION'] < 0.6),
        (df['IRRADIATION'] >= 0.6)
    ]
    irr_choices = ['Zero', 'Low', 'Medium', 'High']
    df['IRRADIATION_TIER'] = np.select(irr_conditions, irr_choices, default='Zero')

    # 4. Module Temperature Tiers
    # Standard STC test temperature is 25°C. Hot is > 45°C where thermal degradation is severe.
    temp_conditions = [
        (df['MODULE_TEMPERATURE'] < 25.0),
        (df['MODULE_TEMPERATURE'] >= 25.0) & (df['MODULE_TEMPERATURE'] < 45.0),
        (df['MODULE_TEMPERATURE'] >= 45.0)
    ]
    temp_choices = ['Cool', 'Moderate', 'Hot']
    df['MODULE_TEMP_TIER'] = np.select(temp_conditions, temp_choices, default='Cool')

    # 5. Interaction Terms
    # In linear regression, beta_1*I + beta_2*T cannot model non-linear thermal efficiency.
    # The interaction term beta_3*(I * T) enables the marginal effect dY/dI = beta_1 + beta_3*T
    df['IRR_X_MOD_TEMP'] = df['IRRADIATION'] * df['MODULE_TEMPERATURE']
    df['IRR_X_AMB_TEMP'] = df['IRRADIATION'] * df['AMBIENT_TEMPERATURE']
    df['IRR_X_TEMP_DIFF'] = df['IRRADIATION'] * df['TEMP_DIFF']

    # 6. Physical Effective Irradiance (PV Temperature Degradation Model)
    # Standard Photovoltaic formula: P = P_STC * (G / G_STC) * [1 + gamma * (T_cell - 25°C)]
    # Typical silicon panel temperature coefficient gamma = -0.4% / °C = -0.004 / °C
    thermal_derate = 1.0 - 0.004 * (df['MODULE_TEMPERATURE'] - 25.0)
    # Clip thermal derate to realistic physical range [0.70, 1.10]
    thermal_derate = np.clip(thermal_derate, 0.70, 1.10)
    df['EFFECTIVE_IRRADIANCE'] = df['IRRADIATION'] * thermal_derate

    return df

def test_weather_features():
    data_path = Path("data/processed/merged_solar_generation.csv")
    df = pd.read_csv(data_path)
    df_feat = extract_weather_features(df)

    print("=" * 60)
    print("TASK 4: WEATHER-BASED FEATURE ENGINEERING VERIFICATION")
    print("=" * 60)
    print(f"Total Records Processed: {len(df_feat):,}")
    print(f"Remaining Missing Values: {df_feat[['IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'TEMP_DIFF', 'EFFECTIVE_IRRADIANCE']].isnull().sum().to_dict()}")

    new_cols = [
        'TEMP_DIFF', 'IRRADIATION_TIER', 'MODULE_TEMP_TIER',
        'IRR_X_MOD_TEMP', 'IRR_X_AMB_TEMP', 'IRR_X_TEMP_DIFF',
        'EFFECTIVE_IRRADIANCE'
    ]
    print(f"\nTotal New Weather Features Created: {len(new_cols)}")

    print("\n--- Descriptive Summary of New Continuous Features ---")
    print(df_feat[['TEMP_DIFF', 'IRR_X_MOD_TEMP', 'EFFECTIVE_IRRADIANCE']].describe().T[['mean', 'std', 'min', '50%', 'max']].to_string())

    print("\n--- Distribution of IRRADIATION_TIER ---")
    print(df_feat['IRRADIATION_TIER'].value_counts(normalize=True).apply(lambda v: f"{v*100:.2f}%").to_string())

    print("\n--- Distribution of MODULE_TEMP_TIER ---")
    print(df_feat['MODULE_TEMP_TIER'].value_counts(normalize=True).apply(lambda v: f"{v*100:.2f}%").to_string())

    print("\n--- Sample of High Irradiance Records showing TEMP_DIFF and Effective Irradiance ---")
    sample_daylight = df_feat[df_feat['IRRADIATION'] > 0.8].head(5)
    print(sample_daylight[['DATE_TIME', 'IRRADIATION', 'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'TEMP_DIFF', 'EFFECTIVE_IRRADIANCE']].to_string())

if __name__ == "__main__":
    test_weather_features()
