"""
Target-Specific Feature Selection Module
Formalizes feature sets for DC_POWER and AC_POWER prediction, documenting all inclusion/exclusion rules.
"""

from pathlib import Path
import pandas as pd

# Core Candidate Pool Audit
FEATURE_DECISIONS = [
    {
        "Feature": "IRRADIATION",
        "Type": "Continuous Weather",
        "Role in DC Model": "RETAINED (Primary)",
        "Role in AC Model": "RETAINED (Primary)",
        "Justification": "Primary physical driver (r = +0.885, MI = 1.810). Direct photon excitation mechanism."
    },
    {
        "Feature": "EFFECTIVE_IRRADIANCE",
        "Type": "Engineered Thermodynamic",
        "Role in DC Model": "RETAINED (Primary)",
        "Role in AC Model": "RETAINED (Primary)",
        "Justification": "Highest linear correlation (r = +0.888, MI = 1.782). Accounts for PV temperature derate (-0.4%/°C)."
    },
    {
        "Feature": "MODULE_TEMPERATURE",
        "Type": "Continuous Weather",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Critical thermodynamic baseline (MI = 1.075). Combined with ambient temp to measure cell heating."
    },
    {
        "Feature": "AMBIENT_TEMPERATURE",
        "Type": "Continuous Weather",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Environmental boundary condition (MI = 0.781). Determines ambient heat dissipation."
    },
    {
        "Feature": "TEMP_DIFF",
        "Type": "Engineered Thermodynamic",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Thermal gradient Delta T = T_mod - T_amb (r = +0.879, MI = 1.237). Breaks collinearity in linear models."
    },
    {
        "Feature": "IRR_X_MOD_TEMP",
        "Type": "Engineered Interaction",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Non-linear interaction term (MI = 1.641). Allows marginal irradiance gain to vary with panel temperature."
    },
    {
        "Feature": "TIME_DECIMAL",
        "Type": "Continuous Time",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "High Mutual Information (MI = 1.107). Captures 15-minute diurnal sun elevation."
    },
    {
        "Feature": "HOUR_SIN",
        "Type": "Cyclical Time",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Trigonometric cyclic wave (MI = 0.530). Smooth diurnal transitions on the unit circle."
    },
    {
        "Feature": "HOUR_COS",
        "Type": "Cyclical Time",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Trigonometric cyclic wave (r = -0.787, MI = 0.996). Inverted solar elevation curve."
    },
    {
        "Feature": "IS_DAYLIGHT",
        "Type": "Binary Gate",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Astronomical day/night gate (MI = 0.564). Enables models to enforce zero power output at night."
    },
    {
        "Feature": "IS_PLANT_2",
        "Type": "Binary Categorical",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Site indicator. Controls for plant geographical, elevation, and inverter hardware capacity offsets."
    },
    {
        "Feature": "DAY_OF_YEAR",
        "Type": "Calendar Time",
        "Role in DC Model": "RETAINED",
        "Role in AC Model": "RETAINED",
        "Justification": "Seasonal progression across the 34-day monitoring window (MI = 0.122)."
    },
    {
        "Feature": "HOUR",
        "Type": "Integer Time",
        "Role in DC Model": "REJECTED (Redundant)",
        "Role in AC Model": "REJECTED (Redundant)",
        "Justification": "Collinear with TIME_DECIMAL (r = 0.9992). Lacks 15-minute intra-hour precision."
    },
    {
        "Feature": "IS_WEEKEND",
        "Type": "Binary Calendar",
        "Role in DC Model": "REJECTED (Uninformative)",
        "Role in AC Model": "REJECTED (Uninformative)",
        "Justification": "MI = 0.0009 (near zero). Photovoltaic physics is independent of human calendar weeks."
    },
    {
        "Feature": "DAILY_YIELD",
        "Type": "Cumulative Sensor",
        "Role in DC Model": "REJECTED (LEAKAGE)",
        "Role in AC Model": "REJECTED (LEAKAGE)",
        "Justification": "Direct target leakage. Running energy integral unavailable during prospective forecasting."
    },
    {
        "Feature": "TOTAL_YIELD",
        "Type": "Lifetime Sensor",
        "Role in DC Model": "REJECTED (LEAKAGE)",
        "Role in AC Model": "REJECTED (LEAKAGE)",
        "Justification": "Spurious time counter. Lifetime kWh creates non-stationary trends and artificial correlations."
    },
    {
        "Feature": "AC_POWER",
        "Type": "Target Variable",
        "Role in DC Model": "REJECTED (TARGET LEAKAGE)",
        "Role in AC Model": "TARGET (Y)",
        "Justification": "Downstream converted power. Cannot be used to predict upstream DC power."
    },
    {
        "Feature": "DC_POWER_KW",
        "Type": "Power Variable",
        "Role in DC Model": "TARGET (Y)",
        "Role in AC Model": "Scenario 1: REJECTED\nScenario 2: RETAINED",
        "Justification": "Scenario 1 (Weather Forecasting): Excluded to prevent leakage. Scenario 2 (Inverter Health): Included."
    }
]

# Definitive feature sets
DC_POWER_INPUT_FEATURES = [
    'IRRADIATION',
    'EFFECTIVE_IRRADIANCE',
    'MODULE_TEMPERATURE',
    'AMBIENT_TEMPERATURE',
    'TEMP_DIFF',
    'IRR_X_MOD_TEMP',
    'TIME_DECIMAL',
    'HOUR_SIN',
    'HOUR_COS',
    'IS_DAYLIGHT',
    'IS_PLANT_2',
    'DAY_OF_YEAR'
]

AC_POWER_WEATHER_FEATURES = [
    'IRRADIATION',
    'EFFECTIVE_IRRADIANCE',
    'MODULE_TEMPERATURE',
    'AMBIENT_TEMPERATURE',
    'TEMP_DIFF',
    'IRR_X_MOD_TEMP',
    'TIME_DECIMAL',
    'HOUR_SIN',
    'HOUR_COS',
    'IS_DAYLIGHT',
    'IS_PLANT_2',
    'DAY_OF_YEAR'
]

AC_POWER_DIAGNOSTIC_FEATURES = [
    'DC_POWER_KW',
    'MODULE_TEMPERATURE',
    'TEMP_DIFF',
    'IS_PLANT_2'
]

def display_feature_selection_summary():
    print("=" * 70)
    print("TASK 10: TARGET-SPECIFIC FEATURE SELECTION BLUEPRINT")
    print("=" * 70)
    
    df_decisions = pd.DataFrame(FEATURE_DECISIONS)
    print("\n--- 1. Candidate Features Inclusion / Exclusion Audit ---")
    print(df_decisions[['Feature', 'Role in DC Model', 'Role in AC Model', 'Justification']].to_string(index=False))
    
    print("\n--- 2. Selected Feature List for DC_POWER Prediction ---")
    print(f"Target: DC_POWER_KW (Standardized kW across Plant 1 & 2)")
    print(f"Total Selected Predictors ({len(DC_POWER_INPUT_FEATURES)}):")
    for i, col in enumerate(DC_POWER_INPUT_FEATURES, 1):
        print(f"  {i:>2}. {col}")
        
    print("\n--- 3. Selected Feature List for AC_POWER Prediction (Scenario 1: Weather-to-Grid) ---")
    print(f"Target: AC_POWER (Kilowatts)")
    print(f"Total Selected Predictors ({len(AC_POWER_WEATHER_FEATURES)}):")
    for i, col in enumerate(AC_POWER_WEATHER_FEATURES, 1):
        print(f"  {i:>2}. {col}")

    print("\n--- 4. Selected Feature List for AC_POWER Prediction (Scenario 2: Inverter Diagnostic) ---")
    print(f"Target: AC_POWER (Kilowatts)")
    print(f"Total Selected Predictors ({len(AC_POWER_DIAGNOSTIC_FEATURES)}):")
    for i, col in enumerate(AC_POWER_DIAGNOSTIC_FEATURES, 1):
        print(f"  {i:>2}. {col}")

if __name__ == "__main__":
    display_feature_selection_summary()
