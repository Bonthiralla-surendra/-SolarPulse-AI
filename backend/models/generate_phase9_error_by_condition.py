"""
Phase 9 Task 6: Error Analysis by Operating Conditions
Evaluates MAE and RMSE across irradiation levels, diurnal hours, plants, and individual inverters.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.models.model_utils import (
    split_chronological_data,
    get_ac_modeling_data,
    get_dc_modeling_data,
    TARGET_AC,
    TARGET_DC
)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
FIG_DIR = PROJECT_ROOT / "docs" / "figures" / "phase9"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def analyze_error_by_conditions():
    print("=" * 75)
    print("PHASE 9 - TASK 6: ERROR ANALYSIS BY OPERATING CONDITIONS")
    print("=" * 75)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "processed" / "featured_solar_generation.csv"
    df = pd.read_csv(data_path)
    train_df, test_df = split_chronological_data(df)
    test_df = test_df.copy()

    # 2. Load Models
    models_dir = PROJECT_ROOT / "saved_models"
    rf_ac = joblib.load(models_dir / "random_forest_ac.pkl")
    lr_ac = joblib.load(models_dir / "linear_regression_ac.pkl")

    X_test_ac, y_test_ac = get_ac_modeling_data(test_df)
    test_df['y_pred_rf'] = rf_ac.predict(X_test_ac)
    test_df['y_pred_lr'] = lr_ac.predict(X_test_ac)
    test_df['abs_err_rf'] = np.abs(test_df['AC_POWER'] - test_df['y_pred_rf'])
    test_df['abs_err_lr'] = np.abs(test_df['AC_POWER'] - test_df['y_pred_lr'])

    # 3. Define Physically-Justified Operational Conditions
    # A. Solar Irradiance Bins
    # - Zero: 0.0 (Nighttime)
    # - Low: (0.0, 0.20] kW/m2 (Dawn/Dusk, low-light inverter threshold)
    # - Medium: (0.20, 0.60] kW/m2 (Normal daylight generation)
    # - High: > 0.60 kW/m2 (Peak solar insolation)
    conditions_irr = [
        test_df['IRRADIATION'] == 0.0,
        (test_df['IRRADIATION'] > 0.0) & (test_df['IRRADIATION'] <= 0.20),
        (test_df['IRRADIATION'] > 0.20) & (test_df['IRRADIATION'] <= 0.60),
        test_df['IRRADIATION'] > 0.60
    ]
    choices_irr = ['1. Zero (0.0 kW/m²)', '2. Low (0.0-0.2 kW/m²)', '3. Medium (0.2-0.6 kW/m²)', '4. High (>0.6 kW/m²)']
    test_df['IRR_REGIME'] = np.select(conditions_irr, choices_irr, default='Unknown')

    # B. Diurnal Time Bands
    hours = pd.to_datetime(test_df['DATE_TIME']).dt.hour
    conditions_time = [
        (hours < 6) | (hours >= 19),
        (hours >= 6) & (hours < 11),
        (hours >= 11) & (hours < 15),
        (hours >= 15) & (hours < 19)
    ]
    choices_time = ['1. Night (19:00-05:45)', '2. Morning Ramp (06:00-10:45)', '3. Midday Peak (11:00-14:45)', '4. Afternoon Decay (15:00-18:45)']
    test_df['TIME_BAND'] = np.select(conditions_time, choices_time, default='Unknown')

    # C. Plant Origin
    test_df['PLANT_LABEL'] = np.where(test_df['IS_PLANT_2'] == 1, 'Plant 2', 'Plant 1')

    # 4. Compute Metrics per Condition
    results = []

    def compute_subgroup_metrics(group_col, group_category_name):
        grouped = test_df.groupby(group_col)
        for val, grp in grouped:
            n_samples = len(grp)
            rf_mae = mean_absolute_error(grp['AC_POWER'], grp['y_pred_rf'])
            rf_rmse = np.sqrt(mean_squared_error(grp['AC_POWER'], grp['y_pred_rf']))
            lr_mae = mean_absolute_error(grp['AC_POWER'], grp['y_pred_lr'])
            lr_rmse = np.sqrt(mean_squared_error(grp['AC_POWER'], grp['y_pred_lr']))
            mean_actual = grp['AC_POWER'].mean()

            results.append({
                'Category': group_category_name,
                'Subgroup': str(val),
                'N_Samples': n_samples,
                'Mean_Actual_kW': round(mean_actual, 2),
                'RF_MAE_kW': round(rf_mae, 2),
                'RF_RMSE_kW': round(rf_rmse, 2),
                'LR_MAE_kW': round(lr_mae, 2),
                'LR_RMSE_kW': round(lr_rmse, 2),
            })

    compute_subgroup_metrics('IRR_REGIME', 'Irradiance Regime')
    compute_subgroup_metrics('TIME_BAND', 'Diurnal Time Band')
    compute_subgroup_metrics('PLANT_LABEL', 'Plant Facility')

    df_conditions = pd.DataFrame(results)

    print("\n--- Subgroup Performance Comparison (Random Forest vs. Linear Regression) ---")
    print(df_conditions.to_string(index=False))

    # 5. Inverter Level Analysis
    inv_grouped = test_df.groupby(['PLANT_LABEL', 'SOURCE_KEY']).agg(
        N_Samples=('AC_POWER', 'count'),
        Mean_Actual_kW=('AC_POWER', 'mean'),
        RF_MAE_kW=('abs_err_rf', 'mean'),
        LR_MAE_kW=('abs_err_lr', 'mean')
    ).reset_index()

    inv_grouped['RF_RMSE_kW'] = test_df.groupby(['PLANT_LABEL', 'SOURCE_KEY']).apply(
        lambda g: np.sqrt(mean_squared_error(g['AC_POWER'], g['y_pred_rf'])), include_groups=False
    ).values

    print("\n--- Inverter Discrepancy Overview ---")
    print(f"Total Unique Inverters Evaluated: {len(inv_grouped)}")
    top_best = inv_grouped.sort_values('RF_MAE_kW').head(3)
    top_worst = inv_grouped.sort_values('RF_MAE_kW', ascending=False).head(3)
    print("\nTop 3 Lowest Error Inverters (Best Model Alignment):")
    print(top_best[['PLANT_LABEL', 'SOURCE_KEY', 'Mean_Actual_kW', 'RF_MAE_kW', 'RF_RMSE_kW']].to_string(index=False))
    print("\nTop 3 Highest Error Inverters (Potential Soiling / Sensor Degradation):")
    print(top_worst[['PLANT_LABEL', 'SOURCE_KEY', 'Mean_Actual_kW', 'RF_MAE_kW', 'RF_RMSE_kW']].to_string(index=False))

    # 6. Save Artifact
    out_csv = PROJECT_ROOT / "data" / "processed" / "error_analysis_by_condition.csv"
    df_conditions.to_csv(out_csv, index=False)
    print(f"\nCondition error metrics saved to: {out_csv}")

    # 7. Visualization: Subgroup Comparison Bar Chart
    print("\nGenerating Diagnostic Chart: Error Analysis by Operating Conditions...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=300)

    # Subplot 1: Irradiance Regimes
    irr_df = df_conditions[df_conditions['Category'] == 'Irradiance Regime']
    irr_plot_df = pd.melt(irr_df, id_vars=['Subgroup'], value_vars=['RF_MAE_kW', 'LR_MAE_kW'],
                          var_name='Model', value_name='MAE_kW')
    irr_plot_df['Model'] = irr_plot_df['Model'].map({'RF_MAE_kW': 'Random Forest', 'LR_MAE_kW': 'Linear Regression'})
    sns.barplot(data=irr_plot_df, x='Subgroup', y='MAE_kW', hue='Model',
                palette={'Random Forest': '#2ecc71', 'Linear Regression': '#3498db'}, ax=axes[0])
    axes[0].set_title('MAE across Solar Irradiance Levels', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Irradiance Regime', fontsize=11)
    axes[0].set_ylabel('Test MAE (kW)', fontsize=11)
    axes[0].tick_params(axis='x', rotation=25)

    # Subplot 2: Time Bands
    time_df = df_conditions[df_conditions['Category'] == 'Diurnal Time Band']
    time_plot_df = pd.melt(time_df, id_vars=['Subgroup'], value_vars=['RF_MAE_kW', 'LR_MAE_kW'],
                           var_name='Model', value_name='MAE_kW')
    time_plot_df['Model'] = time_plot_df['Model'].map({'RF_MAE_kW': 'Random Forest', 'LR_MAE_kW': 'Linear Regression'})
    sns.barplot(data=time_plot_df, x='Subgroup', y='MAE_kW', hue='Model',
                palette={'Random Forest': '#2ecc71', 'Linear Regression': '#3498db'}, ax=axes[1])
    axes[1].set_title('MAE across Diurnal Time Bands', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Time of Day', fontsize=11)
    axes[1].set_ylabel('Test MAE (kW)', fontsize=11)
    axes[1].tick_params(axis='x', rotation=25)

    # Subplot 3: Plants
    plant_df = df_conditions[df_conditions['Category'] == 'Plant Facility']
    plant_plot_df = pd.melt(plant_df, id_vars=['Subgroup'], value_vars=['RF_MAE_kW', 'LR_MAE_kW'],
                            var_name='Model', value_name='MAE_kW')
    plant_plot_df['Model'] = plant_plot_df['Model'].map({'RF_MAE_kW': 'Random Forest', 'LR_MAE_kW': 'Linear Regression'})
    sns.barplot(data=plant_plot_df, x='Subgroup', y='MAE_kW', hue='Model',
                palette={'Random Forest': '#2ecc71', 'Linear Regression': '#3498db'}, ax=axes[2])
    axes[2].set_title('MAE across Solar Plants', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Plant Facility', fontsize=11)
    axes[2].set_ylabel('Test MAE (kW)', fontsize=11)

    plt.suptitle('Model Error Profiling across Real Operating Conditions (AC Power)', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig_path = FIG_DIR / "08_error_by_operating_conditions.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved: {fig_path.name}")

if __name__ == "__main__":
    analyze_error_by_conditions()
