"""
Feature Correlation and Redundancy Analysis Module
Computes Pearson and Spearman matrices, detects collinearity clusters, and generates the correlation heatmap.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.feature_engineering.time_features import extract_time_features
from backend.feature_engineering.weather_features import extract_weather_features
from backend.feature_engineering.generation_features import standardize_generation_units
from backend.feature_engineering.categorical_encoding import encode_categorical_features

def analyze_correlation_and_redundancy(df: pd.DataFrame, output_fig_dir: Path = None):
    # Select engineered features
    features_to_analyze = [
        # Targets
        'AC_POWER', 'DC_POWER_KW',
        # Weather
        'IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'MODULE_TEMPERATURE',
        'AMBIENT_TEMPERATURE', 'TEMP_DIFF', 'IRR_X_MOD_TEMP', 'IRR_X_AMB_TEMP',
        # Time
        'HOUR', 'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT',
        # Encoded Tiers & Plant
        'IS_PLANT_2', 'IRRADIATION_TIER_ORD', 'MODULE_TEMP_TIER_ORD'
    ]
    
    # Filter columns that exist
    cols = [c for c in features_to_analyze if c in df.columns]
    corr_df = df[cols].dropna()

    # 1. Pearson Correlation Matrix
    pearson_corr = corr_df.corr(method='pearson')
    
    # 2. Spearman Correlation Matrix
    spearman_corr = corr_df.corr(method='spearman')

    # 3. Target Correlations Table
    target_corrs = pd.DataFrame({
        'Feature': cols,
        'Pearson r (AC_POWER)': pearson_corr['AC_POWER'],
        'Spearman rho (AC_POWER)': spearman_corr['AC_POWER'],
        'Pearson r (DC_POWER_KW)': pearson_corr['DC_POWER_KW'],
        'Spearman rho (DC_POWER_KW)': spearman_corr['DC_POWER_KW']
    }).reset_index(drop=True)
    target_corrs = target_corrs.sort_values(by='Pearson r (AC_POWER)', ascending=False).reset_index(drop=True)

    # 4. Redundancy & Multicollinearity Clusters (|r| >= 0.85 between predictors)
    predictors = [c for c in cols if c not in ['AC_POWER', 'DC_POWER_KW']]
    pred_corr = pearson_corr.loc[predictors, predictors]
    
    high_corr_pairs = []
    for i in range(len(predictors)):
        for j in range(i + 1, len(predictors)):
            p1 = predictors[i]
            p2 = predictors[j]
            val = pred_corr.loc[p1, p2]
            if abs(val) >= 0.85:
                high_corr_pairs.append({
                    'Feature 1': p1,
                    'Feature 2': p2,
                    'Pearson r': val,
                    'Relationship / Physical Explanation': explain_pair(p1, p2)
                })
    high_corr_df = pd.DataFrame(high_corr_pairs).sort_values(by='Pearson r', key=abs, ascending=False)

    # 5. Generate Heatmap Figure
    if output_fig_dir:
        output_fig_dir.mkdir(parents=True, exist_ok=True)
        fig_path = output_fig_dir / "01_feature_correlation_heatmap.png"
        
        plt.figure(figsize=(14, 11))
        mask = np.triu(np.ones_like(pearson_corr, dtype=bool))
        sns.heatmap(
            pearson_corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1.0,
            vmax=1.0,
            cbar_kws={'label': 'Pearson Correlation (r)'},
            linewidths=0.5
        )
        plt.title("Phase 6: Feature Correlation & Multicollinearity Heatmap", fontsize=14, fontweight='bold', pad=15)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        plt.close()
        print(f"Saved correlation heatmap to: {fig_path}")

    return target_corrs, high_corr_df

def explain_pair(f1, f2):
    pair = set([f1, f2])
    if 'IRRADIATION' in pair and 'EFFECTIVE_IRRADIANCE' in pair:
        return "Direct mathematical derivative derated by temperature. Choose one for linear regression."
    if 'IRRADIATION' in pair and 'IRR_X_MOD_TEMP' in pair:
        return "Non-linear interaction term tightly coupled to irradiance. Essential for non-linear effects."
    if 'IRRADIATION' in pair and 'MODULE_TEMPERATURE' in pair:
        return "Severe meteorological collinearity (r=0.95). Replace with TEMP_DIFF in OLS models."
    if 'HOUR' in pair and 'TIME_DECIMAL' in pair:
        return "Exact collinear calendar coordinates. Use TIME_DECIMAL or cyclical sin/cos."
    if 'IRRADIATION' in pair and 'IRRADIATION_TIER_ORD' in pair:
        return "Ordinal discretization of continuous irradiance. High redundancy."
    if 'TEMP_DIFF' in pair and 'MODULE_TEMPERATURE' in pair:
        return "Mathematical derivative. TEMP_DIFF isolates solar gain from ambient baseline."
    return "High linear collinearity. Requires regularization (Ridge/Lasso) or tree models."

def run_correlation_audit():
    data_path = Path("data/processed/merged_solar_generation.csv")
    df_raw = pd.read_csv(data_path)
    df_step1 = extract_time_features(df_raw)
    df_step2 = extract_weather_features(df_step1)
    df_step3 = standardize_generation_units(df_step2)
    df_step4 = encode_categorical_features(df_step3)
    
    fig_dir = PROJECT_ROOT / "docs" / "figures" / "phase6"
    target_corrs, high_corr_df = analyze_correlation_and_redundancy(df_step4, output_fig_dir=fig_dir)
    
    print("=" * 70)
    print("TASK 8: FEATURE CORRELATION AND REDUNDANCY ANALYSIS")
    print("=" * 70)
    
    print("\n--- 1. Correlations with Targets (Sorted by Pearson r with AC_POWER) ---")
    print(target_corrs.to_string(index=False))
    
    print("\n--- 2. High Predictor Collinearity Clusters (|r| >= 0.85) ---")
    print(high_corr_df.to_string(index=False))

if __name__ == "__main__":
    run_correlation_audit()
