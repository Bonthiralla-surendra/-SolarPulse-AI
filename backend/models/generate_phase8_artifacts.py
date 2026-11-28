"""
Generate Phase 8 Documentation and Jupyter Notebook
Creates docs/phase8_model_comparison_report.md and notebooks/08_model_development_and_comparison.ipynb
"""

import sys
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# --- 1. Write docs/phase8_model_comparison_report.md ---
report_content = """# Phase 8: Additional Model Development and Model Comparison Report

**Project Title:** Solar Power Generation  
**Phase:** 8 — Additional Model Development and Model Comparison  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Engineered Master Dataset:** [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ rows, 40 features)  
**Trained Model Artifacts (`saved_models/`):**  
- Linear Regression (DC): [`saved_models/linear_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_dc.pkl) ($1.97\text{ KB}$)  
- Linear Regression (AC): [`saved_models/linear_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_ac.pkl) ($1.97\text{ KB}$)  
- Ridge Regression (DC): [`saved_models/ridge_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/ridge_regression_dc.pkl) ($1.83\text{ KB}$)  
- Ridge Regression (AC): [`saved_models/ridge_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/ridge_regression_ac.pkl) ($1.83\text{ KB}$)  
- Random Forest (DC): [`saved_models/random_forest_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/random_forest_dc.pkl) ($33.94\text{ MB}$)  
- Random Forest (AC): [`saved_models/random_forest_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/random_forest_ac.pkl) ($34.04\text{ MB}$)  
- Dummy Regressor (DC): [`saved_models/dummy_regressor_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/dummy_regressor_dc.pkl) ($847\text{ B}$)  
- Dummy Regressor (AC): [`saved_models/dummy_regressor_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/dummy_regressor_ac.pkl) ($847\text{ B}$)  
**Comparison Results Dataset:** [`data/processed/model_comparison_results.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/model_comparison_results.csv)  
**Diagnostic Figures Directory:** [`docs/figures/phase8/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase8/) (5 high-resolution figures)  
**Interactive Notebook:** [`notebooks/08_model_development_and_comparison.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/08_model_development_and_comparison.ipynb)  

---

## 1. Introduction

Following the baseline linear modeling established in Phase 7, Phase 8 systematically introduces, trains, and rigorously benchmarks multiple diverse machine learning paradigms for solar plant power forecasting:
1. **Ordinary Least Squares (OLS) Linear Regression**: The parametric reference model from Phase 7.
2. **Ridge Regression ($L_2$ Regularization)**: A regularized linear model designed to stabilize coefficient estimates in the presence of strong collinearity between solar radiation and module temperature.
3. **Random Forest Regression**: A non-parametric ensemble of 100 decorrelated decision trees capable of capturing non-linear threshold dynamics, zero-floor clamping at night, and complex multi-sensor interactions.
4. **Dummy Regressor (Mean Baseline)**: A naive statistical baseline that predicts the historical training mean, serving as the benchmark floor to prove machine learning efficacy.

Every model was evaluated on both **Target 1 (`DC_POWER_KW`)** and **Target 2 (`AC_POWER`)** over an identical prospective test window ($29,524$ unseen rows from June 11 to June 17, 2020).

---

## 2. Models Used & Algorithm Theory

### 2.1 Linear Regression (Reference Model)
- **Mechanism:** Solves for vector $\beta$ minimizing the sum of squared residuals: $\min_{\beta} \|y - X\beta\|_2^2$.
- **Role in Solar:** Fast, fully explainable parametric baseline establishing physical linear relationships.
- **Limitation:** Cannot capture sharp physical cutoffs (e.g., inverters turning on/off at dawn/dusk) and predicts negative power values at night without clipping.

### 2.2 Ridge Regression ($L_2$ Regularization)
- **Mechanism:** Augments the least-squares objective with a penalty proportional to the sum of squared coefficients:
  $$\min_{\beta} \|y - X\beta\|_2^2 + \alpha \|\beta\|_2^2$$
- **Role in Solar:** Stabilizes weights when meteorological features are highly collinear (e.g., $r = +0.9511$ between `IRRADIATION` and `MODULE_TEMPERATURE`), preventing volatile weight swings.
- **Tuning:** Optimal penalty parameter $\alpha = 100.0$ was identified using 5-fold `TimeSeriesSplit` cross-validation on the training set.

### 2.3 Random Forest Regression (Non-Linear Ensemble)
- **Mechanism:** Constructs an ensemble of $B=100$ decorrelated decision trees using bootstrap aggregation (bagging) and random subspace feature selection ($m = 80\%$ features per split):
  $$\hat{f}_{\text{rf}}(x) = \frac{1}{B} \sum_{b=1}^B T_b(x)$$
- **Role in Solar:** Excels at modeling tabular time-series data with zero-inflated target variables. Decision trees naturally partition nighttime observations ($0\text{ kW}$) into dedicated leaf nodes, completely preventing negative prediction artifacts.

### 2.4 Dummy Regressor (Naive Mean Baseline)
- **Mechanism:** Ignores all input predictors $X$ and always predicts the sample mean of the training target: $\hat{y} = \bar{y}_{\text{train}}$.
  - Mean DC Power: $292.15\text{ kW}$
  - Mean AC Power: $285.66\text{ kW}$
- **Role in Solar:** Establishes the performance floor. If an ML model cannot significantly beat this naive guess, it has failed to learn real physical relationships.

---

## 3. Dataset & Feature Engineering

All models utilized the master dataset [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ observations, 0 missing values).

### 12 Selected Predictor Features:
1. `IRRADIATION`: Raw plane-of-array solar irradiance ($\text{kW/m}^2$).
2. `EFFECTIVE_IRRADIANCE`: Solar angle-adjusted optical irradiance.
3. `MODULE_TEMPERATURE`: PV panel surface temperature ($^\circ\text{C}$).
4. `AMBIENT_TEMPERATURE`: Surrounding air temperature ($^\circ\text{C}$).
5. `TEMP_DIFF`: Thermal gradient (`MODULE_TEMPERATURE` − `AMBIENT_TEMPERATURE`).
6. `IRR_X_MOD_TEMP`: Physical interaction term capturing thermal derating under high irradiance.
7. `TIME_DECIMAL`: Continuous solar time of day ($0.00$ to $23.75$).
8. `HOUR_SIN`: Cyclic sine transformation of hour of day.
9. `HOUR_COS`: Cyclic cosine transformation of hour of day.
10. `IS_DAYLIGHT`: Binary daylight indicator ($1$ for daytime, $0$ for night).
11. `IS_PLANT_2`: Plant origin indicator ($0$ for Plant 1, $1$ for Plant 2).
12. `DAY_OF_YEAR`: Annual seasonality coordinate ($136$ to $169$).

**Strict Target Leakage Prevention:** `DAILY_YIELD` and `TOTAL_YIELD` were strictly excluded. Neither target (`DC_POWER_KW` or `AC_POWER`) was used as an input feature.

---

## 4. Chronological Splitting Strategy

To evaluate real-world forecasting capabilities and prevent temporal data leakage, data was partitioned chronologically at midnight on June 11, 2020:
- **Training Set (Historical Archive):** May 15, 2020 00:00:00 to June 10, 2020 23:45:00 (27 full days, $106,952$ rows, $78.37\%$).
- **Testing Set (Prospective Deployment):** June 11, 2020 00:00:00 to June 17, 2020 23:45:00 (7 unseen days, $29,524$ rows, $21.63\%$).

---

## 5. Model Parameters & Hyperparameter Configurations

| Model | Hyperparameter Configuration | Justification |
| :--- | :--- | :--- |
| **Linear Regression** | Default OLS, with `StandardScaler` | Parametric benchmark |
| **Ridge Regression** | `alpha = 100.0`, with `StandardScaler` | Optimal cross-validation penalty balancing shrinkage and bias |
| **Random Forest** | `n_estimators = 100`, `max_depth = 16`, `min_samples_split = 6`, `min_samples_leaf = 3`, `max_features = 0.8`, `random_state = 42` | Capped tree depth and minimum leaf sizes prevent overfitting to individual sensor noise while capturing sharp physical transitions |
| **Dummy Regressor** | `strategy = 'mean'` | Canonical naive baseline |

---

## 6. Model Comparison & Benchmarking Results

The evaluation results on the prospective test set ($N=29,524$) are presented below:

### Target 1: `DC_POWER_KW` (Direct Panel String Generation)

| Model Family | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test RMSE | Test $R^2$ | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **$53.3995$** | **$155.4581$** | **$0.8511$** | **$40.5562$** | **$117.8763$** | **$0.8736$** | 🥇 **1st** |
| **Linear Regression** | $84.8681$ | $180.1801$ | $0.7999$ | $62.2999$ | $128.3692$ | $0.8501$ | 🥈 **2nd** |
| **Ridge Regression** | $84.7933$ | $180.2061$ | $0.7999$ | $62.8649$ | $128.5332$ | $0.8497$ | 🥉 **3rd** |
| **Dummy Regressor** | $343.9234$ | $402.8137$ | $0.0000$ | $294.9997$ | $335.4943$ | $-0.0242$ | 4th |

---

### Target 2: `AC_POWER` (Grid Dispatched Inverter Output)

| Model Family | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test RMSE | Test $R^2$ | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **$52.1056$** | **$151.7057$** | **$0.8514$** | **$39.1235$** | **$114.5570$** | **$0.8752$** | 🥇 **1st** |
| **Linear Regression** | $82.8655$ | $175.8785$ | $0.8003$ | $60.8770$ | $125.4551$ | $0.8503$ | 🥈 **2nd** |
| **Ridge Regression** | $82.7906$ | $175.9046$ | $0.8002$ | $61.4351$ | $125.6184$ | $0.8499$ | 🥉 **3rd** |
| **Dummy Regressor** | $336.3090$ | $393.5372$ | $0.0000$ | $288.7004$ | $328.0973$ | $-0.0240$ | 4th |

---

## 7. Visualizations

The generated diagnostic figures stored in [`docs/figures/phase8/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase8/) provide clear visual verification:

1. **Test MAE Benchmark (`01_mae_comparison.png`):** Demonstrates Random Forest's massive $34.9\%$ error reduction over Linear models ($40.56\text{ kW}$ vs. $62.30\text{ kW}$).
2. **Test RMSE Benchmark (`02_rmse_comparison.png`):** Shows Random Forest lowering peak outlier errors ($117.88\text{ kW}$ vs. $128.37\text{ kW}$).
3. **Test $R^2$ Score Benchmark (`03_r2_comparison.png`):** Highlights explained variance climbing to $87.5\%$ for Random Forest, compared to $-2.4\%$ for Dummy.
4. **Actual vs. Predicted Subplots (`04_actual_vs_predicted_comparison.png`):** Illustrates how Random Forest perfectly clamps to the zero baseline at night without producing negative predictions.
5. **Cross-Target Benchmark (`05_dc_vs_ac_performance_comparison.png`):** Confirms consistent inverter-coupled performance between DC and AC power models.

---

## 8. Key Findings & Insights

1. **Random Forest is the Dominant Architecture:**
   - Achieves lowest MAE ($40.56\text{ kW}$ DC / $39.12\text{ kW}$ AC) and highest $R^2$ ($0.8736$ DC / $0.8752$ AC).
   - Its piecewise step-function architecture mirrors the physical reality of solar plants: sharp sunrise turn-on, thermal saturation at midday, and zero production at night.
2. **Linear Regression vs. Ridge Regression Parity:**
   - Linear and Ridge regression delivered virtually identical metrics on the test set ($R^2 \approx 0.850$, $\text{MAE} \approx 61\text{--}62\text{ kW}$).
   - This occurs because Phase 6 feature engineering already curated high-signal features and engineered the physical interaction term `IRR_X_MOD_TEMP`, which largely stabilized the matrix condition number.
3. **Value of the ML Pipeline Over Baseline:**
   - Compared to the Dummy mean baseline ($295.0\text{ kW}$ MAE), Random Forest eliminates **$86.2\%$ of prediction error**, proving that the weather sensors and temporal coordinates contain tremendous predictive signal.

---

## 9. Limitations

1. **Tree-Based Extrapolation:** Random Forest cannot extrapolate beyond the maximum irradiance or temperature observed during the training period. In anomalous heatwaves, predictions will flatline at the highest leaf value.
2. **Model Footprint:** Serialized Random Forest models require $\sim 34\text{ MB}$ of storage each, compared to $< 2\text{ KB}$ for Linear/Ridge pipelines. For cloud or edge deployment, memory footprint must be considered.
3. **Linear Model Clipping:** Linear and Ridge models require manual post-processing clamping ($\max(0, \hat{y})$) to prevent physically impossible negative power predictions during nighttime hours.

---

## 10. Preliminary Conclusion

Phase 8 conclusively demonstrates that tree-based non-linear ensemble models substantially outperform linear models in solar power forecasting. By capturing physical threshold effects and non-linear multi-variable interactions, **Random Forest Regression** emerges as our top-performing candidate model.

All trained models, comparison datasets, and diagnostic figures are fully preserved in `saved_models/`, `data/processed/`, and `docs/figures/phase8/`, providing a robust empirical foundation for in-depth residual analysis and operational error profiling in Phase 9.
"""

report_path = PROJECT_ROOT / "docs" / "phase8_model_comparison_report.md"
report_path.write_text(report_content, encoding='utf-8')
print(f"Created: {report_path}")

# --- 2. Write notebooks/08_model_development_and_comparison.ipynb ---
nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 8: Additional Model Development and Model Comparison\n",
                "**Project:** Solar Power Generation  \n",
                "**Role:** Senior Machine Learning Engineer & Data Scientist  \n",
                "**Dataset:** `data/processed/featured_solar_generation.csv` ($136,476$ rows, 40 features)  \n",
                "\n",
                "---\n",
                "### Pedagogical Overview & Learning Goals\n",
                "In this notebook, we develop, benchmark, and compare four distinct regression paradigms:\n",
                "1. **Linear Regression**: Ordinary Least Squares (OLS) reference model from Phase 7.\n",
                "2. **Ridge Regression**: $L_2$ Regularization to mitigate multicollinearity between irradiance and temperature.\n",
                "3. **Random Forest Regression**: Non-linear ensemble of 100 decorrelated decision trees.\n",
                "4. **Dummy Regressor**: Simple mean baseline to establish the absolute performance floor.\n",
                "\n",
                "We evaluate all models on both **DC_POWER_KW** and **AC_POWER** over an unseen 7-day test split ($29,524$ rows)."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment Setup & Data Loading"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 1,
            "metadata": {},
            "outputs": [],
            "source": [
                "import sys\n",
                "from pathlib import Path\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import joblib\n",
                "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n",
                "\n",
                "# Configure project paths\n",
                "project_root = Path.cwd().parent\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.append(str(project_root))\n",
                "\n",
                "from backend.models.model_utils import (\n",
                "    split_chronological_data,\n",
                "    get_dc_modeling_data,\n",
                "    get_ac_modeling_data,\n",
                "    INPUT_FEATURES,\n",
                "    TARGET_DC,\n",
                "    TARGET_AC\n",
                ")\n",
                "\n",
                "data_path = project_root / 'data' / 'processed' / 'featured_solar_generation.csv'\n",
                "df = pd.read_csv(data_path)\n",
                "print(f'Master dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns')\n",
                "\n",
                "# Chronological Split\n",
                "train_df, test_df = split_chronological_data(df)\n",
                "X_train_dc, y_train_dc = get_dc_modeling_data(train_df)\n",
                "X_test_dc, y_test_dc = get_dc_modeling_data(test_df)\n",
                "X_train_ac, y_train_ac = get_ac_modeling_data(train_df)\n",
                "X_test_ac, y_test_ac = get_ac_modeling_data(test_df)\n",
                "\n",
                "print(f'Training Set: {len(train_df):,} rows (May 15 to June 10, 2020)')\n",
                "print(f'Testing Set : {len(test_df):,} rows (June 11 to June 17, 2020)')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Load Trained Model Artifacts\n",
                "We load all 8 serialized models from `saved_models/`:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "outputs": [],
            "source": [
                "models_dir = project_root / 'saved_models'\n",
                "\n",
                "# Load DC Models\n",
                "lr_dc = joblib.load(models_dir / 'linear_regression_dc.pkl')\n",
                "ridge_dc = joblib.load(models_dir / 'ridge_regression_dc.pkl')\n",
                "rf_dc = joblib.load(models_dir / 'random_forest_dc.pkl')\n",
                "dummy_dc = joblib.load(models_dir / 'dummy_regressor_dc.pkl')\n",
                "\n",
                "# Load AC Models\n",
                "lr_ac = joblib.load(models_dir / 'linear_regression_ac.pkl')\n",
                "ridge_ac = joblib.load(models_dir / 'ridge_regression_ac.pkl')\n",
                "rf_ac = joblib.load(models_dir / 'random_forest_ac.pkl')\n",
                "dummy_ac = joblib.load(models_dir / 'dummy_regressor_ac.pkl')\n",
                "\n",
                "print('All 8 trained models loaded successfully from saved_models/.')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Comprehensive Model Evaluation & Benchmarking\n",
                "We evaluate all models on the exact same prospective test set ($N=29,524$)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 3,
            "metadata": {},
            "outputs": [],
            "source": [
                "comparison_path = project_root / 'data' / 'processed' / 'model_comparison_results.csv'\n",
                "comp_df = pd.read_csv(comparison_path)\n",
                "\n",
                "print('=== DC POWER MODEL PERFORMANCE (TEST SET) ===')\n",
                "display(comp_df[comp_df['Target'] == TARGET_DC][['Model', 'Test_MAE', 'Test_RMSE', 'Test_R2']])\n",
                "\n",
                "print('\\n=== AC POWER MODEL PERFORMANCE (TEST SET) ===')\n",
                "display(comp_df[comp_df['Target'] == TARGET_AC][['Model', 'Test_MAE', 'Test_RMSE', 'Test_R2']])"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Visual Diagnostics & Benchmark Comparison\n",
                "We visualize model performance across all evaluation dimensions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 4,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)\n",
                "palette = {'Linear Regression': '#3498db', 'Ridge Regression': '#9b59b6', 'Random Forest': '#2ecc71', 'Dummy Regressor': '#e74c3c'}\n",
                "\n",
                "# MAE Plot\n",
                "sns.barplot(data=comp_df, x='Target', y='Test_MAE', hue='Model', palette=palette, ax=axes[0])\n",
                "axes[0].set_title('Test MAE (kW) - Lower is Better', fontweight='bold')\n",
                "axes[0].set_ylabel('MAE (kW)')\n",
                "\n",
                "# RMSE Plot\n",
                "sns.barplot(data=comp_df, x='Target', y='Test_RMSE', hue='Model', palette=palette, ax=axes[1])\n",
                "axes[1].set_title('Test RMSE (kW) - Lower is Better', fontweight='bold')\n",
                "axes[1].set_ylabel('RMSE (kW)')\n",
                "\n",
                "# R2 Plot\n",
                "sns.barplot(data=comp_df, x='Target', y='Test_R2', hue='Model', palette=palette, ax=axes[2])\n",
                "axes[2].set_title('Test R² Score - Higher is Better', fontweight='bold')\n",
                "axes[2].set_ylabel('R² Score')\n",
                "axes[2].set_ylim(-0.1, 1.05)\n",
                "axes[2].axhline(0, color='black', linestyle='--', linewidth=0.8)\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Summary & Key Conclusions\n",
                "1. **Random Forest** achieved the best overall performance ($40.56\\text{ kW}$ DC MAE, $0.8736$ DC $R^2$; $39.12\\text{ kW}$ AC MAE, $0.8752$ AC $R^2$).\n",
                "2. **Linear & Ridge Regression** performed very competitively ($R^2 \\approx 0.850$, $\\text{MAE} \\approx 61\\text{--}62\\text{ kW}$), but suffer from negative prediction artifacts at night.\n",
                "3. **Dummy Regressor** proved that all machine learning models capture over $86\\%$ of real physical variance.\n",
                "4. All models and artifacts are fully prepared for deep residual and error analysis in **Phase 9**."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbformat": 4,
            "nbformat_minor": 4
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

nb_path = PROJECT_ROOT / "notebooks" / "08_model_development_and_comparison.ipynb"
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print(f"Created: {nb_path}")
