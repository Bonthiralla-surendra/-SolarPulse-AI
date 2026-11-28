# Phase 8: Additional Model Development and Model Comparison Report

**Project Title:** Solar Power Generation  
**Phase:** 8 — Additional Model Development and Model Comparison  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Engineered Master Dataset:** [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ rows, 40 features)  
**Trained Model Artifacts (`saved_models/`):**  
- Linear Regression (DC): [`saved_models/linear_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_dc.pkl) ($1.97	ext{ KB}$)  
- Linear Regression (AC): [`saved_models/linear_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_ac.pkl) ($1.97	ext{ KB}$)  
- Ridge Regression (DC): [`saved_models/ridge_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/ridge_regression_dc.pkl) ($1.83	ext{ KB}$)  
- Ridge Regression (AC): [`saved_models/ridge_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/ridge_regression_ac.pkl) ($1.83	ext{ KB}$)  
- Random Forest (DC): [`saved_models/random_forest_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/random_forest_dc.pkl) ($33.94	ext{ MB}$)  
- Random Forest (AC): [`saved_models/random_forest_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/random_forest_ac.pkl) ($34.04	ext{ MB}$)  
- Dummy Regressor (DC): [`saved_models/dummy_regressor_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/dummy_regressor_dc.pkl) ($847	ext{ B}$)  
- Dummy Regressor (AC): [`saved_models/dummy_regressor_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/dummy_regressor_ac.pkl) ($847	ext{ B}$)  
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
- **Mechanism:** Solves for vector $eta$ minimizing the sum of squared residuals: $\min_{eta} \|y - Xeta\|_2^2$.
- **Role in Solar:** Fast, fully explainable parametric baseline establishing physical linear relationships.
- **Limitation:** Cannot capture sharp physical cutoffs (e.g., inverters turning on/off at dawn/dusk) and predicts negative power values at night without clipping.

### 2.2 Ridge Regression ($L_2$ Regularization)
- **Mechanism:** Augments the least-squares objective with a penalty proportional to the sum of squared coefficients:
  $$\min_{eta} \|y - Xeta\|_2^2 + lpha \|eta\|_2^2$$
- **Role in Solar:** Stabilizes weights when meteorological features are highly collinear (e.g., $r = +0.9511$ between `IRRADIATION` and `MODULE_TEMPERATURE`), preventing volatile weight swings.
- **Tuning:** Optimal penalty parameter $lpha = 100.0$ was identified using 5-fold `TimeSeriesSplit` cross-validation on the training set.

### 2.3 Random Forest Regression (Non-Linear Ensemble)
- **Mechanism:** Constructs an ensemble of $B=100$ decorrelated decision trees using bootstrap aggregation (bagging) and random subspace feature selection ($m = 80\%$ features per split):
  $$\hat{f}_{	ext{rf}}(x) = rac{1}{B} \sum_{b=1}^B T_b(x)$$
- **Role in Solar:** Excels at modeling tabular time-series data with zero-inflated target variables. Decision trees naturally partition nighttime observations ($0	ext{ kW}$) into dedicated leaf nodes, completely preventing negative prediction artifacts.

### 2.4 Dummy Regressor (Naive Mean Baseline)
- **Mechanism:** Ignores all input predictors $X$ and always predicts the sample mean of the training target: $\hat{y} = ar{y}_{	ext{train}}$.
  - Mean DC Power: $292.15	ext{ kW}$
  - Mean AC Power: $285.66	ext{ kW}$
- **Role in Solar:** Establishes the performance floor. If an ML model cannot significantly beat this naive guess, it has failed to learn real physical relationships.

---

## 3. Dataset & Feature Engineering

All models utilized the master dataset [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ observations, 0 missing values).

### 12 Selected Predictor Features:
1. `IRRADIATION`: Raw plane-of-array solar irradiance ($	ext{kW/m}^2$).
2. `EFFECTIVE_IRRADIANCE`: Solar angle-adjusted optical irradiance.
3. `MODULE_TEMPERATURE`: PV panel surface temperature ($^\circ	ext{C}$).
4. `AMBIENT_TEMPERATURE`: Surrounding air temperature ($^\circ	ext{C}$).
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

1. **Test MAE Benchmark (`01_mae_comparison.png`):** Demonstrates Random Forest's massive $34.9\%$ error reduction over Linear models ($40.56	ext{ kW}$ vs. $62.30	ext{ kW}$).
2. **Test RMSE Benchmark (`02_rmse_comparison.png`):** Shows Random Forest lowering peak outlier errors ($117.88	ext{ kW}$ vs. $128.37	ext{ kW}$).
3. **Test $R^2$ Score Benchmark (`03_r2_comparison.png`):** Highlights explained variance climbing to $87.5\%$ for Random Forest, compared to $-2.4\%$ for Dummy.
4. **Actual vs. Predicted Subplots (`04_actual_vs_predicted_comparison.png`):** Illustrates how Random Forest perfectly clamps to the zero baseline at night without producing negative predictions.
5. **Cross-Target Benchmark (`05_dc_vs_ac_performance_comparison.png`):** Confirms consistent inverter-coupled performance between DC and AC power models.

---

## 8. Key Findings & Insights

1. **Random Forest is the Dominant Architecture:**
   - Achieves lowest MAE ($40.56	ext{ kW}$ DC / $39.12	ext{ kW}$ AC) and highest $R^2$ ($0.8736$ DC / $0.8752$ AC).
   - Its piecewise step-function architecture mirrors the physical reality of solar plants: sharp sunrise turn-on, thermal saturation at midday, and zero production at night.
2. **Linear Regression vs. Ridge Regression Parity:**
   - Linear and Ridge regression delivered virtually identical metrics on the test set ($R^2 pprox 0.850$, $	ext{MAE} pprox 61	ext{--}62	ext{ kW}$).
   - This occurs because Phase 6 feature engineering already curated high-signal features and engineered the physical interaction term `IRR_X_MOD_TEMP`, which largely stabilized the matrix condition number.
3. **Value of the ML Pipeline Over Baseline:**
   - Compared to the Dummy mean baseline ($295.0	ext{ kW}$ MAE), Random Forest eliminates **$86.2\%$ of prediction error**, proving that the weather sensors and temporal coordinates contain tremendous predictive signal.

---

## 9. Limitations

1. **Tree-Based Extrapolation:** Random Forest cannot extrapolate beyond the maximum irradiance or temperature observed during the training period. In anomalous heatwaves, predictions will flatline at the highest leaf value.
2. **Model Footprint:** Serialized Random Forest models require $\sim 34	ext{ MB}$ of storage each, compared to $< 2	ext{ KB}$ for Linear/Ridge pipelines. For cloud or edge deployment, memory footprint must be considered.
3. **Linear Model Clipping:** Linear and Ridge models require manual post-processing clamping ($\max(0, \hat{y})$) to prevent physically impossible negative power predictions during nighttime hours.

---

## 10. Preliminary Conclusion

Phase 8 conclusively demonstrates that tree-based non-linear ensemble models substantially outperform linear models in solar power forecasting. By capturing physical threshold effects and non-linear multi-variable interactions, **Random Forest Regression** emerges as our top-performing candidate model.

All trained models, comparison datasets, and diagnostic figures are fully preserved in `saved_models/`, `data/processed/`, and `docs/figures/phase8/`, providing a robust empirical foundation for in-depth residual analysis and operational error profiling in Phase 9.
