# Phase 6: Feature Engineering and Feature Selection Report

**Project Title:** Solar Power Generation  
**Phase:** 6 — Feature Engineering, Feature Selection, and ML-Ready Dataset Preparation  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Data Scientist, ML Engineer & Machine Learning Mentor  
**Master Dataset:** [`data/processed/merged_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_solar_generation.csv) ($N = 136,476$ rows, 10 columns)  
**Engineered Master Dataset:** [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ rows, 40 features)  
**Dedicated ML Datasets:**  
- DC Power Regression: [`data/processed/dc_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/dc_power_features.csv) ($136,476$ rows, 16 columns)  
- AC Power Regression: [`data/processed/ac_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/ac_power_features.csv) ($136,476$ rows, 16 columns)  
**Interactive Notebook:** [`notebooks/06_feature_engineering.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/06_feature_engineering.ipynb)  
**Figures Directory:** [`docs/figures/phase6/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/) (7 figures)  

---

## 1. Executive Summary

Phase 6 transitions the **Solar Power Generation** project from exploratory and inferential statistical analysis to **machine learning feature preparation**. The primary objective of this phase is to transform raw sensor readings and timestamps into high-information, leakage-free, mathematically sound predictors capable of maximizing the accuracy and physical interpretability of regression models in Phase 7.

Using domain knowledge of photovoltaic solid-state physics, thermodynamic heat transfer, and information theory, we processed $N = 136,476$ rows across 44 inverters and two utility-scale solar plants over 34 calendar days.

### Key Milestones & Breakthroughs:
1. **Photovoltaic Effective Irradiance Engineered**: We derived $G_{\text{eff}} = G \cdot [1 - 0.004 \cdot (T_{\text{module}} - 25^\circ\text{C})]$, which accounts for the negative thermal power loss coefficient of silicon solar cells. It emerged as the single highest-correlating linear predictor in the entire dataset ($r = +0.8883, \text{MI} = 1.782$).
2. **Thermal Gradient $\Delta T$ Solves Multicollinearity**: Raw `MODULE_TEMPERATURE` and `IRRADIATION` had an extreme collinearity of $r = +0.9511$. We engineered the thermal difference $\Delta T = T_{\text{module}} - T_{\text{ambient}}$ ($r = +0.8792$), isolating panel solar absorption while mitigating variance inflation in linear models.
3. **Hardware Discrepancy Resolved**: We discovered that Plant 1 recorded `DC_POWER` in deci-kW (factor of 10 higher). By engineering `DC_POWER_KW`, both plants converged to identical physical inverter conversion efficiency ($97.73\%$ vs $97.70\%$), enabling unified model training across both plants.
4. **Data Leakage Safeguards**: We audited and strictly excluded `DAILY_YIELD` (cumulative running energy) and `TOTAL_YIELD` (lifetime counter) from all feature candidate lists.
5. **Non-Linear Time Dynamics Captured**: While `TIME_DECIMAL` exhibited near-zero linear correlation ($|r| \approx 0.03$), Shannon Mutual Information revealed massive non-linear predictive importance ($\text{MI} = 1.107$). Cyclical trigonometric unit-circle projections (`HOUR_SIN`, `HOUR_COS`) were implemented.
6. **Production Datasets Exported**: Generated three production CSV files with zero missing values and zero duplicate keys.

---

## 2. Feature Engineering Objectives

1. Extract informative calendar and diurnal features from the `DATE_TIME` timestamp.
2. Formulate continuous cyclical time encodings ($\sin$, $\cos$) on the unit circle.
3. Engineer physics-guided meteorological features, thermal differentials, and interaction terms.
4. Harmonize plant hardware differences and standardize target units to Kilowatts.
5. Conduct an exhaustive data leakage audit to prevent prospective look-ahead bias.
6. Design mathematically sound categorical encoding schemes that avoid the dummy variable trap.
7. Evaluate feature scaling methodologies and establish train-test pipeline isolation protocols.
8. Diagnose feature redundancy and multicollinearity clusters.
9. Measure non-parametric feature importance via Shannon Mutual Information.
10. Export target-specific ML-ready datasets for `DC_POWER` and `AC_POWER` modeling.

---

## 3. Original Features Audit

The raw master dataset [`merged_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_solar_generation.csv) contains 10 columns:

| Column Name | Raw Dtype | Physical Meaning | Preprocessing / Feature Engineering Action |
| :--- | :--- | :--- | :--- |
| `DATE_TIME` | `object` (str) | Timestamp (15-min intervals) | Converted to datetime; extracted 13 calendar and cyclical features. |
| `PLANT_ID` | `int64` | Plant 1 (`4135001`) / Plant 2 (`4136001`) | Binary dummy encoded (`IS_PLANT_2`). |
| `SOURCE_KEY` | `object` (str) | Inverter hardware ID (44 unique) | Excluded from baseline global models (high cardinality). |
| `DC_POWER` | `float64` | Raw DC power | Standardized to `DC_POWER_KW` (Plant 1 divided by 10). |
| `AC_POWER` | `float64` | Inverter grid feed-in power (kW) | Primary Target 2 ($Y$). |
| `DAILY_YIELD` | `float64` | Running daily cumulative kWh | **REJECTED**: Direct target leakage. |
| `TOTAL_YIELD` | `float64` | Lifetime cumulative kWh counter | **REJECTED**: Spurious non-stationary time counter. |
| `AMBIENT_TEMPERATURE` | `float64` | Ambient air temperature ($^\circ C$) | Retained; used in thermal differential $\Delta T$. |
| `MODULE_TEMPERATURE` | `float64` | Panel surface temperature ($^\circ C$) | Retained; used in thermal differential and effective irradiance. |
| `IRRADIATION` | `float64` | Solar irradiance ($kW/m^2$) | Primary predictor; retained and used in interactions. |

---

## 4. Time-Based Feature Engineering

Solar generation is strictly driven by the Earth's diurnal rotation. We extracted 13 features from `DATE_TIME`:

### A. Calendar & Diurnal Features
1. **`TIME_DECIMAL`**: Continuous decimal hour ($\text{Hour} + \frac{\text{Minute}}{60.0}$). Preserves exact 15-minute resolution ($0.0, 0.25, 0.50, \dots, 23.75$).
2. **`DAY` & `MONTH`**: Day of month (1-31) and Month (5=May, 6=June).
3. **`DAY_OF_YEAR`**: Sequential day of the year (136-169).
4. **`WEEKDAY` & `IS_WEEKEND`**: Day of week (0=Monday, 6=Sunday). `IS_WEEKEND` was subsequently rejected based on Mutual Information ($\text{MI} = 0.0009$).
5. **`TIME_OF_DAY`**: Categorical solar bracket based on physical solar geometry:
   - `Night` ($<05:45$ or $\ge 19:00$)
   - `Early_Morning` ($05:45 - 08:00$)
   - `Morning` ($08:00 - 11:00$)
   - `Midday` ($11:00 - 14:30$)
   - `Afternoon` ($14:30 - 17:30$)
   - `Evening` ($17:30 - 19:00$)
6. **`IS_DAYLIGHT`**: Binary indicator ($1$ if $06:00 \le \text{time} \le 18:30$, else $0$). Acts as a physical zero-gate for regression models.

### B. Cyclical Trigonometric Transformations
Because time is cyclical (23:45 is only 15 minutes away from 00:00), linear numbers fail. We mapped decimal time onto a 2D unit circle:
$$\theta = 2\pi \times \frac{\text{TIME\_DECIMAL}}{24}$$
$$\text{HOUR\_SIN} = \sin(\theta), \quad \text{HOUR\_COS} = \cos(\theta)$$
- Unit radius verification: $\text{HOUR\_SIN}^2 + \text{HOUR\_COS}^2 = 1.000000$ across all rows.
- `HOUR_COS` correlates strongly with power ($r = -0.7866$) because it peaks at $-1.0$ at solar noon and $+1.0$ at midnight, naturally matching the inverted solar curve.

---

## 5. Weather-Based Feature Engineering

### A. Sensor Imputation
At timestamp `2020-06-03 14:00:00`, 4 inverters in Plant 1 had missing weather station readings. These were cleanly imputed using chronological linear interpolation within the plant series, achieving 100% complete records.

### B. Thermal Gradient Feature ($\Delta T$)
$$\Delta T = T_{\text{module}} - T_{\text{ambient}}$$
- **Physical Meaning**: Under sunlight, solar panels absorb solar energy and heat up well above ambient air temperature.
- **Range**: Minimum of $-3.98^\circ C$ (night radiative sky cooling) to maximum of $+35.24^\circ C$ (peak noon heating).
- **ML Advantage**: It exhibits $r = +0.8792$ with power output while breaking the direct $r = 0.95$ collinearity between module temperature and irradiance.

### C. Effective Irradiance ($G_{\text{eff}}$)
Photovoltaic silicon cells lose approximately $0.4\%$ efficiency for every degree Celsius above Standard Test Conditions ($25^\circ C$):
$$G_{\text{eff}} = G \times [1 - 0.004 \times (T_{\text{module}} - 25^\circ C)]$$
- Achieves Pearson $r = +0.8883$ and Spearman $\rho = +0.8981$ with AC power, outperforming raw irradiance ($r = +0.8848$).

### D. Physical Interaction Features
In linear regression models, terms are strictly additive: $\hat{y} = \beta_0 + \beta_1 I + \beta_2 T$. To allow the marginal return of solar irradiance $\frac{\partial \hat{y}}{\partial I}$ to depend on panel temperature, we engineered:
$$\text{IRR\_X\_MOD\_TEMP} = \text{IRRADIATION} \times \text{MODULE\_TEMPERATURE}$$
$$\text{IRR\_X\_AMB\_TEMP} = \text{IRRADIATION} \times \text{AMBIENT\_TEMPERATURE}$$
Both features achieved massive Mutual Information scores ($\text{MI} > 1.62$).

---

## 6. Generation-Related Features & Hardware Harmonization

### A. Unit Harmonization Discovery
Inspection revealed that Plant 1 recorded `DC_POWER` in deci-kW (peaking at $14,471.12$), whereas Plant 2 recorded `DC_POWER` in Kilowatts (peaking at $1,420.93\text{ kW}$).
We engineered:
$$\text{DC\_POWER\_KW} = \begin{cases} \text{DC\_POWER} / 10.0 & \text{if } \text{PLANT\_ID} = 4135001 \\ \text{DC\_POWER} & \text{if } \text{PLANT\_ID} = 4136001 \end{cases}$$

Active Inverter Conversion Efficiency:
$$\eta = \left( \frac{\text{AC\_POWER}}{\text{DC\_POWER\_KW}} \right) \times 100\%$$
- **Plant 1 Mean Active Efficiency:** **$97.73\%$**
- **Plant 2 Mean Active Efficiency:** **$97.70\%$**
This proves that both plants share identical real-world electrical conversion performance!

### B. Time-Lagged Features Specification
For prospective time-series forecasting, we designed `create_lagged_features(df)`:
- Lags: $t - 15\text{ min}$ and $t - 30\text{ min}$ for `AC_POWER` and `IRRADIATION`.
- **Leakage Prevention**: Data is sorted chronologically and grouped strictly by `['PLANT_ID', 'SOURCE_KEY']`, ensuring lag values never cross inverter or plant boundaries.

---

## 7. Categorical Encoding Strategy

| Categorical Feature | Cardinality | Encoding Scheme | Dummy Variable Trap Prevention |
| :--- | :--- | :--- | :--- |
| `PLANT_ID` | 2 | Binary Dummy (`IS_PLANT_2`) | Single column ($0$ for Plant 1, $1$ for Plant 2). Avoids perfect collinearity with the intercept. |
| `IRRADIATION_TIER` | 4 | Ordinal Integer ($0, 1, 2, 3$) | Preserves monotonic hierarchy: `Zero` < `Low` < `Medium` < `High`. |
| `MODULE_TEMP_TIER` | 3 | Ordinal Integer ($0, 1, 2$) | Preserves thermal progression: `Cool` < `Moderate` < `Hot`. |
| `TIME_OF_DAY` | 6 | One-Hot Encoding (`TOD_*`) | 5 dummy variables created; `'Night'` dropped as reference baseline. |
| `SOURCE_KEY` | 44 | Excluded from Base Model | High cardinality (44 inverters). Excluded to prevent high-dimensional sparsity and overfitting. |

---

## 8. Feature Scaling Strategy & Pipeline Safeguards

Continuous features occupy drastically different ranges (irradiance $[0, 1.22]$ vs temperatures $[18, 66]$ vs power $[0, 1447]$).

### Model Scaling Requirements:
- **Linear Models (OLS, Ridge, Lasso)**: **StandardScaler Mandatory**. Regularization penalties ($\lambda \sum \beta_j^2$) unfairly penalize features on smaller scales without standardization.
- **Support Vector Regression & KNN**: **StandardScaler Mandatory**. Euclidean distance is dominated by unscaled features with large ranges.
- **Tree-Based Models (Random Forest, XGBoost)**: **Scaling Invariant**. Decision tree splits evaluate rank ordering ($x_i > \text{threshold}$); monotonic scaling does not alter split points.
- **Target Variables (`DC_POWER_KW`, `AC_POWER`)**: **NOT Scaled**. Targets remain in physical Kilowatts so that $\text{RMSE}$ and $\text{MAE}$ report error in real-world engineering units.

### Data Leakage Safeguard Protocol:
Scalers must **never** be fitted on the entire dataset. In Phase 7, all scaling transformations will be wrapped inside `sklearn.pipeline.Pipeline`, guaranteeing that `scaler.fit()` executes exclusively on training folds during cross-validation.

---

## 9. Feature Correlation & Multicollinearity Analysis

The full correlation matrix was computed and visualized in [`01_feature_correlation_heatmap.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/01_feature_correlation_heatmap.png).

### Target Correlation Ranking:

| Feature Name | Pearson $r$ (`AC_POWER`) | Spearman $\rho$ (`AC_POWER`) | Pearson $r$ (`DC_POWER_KW`) |
| :--- | :--- | :--- | :--- |
| `DC_POWER_KW` | $+0.999996$ | $+1.000000$ | $+1.000000$ |
| `EFFECTIVE_IRRADIANCE` | $+0.888254$ | $+0.898066$ | $+0.888277$ |
| `IRRADIATION` | $+0.884804$ | $+0.898157$ | $+0.884898$ |
| `TEMP_DIFF` | $+0.879231$ | $+0.838127$ | $+0.879265$ |
| `IRR_X_AMB_TEMP` | $+0.865138$ | $+0.894933$ | $+0.865317$ |
| `IRR_X_MOD_TEMP` | $+0.853326$ | $+0.897902$ | $+0.853714$ |
| `MODULE_TEMPERATURE` | $+0.852370$ | $+0.800215$ | $+0.852352$ |
| `IRRADIATION_TIER_ORD` | $+0.851712$ | $+0.884974$ | $+0.851412$ |
| `HOUR_COS` | $-0.786630$ | $-0.845010$ | $-0.786153$ |
| `IS_DAYLIGHT` | $+0.671809$ | $+0.862914$ | $+0.671228$ |
| `AMBIENT_TEMPERATURE` | $+0.574221$ | $+0.600921$ | $+0.574090$ |
| `TIME_DECIMAL` | $+0.025992$ | $+0.037689$ | $+0.025983$ |
| `HOUR_SIN` | $-0.030747$ | $-0.039545$ | $-0.030758$ |
| `IS_PLANT_2` | $-0.087488$ | $-0.082094$ | $-0.087435$ |

---

## 10. Feature Importance via Shannon Mutual Information

Shannon Mutual Information ($I(X; Y) = H(Y) - H(Y \mid X)$) was computed across continuous and discrete features using the Kraskov-Stögbauer-Grassberger $k$-NN estimator:

| Feature Name | Mutual Information ($I$) | Pearson $\|r\|$ | Analytical Decision & Interpretation |
| :--- | :--- | :--- | :--- |
| `IRRADIATION` | **$1.810$** | $0.887$ | Primary physical driver. RETAINED. |
| `EFFECTIVE_IRRADIANCE` | **$1.782$** | $0.890$ | Temperature-derated primary driver. RETAINED. |
| `IRR_X_MOD_TEMP` | **$1.641$** | $0.854$ | Non-linear interaction term. RETAINED. |
| `IRR_X_AMB_TEMP` | **$1.627$** | $0.866$ | Thermal interaction term. RETAINED. |
| `TEMP_DIFF` | **$1.237$** | $0.880$ | Thermal gradient $\Delta T$. RETAINED. |
| `TIME_DECIMAL` | **$1.107$** | **$0.030$** | **Non-linear diurnal curve! Pearson misses it, MI catches it. RETAINED.** |
| `MODULE_TEMPERATURE`| **$1.075$** | $0.853$ | Panel thermal state. RETAINED. |
| `HOUR_COS` | **$0.996$** | $0.786$ | Cyclical solar noon curve. RETAINED. |
| `AMBIENT_TEMPERATURE`| **$0.781$** | $0.577$ | Ambient baseline. RETAINED. |
| `HOUR_SIN` | **$0.530$** | **$0.030$** | **Cyclical transition wave. Non-linear relevance confirmed. RETAINED.** |
| `IS_DAYLIGHT` | **$0.564$** | $0.672$ | Binary day/night gate. RETAINED. |
| `IS_PLANT_2` | **$0.012$** | $0.093$ | Site adjustment factor. RETAINED. |
| `IS_WEEKEND` | **$0.0009$** | $0.007$ | **Zero predictive signal. Photons are day-invariant. REJECTED.** |

---

## 11. Target-Specific Feature Selection

### Feature Set 1: `DC_POWER_KW` Prediction
- **Target ($Y$)**: `DC_POWER_KW` (Standardized Kilowatts)
- **Selected Input Features ($X$, 12 features)**:
  `['IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE', 'TEMP_DIFF', 'IRR_X_MOD_TEMP', 'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT', 'IS_PLANT_2', 'DAY_OF_YEAR']`
- **Leakage Rejections**: `AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`.

### Feature Set 2: `AC_POWER` Prediction (Scenario 1: Weather-to-Grid)
- **Target ($Y$)**: `AC_POWER` (Kilowatts)
- **Selected Input Features ($X$, 12 features)**:
  `['IRRADIATION', 'EFFECTIVE_IRRADIANCE', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE', 'TEMP_DIFF', 'IRR_X_MOD_TEMP', 'TIME_DECIMAL', 'HOUR_SIN', 'HOUR_COS', 'IS_DAYLIGHT', 'IS_PLANT_2', 'DAY_OF_YEAR']`
- **Leakage Rejections**: `DC_POWER`, `DC_POWER_KW`, `DAILY_YIELD`, `TOTAL_YIELD`.

### Feature Set 3: `AC_POWER` Prediction (Scenario 2: Inverter Diagnostic)
- **Target ($Y$)**: `AC_POWER` (Kilowatts)
- **Selected Input Features ($X$, 4 features)**:
  `['DC_POWER_KW', 'MODULE_TEMPERATURE', 'TEMP_DIFF', 'IS_PLANT_2']`

---

## 12. Final Exported ML Datasets Summary

| File Path | Rows ($N$) | Columns | File Size | Target Variable | Missing Values | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) | $136,476$ | 40 | $45.44\text{ MB}$ | Both (`DC_POWER_KW`, `AC_POWER`) | $0$ (Core features) | Comprehensive master feature store |
| [`data/processed/dc_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/dc_power_features.csv) | $136,476$ | 16 | $25.66\text{ MB}$ | `DC_POWER_KW` | **0** | Dedicated DC Power regression dataset |
| [`data/processed/ac_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/ac_power_features.csv) | $136,476$ | 16 | $25.63\text{ MB}$ | `AC_POWER` | **0** | Dedicated AC Power regression dataset |

---

## 13. Diagnostic Visualizations Catalog

The diagnostic plots generated in Phase 6 are stored in `docs/figures/phase6/`:

1. **[`01_feature_correlation_heatmap.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/01_feature_correlation_heatmap.png)**:
   - Full lower-triangle Pearson correlation heatmap covering all engineered weather, time, and target features.
2. **[`02_hour_vs_dc_power.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/02_hour_vs_dc_power.png)**:
   - Diurnal curve of standardized DC power (`DC_POWER_KW`) across 24 decimal hours, demonstrating seamless alignment between Plant 1 and Plant 2.
3. **[`03_hour_vs_ac_power.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/03_hour_vs_ac_power.png)**:
   - Diurnal AC power curve showing peak generation between 11:30 and 13:00 and zero output outside 06:00–18:30.
4. **[`04_irradiation_vs_power.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/04_irradiation_vs_power.png)**:
   - Side-by-side regression plots comparing raw Irradiance ($r = 0.885$) vs temperature-derated Effective Irradiance ($r = 0.888$).
5. **[`05_temp_diff_vs_power.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/05_temp_diff_vs_power.png)**:
   - Scatter plot of thermal gradient $\Delta T = T_{\text{mod}} - T_{\text{amb}}$ versus AC power, stratified by irradiance tier.
6. **[`06_feature_distributions.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/06_feature_distributions.png)**:
   - Multi-panel distribution grid of `IRRADIATION`, `TEMP_DIFF`, `HOUR_COS`, and `AC_POWER`.
7. **[`07_interaction_effects.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/07_interaction_effects.png)**:
   - Conditioned linear slopes of AC Power versus Irradiance across `Cool`, `Moderate`, and `Hot` module temperature tiers, visually demonstrating the thermal interaction effect.

---

## 14. Study Limitations

1. **Weather Sensor Spatial Pooling**: Weather data is recorded by a single central sensor station per plant. Localized cloud shading over specific inverter subarrays cannot be distinguished from whole-farm irradiance drops.
2. **Nighttime Zero-Inflation**: $49.54\%$ of all records have $0.0\text{ kW}$ generation. In Phase 7, two-stage modeling (classifier for day/night gate + regressor for daytime) or specialized zero-inflated loss functions will be considered.
3. **Short Monitoring Window**: 34 calendar days (May 15 to June 17) captures late spring / early summer. Long-term annual seasonality (winter sun elevation) cannot be evaluated without multi-year data.

---

## 15. Viva Voce & Interview Preparation

### Question 1: What is the difference between Feature Engineering and Feature Selection?
**Answer:** Feature engineering is the creative and domain-driven process of **creating new variables** from existing data (e.g. calculating thermal gradient $\Delta T = T_{\text{mod}} - T_{\text{amb}}$ or cyclical trigonometric sine/cosine of hour) to better expose underlying physical patterns to models. Feature selection is the disciplined process of **choosing the optimal subset** of features (and rejecting redundant, noisy, or leakage-inducing variables) to avoid the curse of dimensionality, eliminate multicollinearity, and improve generalization.

### Question 2: Why did you use Cyclical Encoding (sine and cosine) for the hour feature?
**Answer:** Conventional numbers are linear: a model sees $|23 - 0| = 23$, assuming that 23:45 is maximally distant from 00:00. However, time is circular: 23:45 is only 15 minutes away from midnight. By projecting decimal time onto a unit circle using $\sin(2\pi \cdot t / 24)$ and $\cos(2\pi \cdot t / 24)$, the model learns that midnight connects seamlessly to 00:00 without artificial step discontinuities.

### Question 3: Why was Mutual Information able to detect the importance of `TIME_DECIMAL` when Pearson correlation was near zero?
**Answer:** Pearson correlation ($r$) only detects **linear** relationships ($y = \beta x$). The daily solar generation curve is a symmetric bell curve: it rises from 06:00 to 12:00 and falls from 12:00 to 18:00. A straight linear line fitted through this symmetric curve has near-zero slope ($r \approx 0.03$). Shannon Mutual Information ($I(X; Y) = H(Y) - H(Y \mid X)$) measures the reduction in uncertainty of $Y$ given $X$ without assuming any functional form. It easily captures non-linear dependencies, ranking `TIME_DECIMAL` among the top predictors ($\text{MI} = 1.107$).

### Question 4: What is Data Leakage and how did you prevent it in this phase?
**Answer:** Data leakage occurs when training data contains information that would not be available during real-world inference. We prevented leakage by:
1. Rejecting `DAILY_YIELD` (running energy integral) and `TOTAL_YIELD` (lifetime counter).
2. Forbidding `AC_POWER` as an input for `DC_POWER`.
3. Forbidding `DC_POWER` in Weather-to-Grid forecasting models.
4. Enforcing pipeline isolation for feature scaling (fitting scalers strictly on training folds).

### Question 5: Why did you not scale the target variables `DC_POWER_KW` and `AC_POWER`?
**Answer:** Scaling target variables to $[0, 1]$ or standard normal $Z$-scores alters the units of the regression loss function. If target variables remain in physical Kilowatts (kW), evaluation metrics like $\text{RMSE} = 35.2\text{ kW}$ and $\text{MAE} = 18.4\text{ kW}$ can be immediately evaluated by plant engineers against grid interconnection standards.

---

## 16. Phase 6 Deliverables Sign-off

The following deliverables have been built, audited, and verified:
1. [`backend/feature_engineering/time_features.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/time_features.py)
2. [`backend/feature_engineering/weather_features.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/weather_features.py)
3. [`backend/feature_engineering/generation_features.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/generation_features.py)
4. [`backend/feature_engineering/categorical_encoding.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/categorical_encoding.py)
5. [`backend/feature_engineering/scaling_strategy.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/scaling_strategy.py)
6. [`backend/feature_engineering/correlation_and_redundancy.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/correlation_and_redundancy.py)
7. [`backend/feature_engineering/feature_importance_mi.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/feature_importance_mi.py)
8. [`backend/feature_engineering/feature_selection.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/feature_selection.py)
9. [`backend/feature_engineering/prepare_ml_data.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/feature_engineering/prepare_ml_data.py)
10. [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv)
11. [`data/processed/dc_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/dc_power_features.csv)
12. [`data/processed/ac_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/ac_power_features.csv)
13. [`docs/figures/phase6/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase6/) (7 diagnostic figures)
14. [`notebooks/06_feature_engineering.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/06_feature_engineering.ipynb)
15. [`docs/phase6_feature_engineering_report.md`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/phase6_feature_engineering_report.md)

**Phase 6 Status:** Complete & Ready for User Review.
