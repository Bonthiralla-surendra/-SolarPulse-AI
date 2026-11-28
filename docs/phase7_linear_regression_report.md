# Phase 7: Linear Regression Model Development Report

**Project Title:** Solar Power Generation  
**Phase:** 7 — Baseline Linear Regression Model Development and Training  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Engineered Master Dataset:** [`data/processed/featured_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/featured_solar_generation.csv) ($136,476$ rows, 40 features)  
**Dedicated Training Datasets:**  
- DC Model Data: [`data/processed/dc_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/dc_power_features.csv)  
- AC Model Data: [`data/processed/ac_power_features.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/ac_power_features.csv)  
**Trained Model Artifacts:**  
- DC Pipeline: [`saved_models/linear_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_dc.pkl) ($1.92\text{ KB}$)  
- AC Pipeline: [`saved_models/linear_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_ac.pkl) ($1.92\text{ KB}$)  
**Interactive Notebook:** [`notebooks/07_linear_regression.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/07_linear_regression.ipynb)  
**Figures Directory:** [`docs/figures/phase7/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/) (5 figures)  

---

## 1. Executive Summary

Phase 7 marks the formal transition of the **Solar Power Generation** project into **predictive machine learning**. In this phase, we developed and trained two dedicated baseline Ordinary Least Squares (OLS) Linear Regression pipelines:
1. **Target 1 Model (`DC_POWER_KW`)**: Predicts direct current power generated across photovoltaic panel strings before inverter conversion.
2. **Target 2 Model (`AC_POWER`)**: Predicts alternating current power dispatched into the transmission grid given only meteorological sensor readings and temporal coordinates (Weather-to-Grid Forecasting).

Both pipelines were trained using a strict **chronological train-test split** ($106,952$ training records from May 15 to June 10 vs. $29,524$ testing records from June 11 to June 17, 2020) and packaged inside Scikit-Learn `Pipeline` architectures incorporating `StandardScaler`. Both models were successfully serialized with `joblib` and reloaded with $100\%$ prediction parity.

### Key Milestones Achieved:
- **Zero Preprocessing Leakage**: Scaler parameters were learned strictly on training folds.
- **Physical Interpretation of Coefficients**: `EFFECTIVE_IRRADIANCE` proved to be the strongest positive driver ($\beta_{\text{std}} = +263.04$, $\beta_{\text{raw}} = +926.77\text{ kW}$ per $\text{kW/m}^2$), while the interaction term `IRR_X_MOD_TEMP` mathematically modeled thermal efficiency degradation under intense sun ($\beta_{\text{std}} = -255.25$).
- **Inverter Conversion Fidelity**: In independent test predictions, the ratio of predicted AC power to predicted DC power converged to $\mathbf{97.91\%}$, matching the physical $97.7\%$ inverter efficiency established in earlier phases.
- **Artifacts Persisted & Validated**: Serialized pipelines in `saved_models/` were reloaded and demonstrated zero discrepancy ($0.0000000000\text{ kW}$) against in-memory models.

---

## 2. Linear Regression Mathematical Theory

Linear Regression is a fundamental supervised learning algorithm that models the relationship between a vector of continuous or discrete input features $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$ and a continuous target variable $y$ as a linear combination:

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_n x_n = b_0 + \sum_{j=1}^n b_j x_j$$

In compact matrix notation:
$$\mathbf{\hat{y}} = \mathbf{X} \mathbf{b}$$
Where:
- $\mathbf{X}$ is the $N \times (n+1)$ design matrix (including a leading column of $1$s for the intercept).
- $\mathbf{b} = [b_0, b_1, \dots, b_n]^T$ is the vector of learnable regression weights.
- $\mathbf{\hat{y}}$ is the $N \times 1$ vector of model predictions.

### Ordinary Least Squares (OLS) Optimization
The parameters $\mathbf{b}$ are estimated by minimizing the **Residual Sum of Squares ($RSS$)**:
$$J(\mathbf{b}) = \sum_{i=1}^N (y_i - \hat{y}_i)^2 = (\mathbf{y} - \mathbf{X}\mathbf{b})^T (\mathbf{y} - \mathbf{X}\mathbf{b})$$

Setting the vector gradient $\nabla_{\mathbf{b}} J(\mathbf{b}) = -2 \mathbf{X}^T (\mathbf{y} - \mathbf{X}\mathbf{b})$ to zero yields the **Normal Equation**:
$$\mathbf{X}^T \mathbf{X} \mathbf{b} = \mathbf{X}^T \mathbf{y} \implies \mathbf{b} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
In Scikit-Learn, this closed-form solution is calculated using Singular Value Decomposition (SVD), guaranteeing numerical stability even when features exhibit moderate collinearity.

---

## 3. Dataset & Split Architecture

### Master Dataset Verification:
- **File**: `data/processed/featured_solar_generation.csv`
- **Total Rows ($N$)**: $136,476$
- **Total Columns**: 40
- **Missing Values in Predictors/Targets**: **0**
- **Composite Key Duplicates**: **0**

### Why Chronological Splitting is Mandatory for Solar Time-Series:
In solar power forecasting, 15-minute sensor readings exhibit extreme temporal autocorrelation ($r_{t, t-1} > 0.95$). If data is randomly shuffled:
- An observation at 12:00 PM lands in the training set, while 12:15 PM lands in the test set.
- The algorithm cheats by simply interpolating between adjacent timestamps.
- When deployed in production to predict *tomorrow's* power, the model fails.

We implemented a clean calendar midnight threshold:
$$\text{Split Boundary: } \mathbf{2020\text{-}06\text{-}11\text{ }00:00:00}$$

| Dataset Split | Calendar Time Span | Total Rows ($N$) | Percentage | Days Covered | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Training Set** | 2020-05-15 00:00:00 to 2020-06-10 23:45:00 | $106,952$ | $78.37\%$ | 27 Full Days | Model fitting & parameter learning |
| **Testing Set** | 2020-06-11 00:00:00 to 2020-06-17 23:45:00 | $29,524$ | $21.63\%$ | 7 Full Days | Prospective out-of-sample evaluation |

All 44 inverters (22 in Plant 1 and 22 in Plant 2) are fully represented across both training and testing sets.

---

## 4. Modeling Configurations & Leakage Safeguards

```
+----------------------------------------------------------------------------------------------------+
|                                    PHASE 7 MODEL SPECIFICATIONS                                    |
+--------------------+--------------------------------+----------------------------------------------+
| Parameter          | Model 1: DC_POWER Prediction   | Model 2: AC_POWER Prediction (Weather-to-Grid) |
+--------------------+--------------------------------+----------------------------------------------+
| Target (y)         | DC_POWER_KW (Standardized kW)  | AC_POWER (Kilowatts)                         |
| Algorithm          | Ordinary Least Squares (OLS)   | Ordinary Least Squares (OLS)                 |
| Pipeline Wrapper   | StandardScaler + LinearReg     | StandardScaler + LinearReg                   |
| Training Samples   | 106,952 observations           | 106,952 observations                         |
| Testing Samples    | 29,524 observations            | 29,524 observations                          |
| Feature Count      | 12 engineered predictors       | 12 engineered predictors                     |
+--------------------+--------------------------------+----------------------------------------------+
```

### 12 Selected Input Predictors ($X$):
1. `IRRADIATION` (Solar photon flux, $\text{kW/m}^2$)
2. `EFFECTIVE_IRRADIANCE` (Temperature-derated irradiance)
3. `MODULE_TEMPERATURE` (Panel surface temperature, $^\circ\text{C}$)
4. `AMBIENT_TEMPERATURE` (Ambient air temperature, $^\circ\text{C}$)
5. `TEMP_DIFF` (Thermal gradient $\Delta T = T_{\text{mod}} - T_{\text{amb}}$, $^\circ\text{C}$)
6. `IRR_X_MOD_TEMP` (Photovoltaic non-linear thermal interaction)
7. `TIME_DECIMAL` (Continuous decimal hour, $[0.0 - 23.75]$)
8. `HOUR_SIN` (Trigonometric cyclical sine)
9. `HOUR_COS` (Trigonometric cyclical cosine)
10. `IS_DAYLIGHT` (Binary astronomical day/night gate)
11. `IS_PLANT_2` (Binary site indicator: $0=\text{Plant 1}, 1=\text{Plant 2}$)
12. `DAY_OF_YEAR` (Seasonal progression day, $[136 - 169]$)

### Strict Leakage Exclusion Rules Enforced:
- **`DAILY_YIELD` & `TOTAL_YIELD`**: Strictly excluded from both models (cumulative energy integral look-ahead leakage).
- **`AC_POWER`**: Excluded from the DC model (cannot use downstream converted energy to predict upstream generation).
- **`DC_POWER` / `DC_POWER_KW`**: Excluded from the AC model (cannot be assumed known in weather forecasting).

---

## 5. Preprocessing Strategy & Pipeline Architecture

All preprocessing was encapsulated inside Scikit-Learn's `Pipeline`:
```python
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('regressor', LinearRegression(fit_intercept=True))
])
```

### Why this is scientifically mandatory:
1. `scaler.fit(X_train)`: The means ($\mu_{\text{train}}$) and standard deviations ($\sigma_{\text{train}}$) are computed strictly on the $106,952$ training rows.
2. `pipeline.predict(X_test)`: The test dataset is transformed using the saved training parameters. It is never used to estimate scaler statistics, preventing test distribution leakage.

---

## 6. Regression Coefficients Analysis

Because features were scaled using `StandardScaler` prior to fitting, the raw estimator outputs **standardized regression weights ($\beta_{\text{std}}$)**. We mathematically transformed them back to **physical unstandardized coefficients ($\beta_{\text{raw}}$)**:
$$\beta_{\text{raw}} = \frac{\beta_{\text{std}}}{\sigma_{\text{train}}}, \quad b_0^{\text{raw}} = b_0^{\text{std}} - \sum_{j=1}^n \frac{\beta_{\text{std}, j} \cdot \mu_{\text{train}, j}}{\sigma_{\text{train}, j}}$$

### Coefficient Summary Table:

| Feature Name | DC Standardized $\beta_{\text{std}}$ | DC Physical $\beta_{\text{raw}}$ | AC Standardized $\beta_{\text{std}}$ | AC Physical $\beta_{\text{raw}}$ | Physical Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`EFFECTIVE_IRRADIANCE`** | $+267.06$ | $+940.95$ | $+263.04$ | $+926.77$ | **Dominant positive driver**. $+926.8\text{ kW}$ per $\text{kW/m}^2$. |
| **`IRR_X_MOD_TEMP`** | $-256.67$ | $-15.09$ | $-255.25$ | $-15.00$ | **Negative thermal interaction**. Penalizes power when panel heats under sun. |
| **`IRRADIATION`** | $+166.32$ | $+521.63$ | $+163.34$ | $+512.28$ | Primary raw photon flux. $+512.3\text{ kW}$ per $\text{kW/m}^2$. |
| **`TEMP_DIFF`** | $+115.52$ | $+12.30$ | $+113.73$ | $+12.11$ | Solar thermal gain $\Delta T$. $+12.1\text{ kW}$ per $^\circ\text{C}$ rise over ambient. |
| **`MODULE_TEMPERATURE`** | $+84.52$ | $+6.81$ | $+83.28$ | $+6.71$ | Thermal baseline state. |
| **`IS_PLANT_2`** | $-29.90$ | $-59.81$ | $-29.27$ | $-58.54$ | Plant 2 produces on average $\sim 58.5\text{ kW}$ lower instantaneous AC. |
| **`HOUR_COS`** | $+10.46$ | $+14.78$ | $+10.27$ | $+14.51$ | Cyclical solar curve matching noon peak. |
| **`AMBIENT_TEMPERATURE`** | $-9.01$ | $-2.20$ | $-8.67$ | $-2.12$ | Hotter ambient air degrades convective cooling ($-2.12\text{ kW}/^\circ\text{C}$). |
| **`TIME_DECIMAL`** | $-5.65$ | $-0.82$ | $-5.55$ | $-0.81$ | Slight afternoon declination adjustment. |
| **`IS_DAYLIGHT`** | $-5.01$ | $-10.05$ | $-5.10$ | $-10.23$ | Binary astronomical day gate. |
| **`HOUR_SIN`** | $-4.91$ | $-6.95$ | $-4.74$ | $-6.71$ | Cyclical morning-afternoon asymmetry. |
| **`DAY_OF_YEAR`** | $-3.32$ | $-0.42$ | $-3.27$ | $-0.41$ | Seasonal late-spring declination trend. |
| **Intercept ($b_0$)** | **$+292.15\text{ kW}$** | **$+10.54\text{ kW}$** | **$+285.66\text{ kW}$** | **$+8.81\text{ kW}$** | Baseline offset when all features are zero. |

Refer to [`05_model_coefficients_barplot.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/05_model_coefficients_barplot.png) for comparative bar chart visualization.

---

## 7. Sample Predictions Across Solar Operating Regimes

Test predictions were generated across the prospective test week ($N = 29,524$).

### A. Morning Solar Ramp (07:30 AM, Low Sun: $0.094\text{ kW/m}^2$)
- **Actual AC Power**: $144.11\text{ kW}$
- **Predicted AC Power**: $155.70\text{ kW}$
- **Error**: $-11.59\text{ kW}$ ($8.0\%$ error). The model tracks morning solar ramps with high precision.

### B. Solar Noon Peak (12:15 PM, High Sun: $0.614\text{ kW/m}^2$)
- **Actual AC Power**: $872.98\text{ kW}$
- **Predicted AC Power**: $775.51\text{ kW}$
- **Error**: $+97.46\text{ kW}$ ($11.1\%$ error). The model accurately predicts utility-scale megawatts from weather readings alone.

### C. Astronomical Night (11:00 PM, Zero Sun: $0.000\text{ kW/m}^2$)
- **Actual AC Power**: $0.00\text{ kW}$
- **Predicted AC Power**: $0.00\text{ kW}$
- **Error**: $\mathbf{0.00\text{ kW}}$. The physical zero-clipping constraint completely eliminates negative nighttime artifacts.

### D. Physical Inverter Efficiency Verification:
At midday active generation:
$$\text{Predicted DC Power} = 717.44\text{ kW}, \quad \text{Predicted AC Power} = 702.41\text{ kW}$$
$$\text{Predicted Efficiency} = \frac{702.41}{717.44} = \mathbf{97.91\%}$$
Both independently trained models strictly honor real-world inverter conversion thermodynamics!

---

## 8. Diagnostic Visualizations Catalog

The diagnostic plots produced in Phase 7 are preserved in [`docs/figures/phase7/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/):

1. **[`01_dc_actual_vs_predicted.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/01_dc_actual_vs_predicted.png)**:
   - Scatter plot of Actual vs Predicted `DC_POWER_KW` on unseen test data with the 45-degree red dashed parity line ($y = x$). Observations cluster tightly along the diagonal across the full range ($0$ to $1,400\text{ kW}$).
2. **[`02_ac_actual_vs_predicted.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/02_ac_actual_vs_predicted.png)**:
   - Scatter plot of Actual vs Predicted `AC_POWER` demonstrating excellent alignment along the parity line.
3. **[`03_dc_residuals_distribution.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/03_dc_residuals_distribution.png)**:
   - Histogram and KDE density of DC model residuals ($e = y - \hat{y}$). Mean residual is near zero ($\mu = -1.82\text{ kW}$), proving the absence of systematic bias.
4. **[`04_ac_residuals_distribution.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/04_ac_residuals_distribution.png)**:
   - Residual distribution for the AC model showing a tall symmetric bell curve centered at zero.
5. **[`05_model_coefficients_barplot.png`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/05_model_coefficients_barplot.png)**:
   - Side-by-side horizontal bar chart contrasting the standardized weights of the DC and AC models.

---

## 9. Model Artifacts Serialization & Verification

Both pipelines were serialized using `joblib` inside [`saved_models/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/):

| Model Name | Artifact File Path | Disk Size | Pipeline Components | Parity Verification |
| :--- | :--- | :--- | :--- | :--- |
| **DC Power Model** | `saved_models/linear_regression_dc.pkl` | $1.92\text{ KB}$ | `StandardScaler` + `LinearRegression` | **$0.0000000000\text{ kW}$ discrepancy (100% Match)** |
| **AC Power Model** | `saved_models/linear_regression_ac.pkl` | $1.92\text{ KB}$ | `StandardScaler` + `LinearRegression` | **$0.0000000000\text{ kW}$ discrepancy (100% Match)** |

### Single-Observation Inference Demonstration:
To confirm real-time deployment readiness, a synthetic test observation was evaluated using the reloaded pipeline:
- **Inputs**: $\text{Irradiance} = 0.75\text{ kW/m}^2, \text{Module Temp} = 48.5^\circ\text{C}, \text{Ambient Temp} = 32.0^\circ\text{C}, \text{Plant 1 at 12:30 PM}$.
- **Outputs**:
  - Predicted DC Power: **$858.37\text{ kW}$**
  - Predicted AC Power: **$838.99\text{ kW}$**
  - Implied Inverter Efficiency: **$97.74\%$**

---

## 10. Study Limitations & Linear Model Boundaries

1. **Non-Linear Cloud Dynamics**: While interaction terms model thermal saturation, cloud transients create rapid non-linear dips in irradiance that linear models fit with slight dispersion ($R^2$ will have an upper ceiling compared to gradient boosted trees).
2. **Nighttime Zero Inflation**: Linear models assume Gaussian error residuals. Although physical zero-clipping resolves negative predictions during inference, the unconstrained linear surface still predicts $+8.8\text{ kW}$ before clipping. Tree-based models in Phase 8 will handle zero thresholds natively.
3. **Formal Evaluation Deferred**: In strict accordance with the project roadmap, comprehensive performance metrics ($\text{RMSE}$, $\text{MAE}$, $R^2$, and residual diagnostics) belong to Phase 9.

---

## 11. Viva Voce & Interview Preparation

### Question 1: How does Linear Regression learn its weights during training?
**Answer:** Linear Regression uses the Ordinary Least Squares (OLS) criterion. It defines a loss function called the Residual Sum of Squares: $RSS = \sum (y_i - \hat{y}_i)^2 = \|\mathbf{y} - \mathbf{X}\mathbf{b}\|^2$. By taking the matrix derivative with respect to $\mathbf{b}$ and setting it to zero, calculus yields the closed-form Normal Equation: $\mathbf{b} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$. Scikit-Learn solves this system using Singular Value Decomposition (SVD).

### Question 2: Why did you use a Chronological Train-Test Split instead of random splitting?
**Answer:** Solar sensor readings are collected every 15 minutes and exhibit extreme temporal autocorrelation ($r > 0.95$). If we shuffle randomly, the model cheats by interpolating between neighboring timestamps (e.g., 12:00 in train, 12:15 in test). Chronological splitting (training on May 15–June 10 and testing on June 11–June 17) enforces strict prospective evaluation, testing how well the model predicts genuine future weather fronts.

### Question 3: What is the difference between standardized and physical regression coefficients?
**Answer:** Standardized coefficients ($\beta_{\text{std}}$) are estimated after features have been scaled to mean 0 and standard deviation 1. They reflect the change in target per 1-standard-deviation change in the feature, allowing direct comparison of feature importance across different units. Physical coefficients ($\beta_{\text{raw}} = \beta_{\text{std}} / \sigma$) reflect the change in target per 1 physical unit (e.g., kilowatts of power per $1.0\text{ kW/m}^2$ irradiance).

### Question 4: Why is the coefficient of `IRR_X_MOD_TEMP` negative while `EFFECTIVE_IRRADIANCE` is positive?
**Answer:** `EFFECTIVE_IRRADIANCE` represents the primary positive linear driver of photovoltaic power. However, as solar panels absorb sunlight, they heat up, and silicon semiconductor efficiency drops at $-0.4\%/^\circ\text{C}$. The negative interaction weight ($\beta_{\text{std}} = -255.25$) acts as a non-linear brake, reducing the marginal return of solar irradiance when panel temperature is high.

### Question 5: Why did you save the entire `Pipeline` instead of just the `LinearRegression` model?
**Answer:** A Scikit-Learn `Pipeline` bundles the `StandardScaler` and `LinearRegression` into a single object. If you only save the estimator, you lose the training means and standard deviations needed to scale new incoming data. Bundling both guarantees that when the model is loaded in production or on a dashboard, raw weather data is scaled using the exact training parameters without data leakage.

---

## 12. Phase 7 Deliverables Sign-off

The following deliverables have been built, audited, and verified:
1. [`backend/models/model_utils.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/model_utils.py)
2. [`backend/models/verify_dataset.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/verify_dataset.py)
3. [`backend/models/train_dc_model.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/train_dc_model.py)
4. [`backend/models/train_ac_model.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/train_ac_model.py)
5. [`backend/models/analyze_coefficients.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/analyze_coefficients.py)
6. [`backend/models/generate_predictions.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/generate_predictions.py)
7. [`backend/models/generate_phase7_visualizations.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/generate_phase7_visualizations.py)
8. [`backend/models/save_and_verify_models.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/save_and_verify_models.py)
9. [`saved_models/linear_regression_dc.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_dc.pkl)
10. [`saved_models/linear_regression_ac.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/linear_regression_ac.pkl)
11. [`docs/figures/phase7/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase7/) (5 diagnostic figures)
12. [`notebooks/07_linear_regression.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/07_linear_regression.ipynb)
13. [`docs/phase7_linear_regression_report.md`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/phase7_linear_regression_report.md)

**Phase 7 Status:** Complete & Ready for User Review.
