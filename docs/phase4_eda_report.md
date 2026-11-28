# Phase 4: Exploratory Data Analysis (EDA) Report

**Project Title:** Solar Power Generation  
**Phase:** 4 — Univariate, Bivariate, Multivariate, Temporal, and Comparative Inverter Analysis  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  

---

## 1. Introduction

Phase 4 of the **Solar Power Generation** project conducts a comprehensive, rigorous Exploratory Data Analysis on the integrated master dataset [`merged_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_solar_generation.csv). 

The primary goal of this phase is to move beyond basic table operations to discover the physical, meteorological, and statistical mechanisms governing solar power conversion. The insights established here form the direct analytical foundation for feature engineering (Phase 5) and regression modeling (Phase 6).

---

## 2. EDA Objectives

1. Quantify the probability distributions, skewness, and zero-inflation of power and weather variables.
2. Characterize the bivariate mathematical relationships between solar irradiance, panel temperature, and power delivery.
3. Compute the full Pearson correlation matrix and diagnose inter-feature multicollinearity.
4. Model the 24-hour diurnal curve and evaluate operational stability across the 34-day monitoring window.
5. Perform a comparative audit between Plant 1 and Plant 2 to uncover hardware scaling and efficiency differences.
6. Identify the optimal input feature set and isolate data leakage hazards for machine learning.

---

## 3. Dataset Overview

The analyzed master dataset represents combined high-frequency telemetry from two grid-connected solar power facilities:
- **Total Observations:** **136,476 rows**
- **Attributes Monitored:** **10 columns** (7 generation + 3 weather)
- **Entities Monitored:** **44 inverters** (22 in Plant 1 + 22 in Plant 2) across 2 central weather stations
- **Temporal Horizon:** May 15, 2020 00:00:00 to June 17, 2020 23:45:00 (34 days)
- **Granularity:** 15-minute intervals (96 intervals per 24-hour day)

---

## 4. Final Data Quality Verification

Prior to statistical analysis, the master dataset underwent baseline quality verification:
- **Exact Duplicate Rows:** `0`
- **Composite Key Duplicates `(PLANT_ID, SOURCE_KEY, DATE_TIME)`:** `0`
- **Missing Values in Generation Features:** `0`
- **Missing Values in Weather Features:** `4` rows ($0.00088\%$, isolated to a single 15-minute sensor dropout in Plant 1 on June 3 at 2:00 PM)
- **Negative Values:** `0` across all numerical columns (physically valid).

---

## 5. Univariate Analysis

Univariate analysis examined the central tendency, spread, and distribution shape of each feature:

| Variable | Mean | Median | Std Dev | Min | Max | Skewness | Zero % | Distribution Shape |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`AC_POWER`** | 274.80 kW | 3.51 kW | 380.18 kW | 0.00 | 1,410.95 | **+1.15** | **49.54%** | Right-skewed, zero-inflated |
| **`DC_POWER`** | 1,708.54 | 6.05 | 3,222.18 | 0.00 | 14,471.12 | **+2.00** | **49.54%** | Heavily right-skewed, scale divergent |
| **`DAILY_YIELD`** | 3,295.43 kWh | 2,834.80 kWh | 3,035.29 | 0.00 | 9,873.00 | **+0.37** | **22.18%** | Bimodal, resets at midnight |
| **`TOTAL_YIELD`** | 330.38M | 7.27M | 608.57M | 0.00 | 2.25B | **+1.80** | **0.41%** | Heavy right tail |
| **`AMBIENT_TEMP`** | 26.76 °C | 25.91 °C | 3.90 °C | 20.40 | 39.18 | **+0.73** | **0.00%** | Moderate skew, bell-like peak |
| **`MODULE_TEMP`** | 31.92 °C | 26.41 °C | 11.80 °C | 18.14 | 66.64 | **+0.88** | **0.00%** | Right-skewed, peaks with sunlight |
| **`IRRADIATION`** | 0.23 kW/m² | 0.03 kW/m² | 0.31 kW/m² | 0.00 | 1.22 | **+1.06** | **43.51%** | Right-skewed, zero-inflated |

### Key Univariate Findings:
1. **The Diurnal Zero Spike (49.54% Zeros):** Both AC and DC power exhibit massive zero-inflation because solar panels produce zero power during the ~12 hours of night.
2. **Thermal Range:** Ambient temperature varies within a pleasant summer range ($20.4^\circ\text{C}$ to $39.2^\circ\text{C}$), whereas solar module surface temperature surges up to **$66.6^\circ\text{C}$** under peak irradiance.

---

## 6. Bivariate Analysis

Bivariate analysis investigated pairwise relationships between meteorological inputs and power generation:

| Bivariate Pair (X vs Y) | Overall Pearson $r$ | Plant 1 $r$ | Plant 2 $r$ | Analytical Nature |
| :--- | :---: | :---: | :---: | :--- |
| **`IRRADIATION` vs `AC_POWER`** | **+0.8848** | **+0.9893** | **+0.7809** | **Primary physical energy driver (Strong Positive)** |
| **`MODULE_TEMP` vs `AC_POWER`** | **+0.8524** | **+0.9549** | **+0.7496** | **Strong Positive (Thermal co-occurrence)** |
| **`AMBIENT_TEMP` vs `AC_POWER`** | **+0.5742** | **+0.7249** | **+0.5633** | **Moderate Positive (Atmospheric lag)** |
| **`DC_POWER` vs `AC_POWER`** | **+0.7486** | **+1.0000** | **+1.0000** | **Exact linear conversion ($r=1.000$ per plant)** |
| **`IRRADIATION` vs `DAILY_YIELD`** | **-0.0117** | **+0.0783** | **-0.1080** | **Near Zero (Instantaneous flux vs cumulative integral)** |

---

## 7. Multivariate & Correlation Analysis

The master correlation matrix was computed across all 7 numerical features:

```text
                     DC_POWER  AC_POWER  DAILY_YIELD  TOTAL_YIELD  AMBIENT_TEMP  MODULE_TEMP  IRRADIATION
DC_POWER               1.0000    0.7486       0.0542      -0.2408        0.2875       0.6433       0.6644
AC_POWER               0.7486    1.0000       0.0470      -0.0443        0.5742       0.8524       0.8848
DAILY_YIELD            0.0542    0.0470       1.0000      -0.0393        0.3739       0.1292      -0.0117
TOTAL_YIELD           -0.2408   -0.0443      -0.0393       1.0000        0.1686       0.0283      -0.0068
AMBIENT_TEMPERATURE    0.2875    0.5742       0.3739       0.1686        1.0000       0.8189       0.6580
MODULE_TEMPERATURE     0.6433    0.8524       0.1292       0.0283        0.8189       1.0000       0.9511
IRRADIATION            0.6644    0.8848      -0.0117      -0.0068        0.6580       0.9511       1.0000
```

### Critical Multicollinearity Alert:
- **`IRRADIATION` and `MODULE_TEMPERATURE` exhibit a Pearson correlation of $r = +0.9511$.**
- In physical systems, intense solar photon flux directly heats the silicon substrate.
- In machine learning, including both features in unregularized linear models will trigger severe multicollinearity. Regularized regression (Lasso/Ridge) or Random Forest will be necessary.

---

## 8. Time-Based Diurnal Analysis

Hourly analysis mapped the 24-hour diurnal solar curve:
- **00:00 – 05:45:** Nighttime Standby ($0\text{ kW}$).
- **06:00:** Solar generation starts ($56.6\text{ kW}$ AC, $0.04\text{ kW/m}^2$ irradiance).
- **12:00 (Solar Noon):** Peak generation ($808.5\text{ kW}$ AC, $0.76\text{ kW/m}^2$ irradiance, $51.6^\circ\text{C}$ module heat).
- **14:00:** Peak ambient air temperature reaches $31.6^\circ\text{C}$ (2-hour thermal lag behind noon irradiance).
- **18:00:** Sunset decline ($26.3\text{ kW}$ AC).
- **19:00 – 23:45:** Nighttime Standby ($0\text{ kW}$).

---

## 9. Plant-Wise Comparison

| Feature | Plant 1 Mean | Plant 2 Mean | Plant 1 Max | Plant 2 Max | Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AC_POWER`** | 307.80 kW | 241.28 kW | 1,410.95 kW | 1,385.42 kW | Plant 1 has sharper midday peaks |
| **`DC_POWER`** | 3,147.43 | 246.70 | 14,471.12 | 1,420.93 | **Plant 1 in Watts (~10:1 ratio); Plant 2 in kW** |
| **`DAILY_YIELD`** | 3,295.97 kWh | 3,294.89 kWh | 9,163.00 | 9,873.00 | **Virtually identical daily energy delivery!** |
| **`AMBIENT_TEMP`**| 25.56 °C | 27.99 °C | 35.25 °C | 39.18 °C | Plant 2 site is ~2.4 °C warmer |
| **`IRRADIATION`** | 0.23 kW/m² | 0.23 kW/m² | 1.22 kW/m² | 1.10 kW/m² | Identical solar resource |

---

## 10. Solar Generation Efficiency & Conversion Physics

During active daylight hours ($\text{DC\_POWER} > 0$):
1. **Plant 1:** $\text{AC} / \text{DC} \approx 0.0978$ ($\approx 1:10.2$). DC power was logged in Watts while AC power was in kW.
2. **Plant 2:** $\text{AC} / \text{DC} \approx 0.9784$ ($97.84\%$ true inverter electrical conversion efficiency).

---

## 11. Important Categorized Insights

1. **Generation:** Zero-inflation ($49.54\%$) is physically valid and reflects the natural day/night solar cycle.
2. **Weather:** Module temperatures reach $66.6^\circ\text{C}$—over $27^\circ\text{C}$ higher than ambient air.
3. **Correlation:** Solar irradiance is the dominant driver of AC power ($r = +0.8848$).
4. **Multicollinearity:** Solar irradiance and module temperature share $r = +0.9511$ correlation.
5. **Plant Parity:** Both plants produce identical cumulative daily yield ($3,296\text{ kWh}$) despite differing peak profiles.

---

## 12. Potential Machine Learning Features (Recommendations for Phase 5 & 6)

### Recommended Input Features ($X$):
1. **`IRRADIATION`:** Primary physical driver of power output.
2. **`MODULE_TEMPERATURE`:** Secondary driver reflecting panel excitation and thermal efficiency.
3. **`AMBIENT_TEMPERATURE`:** Atmospheric baseline condition.
4. **`HOUR` (Engineered Feature):** Temporal coordinate capturing the diurnal curve.
5. **`PLANT_ID` (Engineered Feature):** Binary indicator (`0` or `1`) accounting for facility calibration.

### Target Variables ($y$):
- **`AC_POWER`:** Primary prediction target (grid-delivered power).
- **`DC_POWER`:** Secondary prediction target.

### Features to Exclude (Preventing Data Leakage):
- **`DAILY_YIELD` & `TOTAL_YIELD`:** These cumulative metrics are functions of past power generation. Using them to predict instantaneous power would introduce massive target leakage.

---

## 13. Limitations

1. **Short Observation Horizon:** The dataset spans 34 continuous days in early summer (May–June 2020), which limits cross-seasonal winter/monsoon modeling.
2. **Sensor Density:** Only one central weather station is available per plant, requiring the assumption of uniform irradiance across all 22 inverters.

---

## 14. Phase 4 Conclusion

Phase 4 Exploratory Data Analysis has rigorously quantified the behavior of the solar generation dataset. The relationships are physically consistent, the scaling differences between plants are identified, multicollinearity is documented, and optimal feature candidates are isolated.

The project is now fully prepared for **Phase 5: Feature Engineering & Preprocessing for ML**.
