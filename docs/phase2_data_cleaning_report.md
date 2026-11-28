# Phase 2: Data Cleaning and Preprocessing Report

**Project Title:** Solar Power Generation  
**Phase:** 2 — Data Cleaning, Type Correction, Duplicate Verification, and Quality Validation  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  

---

## 1. Introduction

Phase 2 of the **Solar Power Generation** project establishes a clean, robust, and empirically validated data foundation for downstream exploratory data analysis, feature engineering, and machine learning model training. 

In strict adherence to academic rigor and production data engineering standards:
- The raw source files in `data/raw/` remain completely **immutable** and unaltered.
- All transformations are performed on in-memory copies and exported to `data/processed/`.
- No dataset merging was performed in this phase (dataset integration is reserved for Phase 3).
- Every cleaning decision is mathematically and physically justified based on solar photovoltaic principles.

---

## 2. Dataset Description

The project processes solar inverter generation and meteorological sensor data from two grid-connected photovoltaic plants over a 34-day observation window (May 15, 2020 to June 17, 2020):

| Dataset Identifier | File Name | Observations (Rows) | Attributes (Cols) | Physical Entity Monitored |
| :--- | :--- | :---: | :---: | :--- |
| **Plant 1 Generation** | `Plant_1_Generation_Data.csv` | 68,778 | 7 | 22 Inverters recording DC/AC Power & Cumulative Yield |
| **Plant 1 Weather** | `Plant_1_Weather_Sensor_Data.csv` | 3,182 | 6 | Central Plant Weather Station (Ambient/Module Temp, Irradiance) |
| **Plant 2 Generation** | `Plant_2_Generation_Data.csv` | 67,698 | 7 | 22 Inverters recording DC/AC Power & Cumulative Yield |
| **Plant 2 Weather** | `Plant_2_Weather_Sensor_Data.csv` | 3,259 | 6 | Central Plant Weather Station (Ambient/Module Temp, Irradiance) |

---

## 3. Initial Data Quality Issues Identified

During initial inspection, several critical quality issues were identified and addressed:
1. **Timestamp Format Inconsistency:**
   - Plant 1 Generation recorded timestamps in British standard format: `DD-MM-YYYY HH:MM` (e.g., `15-05-2020 00:00`).
   - The remaining three datasets recorded timestamps in ISO format: `YYYY-MM-DD HH:MM:SS` (e.g., `2020-05-15 00:00:00`).
   - *Impact:* Direct string-based temporal joins in Phase 3 would have failed with 0% match rate without parsing.
2. **String Data Types:**
   - All `DATE_TIME` columns were initially read as generic Python string objects (`object`), preventing time arithmetic, lag calculations, or diurnal cyclical feature engineering.
3. **Power Scaling Divergence:**
   - In Plant 1, maximum `DC_POWER` is $14,471.12$ while `AC_POWER` is $1,410.95$ (a ~10:1 ratio, indicative of raw DC Watts vs converted AC kW).
   - In Plant 2, maximum `DC_POWER` is $1,420.93$ while `AC_POWER` is $1,385.42$ (both in kW, reflecting a ~97.5% inverter efficiency).
4. **Zero Inflation (Day-Night Cycle):**
   - Between 43% and 53% of all power and irradiance readings are mathematically zero due to nighttime.

---

## 4. Missing-Value Analysis & Strategy

Every column across all four datasets was evaluated using `isna().sum()` and `isna().mean()`:

| Dataset | Total Rows | Total Missing Cells | Missing Percentage | Imputation Strategy Applied |
| :--- | :---: | :---: | :---: | :--- |
| `plant_1_generation` | 68,778 | 0 | 0.00% | None needed (Data 100% complete) |
| `plant_1_weather` | 3,182 | 0 | 0.00% | None needed (Data 100% complete) |
| `plant_2_generation` | 67,698 | 0 | 0.00% | None needed (Data 100% complete) |
| `plant_2_weather` | 3,259 | 0 | 0.00% | None needed (Data 100% complete) |

**Engineering Insight:** While missing values are zero in the Kaggle release, our production pipeline [`backend/data_processing/clean_data.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/data_processing/clean_data.py) incorporates domain-specific linear interpolation (`interpolate(method='linear')`) rather than global mean filling, protecting future real-time streaming ingestion from distorted midnight estimates.

---

## 5. Duplicate Analysis & Composite Key Verification

A thorough multi-tiered duplicate investigation was executed:

1. **Exact Full-Row Duplicates:**
   - Evaluated using `df.duplicated().sum()`.
   - **Result:** Exactly `0` duplicate rows across all four datasets.
2. **Primary & Composite Key Uniqueness:**
   - **Generation Data Uniqueness:** Tested on composite key `(DATE_TIME, SOURCE_KEY)`. An inverter should never log multiple entries for the same 15-minute interval.
     - Plant 1 Generation: `0` duplicate composite keys.
     - Plant 2 Generation: `0` duplicate composite keys.
   - **Weather Sensor Uniqueness:** Tested on primary key `(DATE_TIME)`.
     - Plant 1 Weather: `0` duplicate timestamps.
     - Plant 2 Weather: `0` duplicate timestamps.

**Crucial Observation:** Plant 1 Generation contains 68,778 rows and 3,158 unique timestamps. This repetition is legitimate because 22 individual inverters report simultaneously every 15 minutes ($3,158 \times 22 \approx 69,476$ expected rows). Dropping duplicates based solely on timestamp would have erroneously discarded ~95% of valid plant data.

---

## 6. Data Type Corrections & Timestamp Validation

1. **Datetime Parsing:**
   - Standardized all timestamps into native pandas `datetime64[us]` objects using explicit format definitions:
     - Plant 1 Generation: `format='%d-%m-%Y %H:%M'`
     - Other datasets: `format='%Y-%m-%d %H:%M:%S'`
   - **Validation:** Exactly `0` invalid (`NaT`) dates were generated (`errors='coerce'`).
2. **Chronological Monotonicity:**
   - Verified that `DATE_TIME.is_monotonic_increasing == True` for all four datasets. Records strictly advance forward in time from May 15, 2020 00:00:00 to June 17, 2020 23:45:00.
3. **Numeric Type Enforcement:**
   - Forced `DC_POWER`, `AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, and `IRRADIATION` to 64-bit floats (`float64`).
   - Coerced `NaN` count was `0` across all numerical columns.

---

## 7. Outlier Detection & Physical Boundary Checks

Numerical variables were analyzed using the Interquartile Range (IQR) method:
$$\text{IQR} = Q_3 - Q_1, \quad \text{Lower Bound} = Q_1 - 1.5 \times \text{IQR}, \quad \text{Upper Bound} = Q_3 + 1.5 \times \text{IQR}$$

### Summary of IQR Statistics & Physical Validation:

| Dataset | Variable | Min | Max | Lower Bound | Upper Bound | Statistical Outliers | Physical Validity / Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Plant 1 Gen** | `DC_POWER` | 0.00 | 14,471.12 | -9,550.45 | 15,917.41 | 0 (0.00%) | Physically valid. Retained. |
| **Plant 1 Gen** | `AC_POWER` | 0.00 | 1,410.95 | -935.43 | 1,559.05 | 0 (0.00%) | Physically valid. Retained. |
| **Plant 1 Weather** | `AMBIENT_TEMP` | 20.40 °C | 35.25 °C | 14.88 °C | 35.74 °C | 0 (0.00%) | Realistic summer temperatures. |
| **Plant 1 Weather** | `MODULE_TEMP` | 18.14 °C | 65.55 °C | -9.24 °C | 71.63 °C | 0 (0.00%) | Normal PV panel heating under sun. |
| **Plant 1 Weather** | `IRRADIATION` | 0.00 | 1.22 kW/m² | -0.67 | 1.12 | 2 (0.06%) | Cloud enhancement peaks. Retained. |
| **Plant 2 Gen** | `DC_POWER` | 0.00 | 1,420.93 | -669.89 | 1,116.48 | 3,079 (4.55%) | **Midday peak solar generation. Retained.** |
| **Plant 2 Gen** | `AC_POWER` | 0.00 | 1,385.42 | -657.32 | 1,095.54 | 2,993 (4.42%) | **Midday peak solar generation. Retained.** |
| **Plant 2 Weather** | `AMBIENT_TEMP` | 20.94 °C | 39.18 °C | 14.92 °C | 40.74 °C | 0 (0.00%) | Realistic summer temperatures. |
| **Plant 2 Weather** | `MODULE_TEMP` | 20.27 °C | 66.64 °C | -1.43 °C | 65.63 °C | 2 (0.06%) | Normal PV panel heating under sun. |
| **Plant 2 Weather** | `IRRADIATION` | 0.00 | 1.10 kW/m² | -0.66 | 1.10 | 1 (0.03%) | Peak midday solar noon. Retained. |

### Justification for Preserving Peak Outliers:
In Plant 2, ~3,000 readings exceeded $Q_3 + 1.5 \times \text{IQR}$ ($1,116.48\text{ kW}$). Because ~52% of observations occur at night (power = 0), the interquartile range is heavily compressed towards zero. Daytime power output peaks at 1,300–1,420 kW between 11:30 AM and 1:30 PM. These data points represent **the most valuable electricity production events of the solar plant**. Deleting or clipping them would introduce fatal bias into regression modeling.

---

## 8. Invalid Value Handling

- **Negative Measurement Check:** Across all columns in all datasets, negative counts are strictly `0`. No negative power, negative temperature, or negative irradiance exists.
- **Sensor Calibration Check:** Ambient temperatures range from $20.40^\circ\text{C}$ to $39.18^\circ\text{C}$; panel temperatures reach up to $66.64^\circ\text{C}$. These align perfectly with photovoltaic panel thermal behavior.
- **Daily Yield Behavior:** Cumulative daily yields reset cleanly at midnight (00:00) and accumulate monotonically through daylight hours to reach daily totals between 8,000 and 9,800 kWh.

---

## 9. Cleaning Visualizations

All five diagnostic visualizations have been generated and saved to [`docs/figures/phase2/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase2):

1. **`01_missing_and_duplicate_audit.png`:** Bar chart confirming zero missing entries and zero duplicate rows across all datasets.
2. **`02_power_boxplots_comparison.png`:** Comparative boxplots of DC and AC power for Plant 1 and Plant 2 illustrating the 10:1 scaling difference in Plant 1 versus 1:1 kW scale in Plant 2.
3. **`03_weather_sensor_boxplots.png`:** Environmental distributions showing ambient temperature ($20\text{--}39^\circ\text{C}$), module temperature ($18\text{--}67^\circ\text{C}$), and solar irradiance ($0\text{--}1.22\text{ kW/m}^2$).
4. **`04_diurnal_solar_profile.png`:** Hourly solar curve explaining why nighttime zeros (0:00–5:30, 18:30–23:45) occur and how midday peak generation (11:00–14:00) accounts for statistical IQR outliers.
5. **`05_power_and_yield_distributions.png`:** Histograms and KDE plots showing the zero-inflated, bimodal nature of solar generation.

---

## 10. Before-and-After Validation Audit Table

| Metric | `plant_1_generation` | `plant_1_weather` | `plant_2_generation` | `plant_2_weather` |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Rows** | 68,778 | 3,182 | 67,698 | 3,259 |
| **Cleaned Rows** | 68,778 | 3,182 | 67,698 | 3,259 |
| **Rows Retained (%)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Raw Attributes** | 7 | 6 | 7 | 6 |
| **Cleaned Attributes** | 7 | 6 | 7 | 6 |
| **Missing Values** | **0** | **0** | **0** | **0** |
| **Duplicate Rows** | **0** | **0** | **0** | **0** |
| **Raw Timestamp Format** | `object` (`DD-MM-YYYY HH:MM`) | `object` (`YYYY-MM-DD HH:MM:SS`) | `object` (`YYYY-MM-DD HH:MM:SS`) | `object` (`YYYY-MM-DD HH:MM:SS`) |
| **Cleaned Timestamp Format** | `datetime64[us]` (ISO 8601) | `datetime64[us]` (ISO 8601) | `datetime64[us]` (ISO 8601) | `datetime64[us]` (ISO 8601) |
| **Audit Status** | **PASSED** | **PASSED** | **PASSED** | **PASSED** |

---

## 11. Final Processed Datasets

The final processed datasets have been saved to disk in [`data/processed/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed) and verified via round-trip reload tests:

1. [cleaned_generation_plant1.csv](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/cleaned_generation_plant1.csv) (5.33 MB, 68,778 rows)
2. [cleaned_weather_plant1.csv](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/cleaned_weather_plant1.csv) (0.29 MB, 3,182 rows)
3. [cleaned_generation_plant2.csv](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/cleaned_generation_plant2.csv) (6.12 MB, 67,698 rows)
4. [cleaned_weather_plant2.csv](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/cleaned_weather_plant2.csv) (0.30 MB, 3,259 rows)

---

## 12. Conclusion & Readiness for Phase 3

Phase 2 data cleaning and preprocessing has concluded with **100% data integrity and zero data loss**. All timestamps are unified, types are strictly enforced, physical boundaries are verified, and peak generation characteristics are preserved.

The project is now fully prepared for **Phase 3: Dataset Integration & Merging**, where generation and meteorological streams will be combined on aligned 15-minute time horizons.
