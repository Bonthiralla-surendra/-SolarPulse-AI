# Phase 3: Data Integration and Dataset Merging Report

**Project Title:** Solar Power Generation  
**Phase:** 3 — Relational Merging, Cardinality Verification, Multi-Plant Concatenation, and Integration Quality Validation  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  

---

## 1. Introduction

Phase 3 of the **Solar Power Generation** project establishes a unified, multidimensional tabular dataset linking solar inverter telemetry with meteorological weather conditions. 

By integrating high-frequency electrical inverter data (`DC_POWER`, `AC_POWER`, `DAILY_YIELD`) with atmospheric observations (`AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `IRRADIATION`), we enable downstream feature engineering and regression modeling to predict solar power output accurately.

All operations were executed with strict reproducibility standards:
- Source data was loaded strictly from the validated Phase 2 output directory (`data/processed/`).
- Raw files in `data/raw/` remained completely unaltered.
- Merged outputs were exported to `data/processed/` as `merged_plant1.csv`, `merged_plant2.csv`, and `merged_solar_generation.csv`.

---

## 2. Integration Objectives

1. Align electrical generation logs with weather sensor observations across a continuous 34-day monitoring window.
2. Uncover and resolve key collision traps between inverter identifiers and weather sensor identifiers.
3. Formulate and validate a mathematically sound merge strategy that eliminates risk of Cartesian explosion ($M \times N$).
4. Produce isolated merged datasets for Plant 1 and Plant 2.
5. Vertically stack both plants into a master dataset while preserving plant and inverter identities.
6. Conduct extensive integration audits verifying that 100% of generation output is retained.

---

## 3. Source Datasets (Pre-Merge Baseline)

| Dataset Alias | Preprocessed File Source | Entity Monitored | Rows | Columns | Key Columns |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`p1_gen`** | `data/processed/cleaned_generation_plant1.csv` | Plant 1 Inverters (22 units) | 68,778 | 7 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` |
| **`p1_wth`** | `data/processed/cleaned_weather_plant1.csv` | Plant 1 Weather Station | 3,182 | 6 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` |
| **`p2_gen`** | `data/processed/cleaned_generation_plant2.csv` | Plant 2 Inverters (22 units) | 67,698 | 7 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` |
| **`p2_wth`** | `data/processed/cleaned_weather_plant2.csv` | Plant 2 Weather Station | 3,259 | 6 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` |

---

## 4. Common Joining Columns & The `SOURCE_KEY` Trap

Inspection of column intersections identified three common column names: `['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY']`.

### The Critical `SOURCE_KEY` Trap:
- In generation files, `SOURCE_KEY` represents the serial ID of **22 independent solar inverters**.
- In weather files, `SOURCE_KEY` represents the serial ID of the **single meteorological station** (`HmiyD2TTLFNqkNe` in Plant 1, `iq8k7ZNt4Mwm3w0` in Plant 2).
- **The overlap between generation `SOURCE_KEY`s and weather `SOURCE_KEY`s is exactly 0.**
- **Analytical Impact:** Attempting to merge on `on=['DATE_TIME', 'PLANT_ID', 'SOURCE_KEY']` results in an empty dataset with **0 rows**.

### The True Join Keys:
The true relational join keys linking weather to power generation are:
$$\mathbf{Join\ Keys} = [\text{DATE\_TIME}, \text{PLANT\_ID}]$$

Weather `SOURCE_KEY` was excluded prior to merging to prevent collision and preserve the inverter identifier cleanly.

---

## 5. Timestamp Compatibility Analysis

Both datasets were parsed as standardized pandas `datetime64[us]` timestamps with 15-minute intervals (96 intervals per 24-hour cycle):

| Metric | Plant 1 | Plant 2 | Combined Horizon |
| :--- | :---: | :---: | :---: |
| **Start Timestamp (`min`)** | `2020-05-15 00:00:00` | `2020-05-15 00:00:00` | `2020-05-15 00:00:00` |
| **End Timestamp (`max`)** | `2020-06-17 23:45:00` | `2020-06-17 23:45:00` | `2020-06-17 23:45:00` |
| **Observation Window Span** | 34 days | 34 days | 34 days |
| **Generation Unique Timestamps** | 3,158 | 3,259 | 3,259 |
| **Weather Unique Timestamps** | 3,182 | 3,259 | 3,259 |
| **Common Matching Timestamps** | **3,157 (99.97%)** | **3,259 (100.0%)** | **3,259** |
| **Generation-Only Timestamps** | **1** (`2020-06-03 14:00:00`) | **0** | **1** |
| **Weather-Only Timestamps** | **25** (nighttime dark hours) | **0** | **25** |

---

## 6. Duplicate Join Key Multiplicity & Safety Audit

To prevent accidental Cartesian explosions ($M \times N$), we evaluated key multiplicity on both sides of the join:
1. **Right Table (Weather Sensor):**
   - Evaluated `weather.duplicated(subset=['DATE_TIME', 'PLANT_ID']).sum()`.
   - **Result:** Exactly `0` duplicate keys in Plant 1 and `0` in Plant 2.
   - **Conclusion:** Weather data is strictly unique on the join keys ($1$ row per timestamp).
2. **Left Table (Generation Inverters):**
   - Multiple inverters report simultaneously every 15 minutes (typically 22 inverters per interval).
3. **Cardinality Verdict:**
   - The merge is strictly **Many-to-One ($N : 1$)**.
   - Because the right table has 0 duplicates, a Cartesian product is mathematically impossible. Each generation row matches at most one weather row.

---

## 7. Merging Strategy Selection

We evaluated four candidate integration strategies:

1. **Inner Join:** Drops non-matching timestamps. In Plant 1, this would drop 4 generation records ($0.0058\%$) due to a single 15-minute weather sensor timeout.
2. **Left Join (Selected):** Retains 100% of generation output events (our primary prediction target), attaching weather measurements where available.
3. **Outer Join:** Retains unmatched weather readings (such as the 25 nighttime hours when inverters were off), creating rows with missing power targets.
4. **As-of Merge (`merge_asof`):** Capable of pairing nearest weather readings within 15 minutes, but left join provides the most faithful empirical audit.

**Decision:** We applied a **Left Join on `['DATE_TIME', 'PLANT_ID']`**, keeping 100% of generation history intact and documenting the 4 unmatched entries.

---

## 8. Plant 1 Integration Results

- **Input:** 68,778 generation rows, 3,182 weather rows.
- **Output:** Saved as [`data/processed/merged_plant1.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_plant1.csv) (8.55 MB).
- **Records Retained:** 68,778 rows, 10 columns (100.0% generation retention).
- **Matched Records:** 68,774 rows (99.994%).
- **Unmatched Records:** 4 rows at `2020-06-03 14:00:00` where the weather logger dropped a 15-minute ping.

---

## 9. Plant 2 Integration Results

- **Input:** 67,698 generation rows, 3,259 weather rows.
- **Output:** Saved as [`data/processed/merged_plant2.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_plant2.csv) (9.40 MB).
- **Records Retained:** 67,698 rows, 10 columns (100.0% generation retention).
- **Matched Records:** 67,698 rows (**100.0% perfect match**).
- **Unmatched Records:** 0 rows.

---

## 10. Master Dataset Creation

Using `pd.concat(axis=0)`, `merged_plant1` and `merged_plant2` were vertically concatenated into:
[`data/processed/merged_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_solar_generation.csv) (17.9 MB).

### Master Dataset Schema (10 Features):
1. `DATE_TIME`: Observation timestamp (`datetime64[us]`).
2. `PLANT_ID`: Categorical plant identifier (`4135001` for Plant 1, `4136001` for Plant 2).
3. `SOURCE_KEY`: Inverter hardware serial identifier (44 unique strings).
4. `DC_POWER`: Direct current power output (target / feature).
5. `AC_POWER`: Alternating current power output (primary target).
6. `DAILY_YIELD`: Cumulative energy produced today (kWh).
7. `TOTAL_YIELD`: Cumulative lifetime inverter yield (kWh).
8. `AMBIENT_TEMPERATURE`: Ambient air temperature ($^\circ\text{C}$).
9. `MODULE_TEMPERATURE`: PV panel surface temperature ($^\circ\text{C}$).
10. `IRRADIATION`: Solar irradiance ($kW/m^2$).

---

## 11. Master Dataset Validation Results

- **Total Observations:** **136,476 rows**
- **Total Dimensions:** 136,476 rows $\times$ 10 columns (1,364,760 total data cells).
- **Plant Distribution:**
  - Plant 1 (`4135001`): 68,778 rows (50.40%)
  - Plant 2 (`4136001`): 67,698 rows (49.60%)
- **Total Unique Inverters:** 44 (22 in Plant 1 + 22 in Plant 2).
- **Exact Full-Row Duplicates:** **0**
- **Composite Key Duplicates `(PLANT_ID, SOURCE_KEY, DATE_TIME)`:** **0**
- **Missing Values:**
  - Generation features (`DC_POWER`, `AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`): **0 missing**
  - Identifier features (`DATE_TIME`, `PLANT_ID`, `SOURCE_KEY`): **0 missing**
  - Weather features (`AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `IRRADIATION`): **4 missing cells each** (total 12 missing cells out of 1.36 million, representing $0.00088\%$).

---

## 12. Integration Quality Analysis Table

| Metric | Plant 1 | Plant 2 | Combined Master |
| :--- | :---: | :---: | :---: |
| **Generation records (pre-merge)** | 68,778 | 67,698 | 136,476 |
| **Weather records (pre-merge)** | 3,182 | 3,259 | 6,441 |
| **Successfully Matched Records** | **68,774** | **67,698** | **136,472 (99.997%)** |
| **Unmatched Generation Records** | **4** | **0** | **4 (0.0029%)** |
| **Weather Records Not Matched** | **25** | **0** | **25** |
| **Total Merged Records** | **68,778** | **67,698** | **136,476** |
| **Rows Retained (%)** | **100.0%** | **100.0%** | **100.0%** |
| **Total Missing Weather Cells** | 12 | 0 | 12 (0.00088%) |
| **Quality Audit Status** | **PASSED** | **PASSED** | **PASSED** |

---

## 13. Integration Visualizations

All five diagnostic figures have been generated and saved to [`docs/figures/phase3/`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/docs/figures/phase3):

1. **`01_generation_vs_weather_records.png`:** Bar chart illustrating pre-merge cardinality (~68k inverter records vs ~3.2k central weather station records per plant).
2. **`02_matched_vs_unmatched_records.png`:** Visual audit confirming 99.997% successful record matching with only 4 isolated unmatched generation records.
3. **`03_timestamp_coverage_comparison.png`:** Time-series coverage plot showing steady, continuous daily record capture across all 34 days.
4. **`04_missing_weather_measurements.png`:** Chart isolating the 4 missing entries in weather variables due to the 15-minute sensor outage.
5. **`05_records_per_plant_pie.png`:** Balanced 50.4% vs 49.6% split between Plant 1 and Plant 2.

---

## 14. Problems Encountered & Solutions Implemented

1. **Problem: `SOURCE_KEY` Name Collision & Zero Overlap**
   - *Issue:* Both files had a `SOURCE_KEY` column, but generation identified inverters while weather identified weather sensors. Joining on `SOURCE_KEY` yielded 0 rows.
   - *Solution:* Excluded weather `SOURCE_KEY` from the merge and joined strictly on `['DATE_TIME', 'PLANT_ID']`.
2. **Problem: The 15-Minute Sensor Drop in Plant 1**
   - *Issue:* Plant 1 Generation contained records at `2020-06-03 14:00:00` that were absent from weather logs.
   - *Solution:* Applied a Left Join to retain all generation records, preventing silent deletion of operational power history.
3. **Problem: Ensuring Identifiers Are Not Lost During Concatenation**
   - *Issue:* Combining plants without validating schema compatibility could cause column misalignment.
   - *Solution:* Implemented schema assertion checks before vertical concatenation, ensuring `PLANT_ID` and `SOURCE_KEY` are preserved for modeling and frontend filtering.

---

## 15. Conclusion & Readiness for Phase 4

Phase 3 data integration has succeeded with an overall **99.997% match rate and zero Cartesian row inflation**. The unified master dataset [`merged_solar_generation.csv`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/data/processed/merged_solar_generation.csv) contains 136,476 clean, aligned observations combining electrical generation with meteorological conditions.

The project is now fully prepared for **Phase 4: Exploratory Data Analysis & Feature Engineering**.
