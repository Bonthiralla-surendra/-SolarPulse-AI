# Phase 10: Final Model Selection, Saving, and Prediction Pipeline Report

**Project Title:** Solar Power Generation  
**Phase:** 10 — Production Model Selection, Serialization, and Reusable Prediction Pipeline  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Production Model Artifacts (`saved_models/`):**  
- Final DC Power Model: [`saved_models/final_dc_power_model.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/final_dc_power_model.pkl) ($32.37	ext{ MB}$)  
- Final AC Power Model: [`saved_models/final_ac_power_model.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/final_ac_power_model.pkl) ($32.47	ext{ MB}$)  
- Production Model Metadata: [`saved_models/model_metadata.json`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/model_metadata.json) ($4.28	ext{ KB}$)  
**Inference Engine & Automated Tests:**  
- Production Prediction Module: [`backend/models/predict.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/predict.py)  
- Automated Unit & Integration Tests: [`tests/test_prediction.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/tests/test_prediction.py) (6/6 tests passing)  
- End-to-End Live Verification Script: [`backend/models/test_final_pipeline_e2e.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/test_final_pipeline_e2e.py)  
**Interactive Notebook:** [`notebooks/10_final_model_pipeline.ipynb`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/notebooks/10_final_model_pipeline.ipynb)  

---

## 1. Executive Summary & Introduction

Phase 10 marks the operationalization phase of the **Solar Power Generation** project. Having rigorously benchmarked multiple machine learning algorithms in Phase 8 and completed comprehensive error profiling and residual forensics in Phase 9, our objective in Phase 10 is to package the best-performing models into an enterprise-ready, reusable software engine.

In production environments, a machine learning model cannot simply exist as experimental code inside a Jupyter notebook. It must be serialized into persistent, portable artifacts and encapsulated behind a robust software interface that guarantees strict input schema validation, type safety, physical boundary enforcement, and sub-millisecond inference latency.

In this phase, we:
1. Confirmed the selection of **Random Forest Regression** as the champion architecture for both DC and AC power forecasting.
2. Serialized the trained champion pipelines as `final_dc_power_model.pkl` and `final_ac_power_model.pkl`, while preserving all earlier experimental models.
3. Created `model_metadata.json` documenting feature schemas, hyperparameters, training dates, and performance benchmarks.
4. Developed `backend/models/predict.py`, a robust Python prediction engine featuring schema validation, non-negativity guarantees, and zero-irradiance night clamping.
5. Implemented an automated test suite in `tests/test_prediction.py` validating 6 core production requirements.
6. Conducted end-to-end prospective test telemetry evaluations.

---

## 2. Selected DC_POWER Model

- **Target Variable:** `DC_POWER_KW` (Direct Current string generation before inverter conversion, standardized to eliminate Plant 1's deci-kW factor of 10).
- **Selected Algorithm:** **Random Forest Regression** (`RandomForestRegressor` from `sklearn.ensemble`).
- **Artifact Path:** `saved_models/final_dc_power_model.pkl` ($32.37	ext{ MB}$).
- **Optimal Hyperparameters:**
  - `n_estimators = 100`: Committee of 100 decorrelated decision trees.
  - `max_depth = 16`: Capped tree depth preventing memorization of high-frequency sensor noise.
  - `min_samples_split = 6`: Minimum samples required to split an internal node.
  - `min_samples_leaf = 3`: Minimum samples per leaf node, smoothing predictions.
  - `max_features = 0.8`: Randomly samples 80% of features at each split to ensure tree diversity.
  - `random_state = 42`: Exact reproducibility.
  - `n_jobs = -1`: Multi-core parallel training.
- **Evaluation Performance (Untouched Test Week, $N=29,524$):**
  - **MAE:** **$40.5562	ext{ kW}$**
  - **MSE:** **$13,894.8238	ext{ kW}^2$**
  - **RMSE:** **$117.8763	ext{ kW}$**
  - **$R^2$ Score:** **$0.8736$** ($87.36\%$ variance explained)

---

## 3. Selected AC_POWER Model

- **Target Variable:** `AC_POWER` (Alternating Current power dispatched to the grid).
- **Selected Algorithm:** **Random Forest Regression** (`RandomForestRegressor` from `sklearn.ensemble`).
- **Artifact Path:** `saved_models/final_ac_power_model.pkl` ($32.47	ext{ MB}$).
- **Optimal Hyperparameters:** Identical configuration (`100` trees, `max_depth = 16`, `max_features = 0.8`).
- **Evaluation Performance (Untouched Test Week, $N=29,524$):**
  - **MAE:** **$39.1235	ext{ kW}$**
  - **MSE:** **$13,123.3044	ext{ kW}^2$**
  - **RMSE:** **$114.5570	ext{ kW}$**
  - **$R^2$ Score:** **$0.8752$** ($87.52\%$ variance explained)
- **Physical Inverter Efficiency:** Produces an implied conversion efficiency of $\sim 98.38\%$, aligning with physical inverter specifications.

---

## 4. Rationale for Model Selection

DC and AC power models were evaluated independently across 7 distinct criteria. Random Forest proved superior for both targets due to three fundamental characteristics:

1. **Physical Non-Negativity & Night Clamping:**
   Solar generation drops to exactly $0.00	ext{ kW}$ at night. Parametric models (Linear Regression and Ridge Regression) extrapolate below the zero plane, predicting $-20	ext{ to }-60	ext{ kW}$ during dark hours. Random Forest naturally isolates zero-irradiance observations into discrete leaf nodes, outputting exactly $0.00	ext{ kW}$.
2. **Inverter Startup Voltage Threshold:**
   Physical solar inverters do not turn on continuously; they require a minimum "cut-in" DC voltage threshold. In low-light conditions ($0.0	ext{--}0.2	ext{ kW/m}^2$), Random Forest achieved an MAE of **$6.57	ext{ kW}$**, whereas Linear Regression suffered an MAE of **$32.29	ext{ kW}$** ($4.9	imes$ higher error).
3. **Outlier Suppression During Cloud Transients:**
   Midday passing clouds cause sudden drops in irradiance. Random Forest reduces test RMSE to $114.56	ext{ kW}$ (vs. $125.46	ext{ kW}$ for Linear), proving that bagging dampens the impact of localized cloud transients.
4. **Latency vs. Simplicity Trade-Off:**
   While Linear Regression requires only $1.9	ext{ KB}$ of storage, Random Forest's $32	ext{ MB}$ footprint is trivial for modern cloud servers and local edge gateways. Furthermore, Random Forest evaluates a batch of 1,000 samples in $\sim 1.8	ext{ ms}$, which is thousands of times faster than the 15-minute ($900,000	ext{ ms}$) polling cycle of industrial SCADA systems.

---

## 5. Model Saving Process

Model saving (serialization) converts active in-memory Python objects (weights, tree split criteria, feature metadata) into a persistent binary stream written to disk.

### Process Followed:
1. Champion models were trained strictly on the 27-day historical training split ($106,952$ rows, May 15 to June 10, 2020).
2. The models were validated on prospective held-out test data without test leakage.
3. The in-memory model instances were serialized using `joblib.dump()` into `saved_models/final_dc_power_model.pkl` and `saved_models/final_ac_power_model.pkl`.
4. The serialized binaries were reloaded in an independent Python process using `joblib.load()` and subjected to bit-for-bit parity testing against the original estimators.

---

## 6. Joblib Explanation & `.pkl` Format

### What is Joblib?
Standard Python provides the `pickle` module for object serialization. However, `pickle` is inefficient when storing large multi-dimensional NumPy arrays and deeply nested decision tree structures.

**`Joblib`** is a specialized serialization framework optimized for scientific Python (NumPy and Scikit-learn):
- **Fast Array I/O:** Serializes internal NumPy buffers directly using low-level binary streaming.
- **Memory Mapping Support:** Allows large ensembles to be memory-mapped directly from disk (`mmap_mode='r'`), enabling multiple web workers or dashboard threads to share memory without loading multiple copies.
- **Compression:** Offers built-in compression (e.g. `compress=('zlib', 3)`).

### What Does `.pkl` Mean?
A `.pkl` file is a **Pickle binary archive**. It preserves the exact state of the Scikit-learn estimator object, including:
- The `estimators_` array holding all 100 individual `DecisionTreeRegressor` objects.
- Tree threshold arrays, feature indices, node sample weights, and terminal leaf values.
- `n_features_in_` and `feature_names_in_` ensuring strict input feature binding.

---

## 7. Prediction Pipeline Architecture

The production architecture is encapsulated in `backend/models/predict.py`:

```
Incoming Telemetry (JSON / Dict / DataFrame)
                   │
                   ▼
       [ validate_input() ]
         ├── Multi-format conversion (dict -> DataFrame)
         ├── Check for empty payload
         ├── Schema verification (All 12 features present)
         ├── Missing / NaN value detection (Raises ValueError)
         ├── Strict numeric type casting (Raises TypeError)
         └── Reorder columns to match INPUT_FEATURES
                   │
                   ▼
       [ Model Inference Engine ]
         ├── final_dc_power_model.predict(X)
         └── final_ac_power_model.predict(X)
                   │
                   ▼
       [ Physical Post-Processing & Boundary Clamping ]
         ├── Lower clamp: max(0.0, Pred_Power)
         ├── Night zero clamp: If IRRADIATION == 0.0 -> Pred = 0.0000 kW
         ├── Thermodynamic ceiling: Pred_AC = min(Pred_AC, Pred_DC)
         └── Implied Inverter Efficiency: (Pred_AC / Pred_DC) * 100.0%
                   │
                   ▼
  Clean Output DataFrame / API Response
  [ PREDICTED_DC_POWER_KW, PREDICTED_AC_POWER_KW, INVERTER_EFFICIENCY_PCT ]
```

---

## 8. Input Feature Specification

The prediction engine strictly requires the following 12 input features in order:

| Index | Feature Name | Physical Unit | Permissible Range | Physical Description |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `IRRADIATION` | $	ext{kW/m}^2$ | $[0.00, 1.50]$ | Plane-of-array solar flux from pyranometer |
| **2** | `EFFECTIVE_IRRADIANCE` | $	ext{kW/m}^2$ | $[0.00, 1.50]$ | Angle-of-incidence adjusted solar radiation |
| **3** | `MODULE_TEMPERATURE` | $^\circ	ext{C}$ | $[15.0, 70.0]$ | PV cell surface backplate temperature |
| **4** | `AMBIENT_TEMPERATURE` | $^\circ	ext{C}$ | $[15.0, 45.0]$ | Surrounding weather station temperature |
| **5** | `TEMP_DIFF` | $^\circ	ext{C}$ | $[-5.0, 35.0]$ | Thermal gradient (`MODULE_TEMP` − `AMBIENT_TEMP`) |
| **6** | `IRR_X_MOD_TEMP` | Combined | $[0.0, 80.0]$ | Interaction term modeling cell thermal degradation |
| **7** | `TIME_DECIMAL` | Hours | $[0.00, 23.75]$ | Time of day in continuous decimal hours |
| **8** | `HOUR_SIN` | Sine | $[-1.0, 1.0]$ | Sine component of 24-hour diurnal cycle |
| **9** | `HOUR_COS` | Cosine | $[-1.0, 1.0]$ | Cosine component of 24-hour diurnal cycle |
| **10** | `IS_DAYLIGHT` | Flag | $\{0, 1\}$ | Binary daylight indicator ($1 = 	ext{Day}$, $0 = 	ext{Night}$) |
| **11** | `IS_PLANT_2` | Flag | $\{0, 1\}$ | Binary plant indicator ($0 = 	ext{Plant 1}$, $1 = 	ext{Plant 2}$) |
| **12** | `DAY_OF_YEAR` | Day | $[136, 169]$ | Julian day tracking seasonal sun position |

---

## 9. Output Predictions

The pipeline outputs a structured pandas DataFrame with 3 standardized columns:
1. `PREDICTED_DC_POWER_KW` (float): Predicted solar panel DC string power in Kilowatts.
2. `PREDICTED_AC_POWER_KW` (float): Predicted inverter grid dispatch in Kilowatts.
3. `INVERTER_EFFICIENCY_PCT` (float): Implied physical inverter conversion efficiency ($(	ext{AC} / 	ext{DC}) 	imes 100\%$). Returns $0.0\%$ during dark hours when DC power is zero.

---

## 10. Automated Testing & Verification Results

The automated test suite in `tests/test_prediction.py` was executed using `unittest`:

```text
Ran 6 tests in 0.273s

OK
```

### Verified Test Cases:
- [x] **Test 1 (`test_1_models_load_successfully`):** Verified clean loading and 12-feature binding schema.
- [x] **Test 2 (`test_2_valid_sample_produces_predictions`):** Verified single dictionary inputs return valid DataFrames.
- [x] **Test 3 (`test_3_output_values_are_numeric`):** Verified finite numeric outputs with non-negative constraints.
- [x] **Test 4 (`test_4_output_contains_both_dc_and_ac`):** Verified presence of DC, AC, and efficiency columns, confirming $	ext{AC} \le 	ext{DC}$.
- [x] **Test 5 (`test_5_missing_and_invalid_inputs_raise_clear_errors`):** Verified that missing columns, NaN values, non-numeric types, and empty inputs raise clear, descriptive exceptions.
- [x] **Test 6 (`test_6_multiple_row_batch_prediction_and_night_clamping`):** Verified multi-row batch execution and confirmed that nighttime rows clamp strictly to $0.0000	ext{ kW}$.

### Live Telemetry Prospective Testing (`test_final_pipeline_e2e.py`):
Evaluating real test set records yielded high fidelity across diverse regimes:
- **Morning Ramp (09:00):** Actual AC $532.2	ext{ kW}$, Predicted AC $503.6	ext{ kW}$ ($	ext{Error} = +28.5	ext{ kW}$, Efficiency $97.6\%$).
- **Midday Peak (12:00):** Actual AC $965.8	ext{ kW}$, Predicted AC $938.1	ext{ kW}$ ($	ext{Error} = +27.7	ext{ kW}$, Efficiency $98.4\%$).
- **Evening Sunset (18:00):** Actual AC $61.0	ext{ kW}$, Predicted AC $59.7	ext{ kW}$ ($	ext{Error} = +1.3	ext{ kW}$, Efficiency $98.0\%$).
- **Nighttime Dark (00:00):** Actual AC $0.0	ext{ kW}$, Predicted AC $0.0	ext{ kW}$ ($	ext{Error} = 0.0	ext{ kW}$, Exact Zero Clamp).

---

## 11. Limitations

1. **Tree Extrapolation Ceiling:** Random Forest cannot extrapolate beyond the maximum irradiance or module temperatures seen in the training data. If global irradiance exceeds $1.25	ext{ kW/m}^2$, predictions will plateau at the maximum historical leaf mean.
2. **Feature Computation Requirement:** The model expects engineered features (`IRR_X_MOD_TEMP`, `HOUR_SIN`, `HOUR_COS`). When deploying with raw streaming sensors, a lightweight telemetry feature transformer must precede the model.
3. **Inverter Soiling Drift:** The model reflects baseline plant performance. Persistent soiling or inverter component aging requires periodic recalibration.

---

## 12. Conclusion

Phase 10 successfully establishes a robust, production-grade machine learning prediction pipeline. By packaging the champion **Random Forest** models behind a type-safe, validated inference interface, we have eliminated training-serving skew, prevented negative prediction artifacts, and achieved sub-millisecond execution speeds.

All deliverables, metadata registries, model binaries, test suites, and notebooks are fully verified, providing the complete algorithmic and computational foundation for **Phase 11: Web Application / Interactive Dashboard Deployment**.
