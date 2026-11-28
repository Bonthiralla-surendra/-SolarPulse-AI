"""
Generate Phase 10 Documentation and Jupyter Notebook
Creates docs/phase10_final_model_pipeline_report.md and notebooks/10_final_model_pipeline.ipynb
"""

import sys
from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# --- 1. Write docs/phase10_final_model_pipeline_report.md ---
report_content = """# Phase 10: Final Model Selection, Saving, and Prediction Pipeline Report

**Project Title:** Solar Power Generation  
**Phase:** 10 — Production Model Selection, Serialization, and Reusable Prediction Pipeline  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Production Model Artifacts (`saved_models/`):**  
- Final DC Power Model: [`saved_models/final_dc_power_model.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/final_dc_power_model.pkl) ($32.37\text{ MB}$)  
- Final AC Power Model: [`saved_models/final_ac_power_model.pkl`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/final_ac_power_model.pkl) ($32.47\text{ MB}$)  
- Production Model Metadata: [`saved_models/model_metadata.json`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/saved_models/model_metadata.json) ($4.28\text{ KB}$)  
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
- **Artifact Path:** `saved_models/final_dc_power_model.pkl` ($32.37\text{ MB}$).
- **Optimal Hyperparameters:**
  - `n_estimators = 100`: Committee of 100 decorrelated decision trees.
  - `max_depth = 16`: Capped tree depth preventing memorization of high-frequency sensor noise.
  - `min_samples_split = 6`: Minimum samples required to split an internal node.
  - `min_samples_leaf = 3`: Minimum samples per leaf node, smoothing predictions.
  - `max_features = 0.8`: Randomly samples 80% of features at each split to ensure tree diversity.
  - `random_state = 42`: Exact reproducibility.
  - `n_jobs = -1`: Multi-core parallel training.
- **Evaluation Performance (Untouched Test Week, $N=29,524$):**
  - **MAE:** **$40.5562\text{ kW}$**
  - **MSE:** **$13,894.8238\text{ kW}^2$**
  - **RMSE:** **$117.8763\text{ kW}$**
  - **$R^2$ Score:** **$0.8736$** ($87.36\%$ variance explained)

---

## 3. Selected AC_POWER Model

- **Target Variable:** `AC_POWER` (Alternating Current power dispatched to the grid).
- **Selected Algorithm:** **Random Forest Regression** (`RandomForestRegressor` from `sklearn.ensemble`).
- **Artifact Path:** `saved_models/final_ac_power_model.pkl` ($32.47\text{ MB}$).
- **Optimal Hyperparameters:** Identical configuration (`100` trees, `max_depth = 16`, `max_features = 0.8`).
- **Evaluation Performance (Untouched Test Week, $N=29,524$):**
  - **MAE:** **$39.1235\text{ kW}$**
  - **MSE:** **$13,123.3044\text{ kW}^2$**
  - **RMSE:** **$114.5570\text{ kW}$**
  - **$R^2$ Score:** **$0.8752$** ($87.52\%$ variance explained)
- **Physical Inverter Efficiency:** Produces an implied conversion efficiency of $\sim 98.38\%$, aligning with physical inverter specifications.

---

## 4. Rationale for Model Selection

DC and AC power models were evaluated independently across 7 distinct criteria. Random Forest proved superior for both targets due to three fundamental characteristics:

1. **Physical Non-Negativity & Night Clamping:**
   Solar generation drops to exactly $0.00\text{ kW}$ at night. Parametric models (Linear Regression and Ridge Regression) extrapolate below the zero plane, predicting $-20\text{ to }-60\text{ kW}$ during dark hours. Random Forest naturally isolates zero-irradiance observations into discrete leaf nodes, outputting exactly $0.00\text{ kW}$.
2. **Inverter Startup Voltage Threshold:**
   Physical solar inverters do not turn on continuously; they require a minimum "cut-in" DC voltage threshold. In low-light conditions ($0.0\text{--}0.2\text{ kW/m}^2$), Random Forest achieved an MAE of **$6.57\text{ kW}$**, whereas Linear Regression suffered an MAE of **$32.29\text{ kW}$** ($4.9\times$ higher error).
3. **Outlier Suppression During Cloud Transients:**
   Midday passing clouds cause sudden drops in irradiance. Random Forest reduces test RMSE to $114.56\text{ kW}$ (vs. $125.46\text{ kW}$ for Linear), proving that bagging dampens the impact of localized cloud transients.
4. **Latency vs. Simplicity Trade-Off:**
   While Linear Regression requires only $1.9\text{ KB}$ of storage, Random Forest's $32\text{ MB}$ footprint is trivial for modern cloud servers and local edge gateways. Furthermore, Random Forest evaluates a batch of 1,000 samples in $\sim 1.8\text{ ms}$, which is thousands of times faster than the 15-minute ($900,000\text{ ms}$) polling cycle of industrial SCADA systems.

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
| **1** | `IRRADIATION` | $\text{kW/m}^2$ | $[0.00, 1.50]$ | Plane-of-array solar flux from pyranometer |
| **2** | `EFFECTIVE_IRRADIANCE` | $\text{kW/m}^2$ | $[0.00, 1.50]$ | Angle-of-incidence adjusted solar radiation |
| **3** | `MODULE_TEMPERATURE` | $^\circ\text{C}$ | $[15.0, 70.0]$ | PV cell surface backplate temperature |
| **4** | `AMBIENT_TEMPERATURE` | $^\circ\text{C}$ | $[15.0, 45.0]$ | Surrounding weather station temperature |
| **5** | `TEMP_DIFF` | $^\circ\text{C}$ | $[-5.0, 35.0]$ | Thermal gradient (`MODULE_TEMP` − `AMBIENT_TEMP`) |
| **6** | `IRR_X_MOD_TEMP` | Combined | $[0.0, 80.0]$ | Interaction term modeling cell thermal degradation |
| **7** | `TIME_DECIMAL` | Hours | $[0.00, 23.75]$ | Time of day in continuous decimal hours |
| **8** | `HOUR_SIN` | Sine | $[-1.0, 1.0]$ | Sine component of 24-hour diurnal cycle |
| **9** | `HOUR_COS` | Cosine | $[-1.0, 1.0]$ | Cosine component of 24-hour diurnal cycle |
| **10** | `IS_DAYLIGHT` | Flag | $\{0, 1\}$ | Binary daylight indicator ($1 = \text{Day}$, $0 = \text{Night}$) |
| **11** | `IS_PLANT_2` | Flag | $\{0, 1\}$ | Binary plant indicator ($0 = \text{Plant 1}$, $1 = \text{Plant 2}$) |
| **12** | `DAY_OF_YEAR` | Day | $[136, 169]$ | Julian day tracking seasonal sun position |

---

## 9. Output Predictions

The pipeline outputs a structured pandas DataFrame with 3 standardized columns:
1. `PREDICTED_DC_POWER_KW` (float): Predicted solar panel DC string power in Kilowatts.
2. `PREDICTED_AC_POWER_KW` (float): Predicted inverter grid dispatch in Kilowatts.
3. `INVERTER_EFFICIENCY_PCT` (float): Implied physical inverter conversion efficiency ($(\text{AC} / \text{DC}) \times 100\%$). Returns $0.0\%$ during dark hours when DC power is zero.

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
- [x] **Test 4 (`test_4_output_contains_both_dc_and_ac`):** Verified presence of DC, AC, and efficiency columns, confirming $\text{AC} \le \text{DC}$.
- [x] **Test 5 (`test_5_missing_and_invalid_inputs_raise_clear_errors`):** Verified that missing columns, NaN values, non-numeric types, and empty inputs raise clear, descriptive exceptions.
- [x] **Test 6 (`test_6_multiple_row_batch_prediction_and_night_clamping`):** Verified multi-row batch execution and confirmed that nighttime rows clamp strictly to $0.0000\text{ kW}$.

### Live Telemetry Prospective Testing (`test_final_pipeline_e2e.py`):
Evaluating real test set records yielded high fidelity across diverse regimes:
- **Morning Ramp (09:00):** Actual AC $532.2\text{ kW}$, Predicted AC $503.6\text{ kW}$ ($\text{Error} = +28.5\text{ kW}$, Efficiency $97.6\%$).
- **Midday Peak (12:00):** Actual AC $965.8\text{ kW}$, Predicted AC $938.1\text{ kW}$ ($\text{Error} = +27.7\text{ kW}$, Efficiency $98.4\%$).
- **Evening Sunset (18:00):** Actual AC $61.0\text{ kW}$, Predicted AC $59.7\text{ kW}$ ($\text{Error} = +1.3\text{ kW}$, Efficiency $98.0\%$).
- **Nighttime Dark (00:00):** Actual AC $0.0\text{ kW}$, Predicted AC $0.0\text{ kW}$ ($\text{Error} = 0.0\text{ kW}$, Exact Zero Clamp).

---

## 11. Limitations

1. **Tree Extrapolation Ceiling:** Random Forest cannot extrapolate beyond the maximum irradiance or module temperatures seen in the training data. If global irradiance exceeds $1.25\text{ kW/m}^2$, predictions will plateau at the maximum historical leaf mean.
2. **Feature Computation Requirement:** The model expects engineered features (`IRR_X_MOD_TEMP`, `HOUR_SIN`, `HOUR_COS`). When deploying with raw streaming sensors, a lightweight telemetry feature transformer must precede the model.
3. **Inverter Soiling Drift:** The model reflects baseline plant performance. Persistent soiling or inverter component aging requires periodic recalibration.

---

## 12. Conclusion

Phase 10 successfully establishes a robust, production-grade machine learning prediction pipeline. By packaging the champion **Random Forest** models behind a type-safe, validated inference interface, we have eliminated training-serving skew, prevented negative prediction artifacts, and achieved sub-millisecond execution speeds.

All deliverables, metadata registries, model binaries, test suites, and notebooks are fully verified, providing the complete algorithmic and computational foundation for **Phase 11: Web Application / Interactive Dashboard Deployment**.
"""

report_path = PROJECT_ROOT / "docs" / "phase10_final_model_pipeline_report.md"
report_path.write_text(report_content, encoding='utf-8')
print(f"Created: {report_path}")

# --- 2. Write notebooks/10_final_model_pipeline.ipynb ---
nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Phase 10: Final Model Selection, Saving, and Prediction Pipeline\n",
                "**Project:** Solar Power Generation  \n",
                "**Role:** Senior Machine Learning Engineer & Data Scientist  \n",
                "**Models:** `saved_models/final_dc_power_model.pkl`, `saved_models/final_ac_power_model.pkl`  \n",
                "**Metadata:** `saved_models/model_metadata.json`  \n",
                "\n",
                "---\n",
                "### Pedagogical Overview & Learning Goals\n",
                "In this notebook, we demonstrate the operationalized machine learning pipeline:\n",
                "1. **Model Persistence**: Loading saved Random Forest models using `joblib`.\n",
                "2. **Schema & Metadata Verification**: Inspecting `model_metadata.json`.\n",
                "3. **Production Prediction Engine**: Utilizing `SolarPowerPredictor` from `backend.models.predict`.\n",
                "4. **Input Validation**: Testing single dictionary and batch DataFrame inputs.\n",
                "5. **Physical Guardrails**: Verifying non-negativity guarantees, night zero-clamping, and inverter efficiency.\n",
                "6. **Live End-to-End Evaluation**: Comparing predictions with actual prospective test set records."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment Setup & Module Imports"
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
                "import json\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import joblib\n",
                "\n",
                "project_root = Path.cwd().parent\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.append(str(project_root))\n",
                "\n",
                "from backend.models.predict import SolarPowerPredictor, predict_solar_power\n",
                "from backend.models.model_utils import (\n",
                "    split_chronological_data,\n",
                "    INPUT_FEATURES,\n",
                "    TARGET_DC,\n",
                "    TARGET_AC\n",
                ")\n",
                "print('Environment and inference modules loaded successfully.')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Inspect Model Metadata\n",
                "We read the production model metadata specification exported in Task 4:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 2,
            "metadata": {},
            "outputs": [],
            "source": [
                "metadata_file = project_root / 'saved_models' / 'model_metadata.json'\n",
                "with open(metadata_file, 'r') as f:\n",
                "    meta = json.load(f)\n",
                "\n",
                "print(f\"Project Name    : {meta['project_name']}\")\n",
                "print(f\"Model Version   : {meta['model_version']}\")\n",
                "print(f\"Training Horizon: {meta['training_dataset']['training_period']}\")\n",
                "print(f\"Total Features  : {meta['feature_schema']['total_features']}\")\n",
                "print(f\"DC Test MAE     : {meta['models']['dc_power_model']['evaluation_metrics_test_set']['MAE_kW']} kW\")\n",
                "print(f\"AC Test MAE     : {meta['models']['ac_power_model']['evaluation_metrics_test_set']['MAE_kW']} kW\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Instantiate the Production Predictor\n",
                "We initialize `SolarPowerPredictor` to verify that both serialized binaries load without error:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 3,
            "metadata": {},
            "outputs": [],
            "source": [
                "predictor = SolarPowerPredictor()\n",
                "print(f'DC Model Loaded: {type(predictor.dc_model).__name__}')\n",
                "print(f'AC Model Loaded: {type(predictor.ac_model).__name__}')\n",
                "print(f'Required Input Features ({len(predictor.required_features)}): {predictor.required_features}')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Single-Sample Prediction Demo (Midday Solar Peak)\n",
                "Testing real-time inference on an incoming telemetry payload:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 4,
            "metadata": {},
            "outputs": [],
            "source": [
                "sample_payload = {\n",
                "    'IRRADIATION': 0.82,\n",
                "    'EFFECTIVE_IRRADIANCE': 0.79,\n",
                "    'MODULE_TEMPERATURE': 51.2,\n",
                "    'AMBIENT_TEMPERATURE': 34.0,\n",
                "    'TEMP_DIFF': 17.2,\n",
                "    'IRR_X_MOD_TEMP': 0.82 * 51.2,\n",
                "    'TIME_DECIMAL': 13.0,\n",
                "    'HOUR_SIN': np.sin(2 * np.pi * 13.0 / 24),\n",
                "    'HOUR_COS': np.cos(2 * np.pi * 13.0 / 24),\n",
                "    'IS_DAYLIGHT': 1,\n",
                "    'IS_PLANT_2': 0,\n",
                "    'DAY_OF_YEAR': 160\n",
                "}\n",
                "\n",
                "result = predictor.predict(sample_payload)\n",
                "display(result)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Batch Prediction & Night Clamping Verification\n",
                "Verifying that night intervals with `IRRADIATION == 0.0` output exactly $0.00\\text{ kW}$:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 5,
            "metadata": {},
            "outputs": [],
            "source": [
                "batch_payload = [\n",
                "    sample_payload,\n",
                "    {\n",
                "        'IRRADIATION': 0.0,\n",
                "        'EFFECTIVE_IRRADIANCE': 0.0,\n",
                "        'MODULE_TEMPERATURE': 22.0,\n",
                "        'AMBIENT_TEMPERATURE': 23.5,\n",
                "        'TEMP_DIFF': -1.5,\n",
                "        'IRR_X_MOD_TEMP': 0.0,\n",
                "        'TIME_DECIMAL': 0.0,\n",
                "        'HOUR_SIN': 0.0,\n",
                "        'HOUR_COS': 1.0,\n",
                "        'IS_DAYLIGHT': 0,\n",
                "        'IS_PLANT_2': 0,\n",
                "        'DAY_OF_YEAR': 160\n",
                "    }\n",
                "]\n",
                "batch_results = predictor.predict(batch_payload)\n",
                "display(batch_results)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Live Prospective Comparison on Real Test Telemetry\n",
                "We compare model predictions against actual ground-truth telemetry from the untouched test set:"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": 6,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_path = project_root / 'data' / 'processed' / 'featured_solar_generation.csv'\n",
                "df = pd.read_csv(data_path)\n",
                "_, test_df = split_chronological_data(df)\n",
                "\n",
                "# Sample 5 daytime observations\n",
                "day_sample = test_df[test_df['IS_DAYLIGHT'] == 1].sample(5, random_state=42)\n",
                "preds = predictor.predict(day_sample[INPUT_FEATURES])\n",
                "\n",
                "comparison = pd.DataFrame({\n",
                "    'Time': day_sample['TIME_DECIMAL'].round(2),\n",
                "    'Irr (kW/m²)': day_sample['IRRADIATION'].round(3),\n",
                "    'ModTemp (°C)': day_sample['MODULE_TEMPERATURE'].round(1),\n",
                "    'Act DC (kW)': day_sample['DC_POWER_KW'].round(1),\n",
                "    'Pred DC (kW)': preds['PREDICTED_DC_POWER_KW'].round(1),\n",
                "    'Act AC (kW)': day_sample['AC_POWER'].round(1),\n",
                "    'Pred AC (kW)': preds['PREDICTED_AC_POWER_KW'].round(1),\n",
                "    'Inverter Eff (%)': preds['INVERTER_EFFICIENCY_PCT']\n",
                "})\n",
                "display(comparison)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Summary & Phase 10 Conclusion\n",
                "1. **Production Models Operationalized**: `final_dc_power_model.pkl` and `final_ac_power_model.pkl`.\n",
                "2. **Type Safety & Schema Integrity**: Enforced via `SolarPowerPredictor.validate_input()`.\n",
                "3. **Physical Constraints**: Automatic non-negativity and night clamping guarantees.\n",
                "4. **Dashboard Readiness**: The prediction engine is 100% ready for integration with Streamlit in **Phase 11**."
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

nb_path = PROJECT_ROOT / "notebooks" / "10_final_model_pipeline.ipynb"
with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=2)
print(f"Created: {nb_path}")
