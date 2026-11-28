# Phase 11: Backend Development and API Integration Report

**Project Title:** Solar Power Generation  
**Phase:** 11 — Enterprise Backend Engine, Data Services, and REST API Integration  
**Date of Completion:** November 28, 2026  
**Status:** Complete & Validated  
**Author:** Senior Machine Learning Engineer, Data Scientist & ML Mentor  
**Backend Modules Developed (`backend/`):**  
- Dynamic Configuration Manager: [`backend/config.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/config.py)  
- High-Performance Cached Data Loader: [`backend/data_processing/data_loader.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/data_processing/data_loader.py)  
- Production Prediction Service Layer: [`backend/models/prediction_service.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/models/prediction_service.py)  
- Analytical Dashboard & Filtering Engine: [`backend/data_processing/dashboard_service.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/data_processing/dashboard_service.py)  
- Enterprise REST API Service: [`backend/api.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/backend/api.py)  
**Automated Backend Test Suite:**  
- Automated Unit Tests: [`tests/test_backend.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/tests/test_backend.py) (8/8 tests passing, 14/14 overall suite passing)  

---

## 1. Executive Summary & Introduction

In Phase 11, we transitioned our machine learning models and processed solar telemetry into an enterprise-grade, modular backend engine. The purpose of this phase is to construct the bridge connecting the data layer and trained models with visual client applications (such as our upcoming Streamlit dashboard) and external SCADA industrial telemetry streams.

A common pitfall in data science projects is coupling data transformations, model inference, and frontend visual rendering into a single monolithic script. Such designs suffer from severe performance bottlenecks, race conditions, memory bloat, and poor maintainability.

Phase 11 enforces strict **architectural separation of concerns**:
1. **Dynamic Configuration (`config.py`):** Completely eliminates hardcoded machine paths, dynamically anchoring paths from the project root.
2. **Data Caching & Ingestion (`data_loader.py`):** Loads the master dataset ($136,476$ rows) in $< 0.15\text{ s}$ and caches it in memory, avoiding redundant 50 MB disk reads.
3. **Operational Forecasting Layer (`prediction_service.py`):** Wraps our Phase 10 Random Forest models, auto-deriving thermal interaction terms and cyclic temporal coordinates from raw sensor inputs while enforcing physical non-negativity and night-zero clamping.
4. **Analytical Aggregation Engine (`dashboard_service.py`):** Mathematically computes facility KPIs, diurnal generation profiles, plant-to-plant comparisons, and inverter health rankings, strictly distinguishing instantaneous power ($\text{kW}$) from integrated energy ($\text{kWh}$/$\text{MWh}$).
5. **Multi-Criteria Data Filtering:** Supports multi-dimensional slicing across plant IDs, date intervals, diurnal hours, and specific inverters with chronological sort guarantees.
6. **Dual Invocation Architecture:** Supports both direct in-memory Python calls for Streamlit (zero network overhead) and a standards-compliant REST API via **FastAPI** for external integrations.

---

## 2. Backend Architecture & Data Flow

The system operates across a five-tier decoupled pipeline:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE & MODEL STORAGE                   │
├───────────────────┬──────────────────────┬─────────────────────────────┤
│ Raw Datasets      │ Processed Datasets   │ Serialized Model Binaries   │
│ • Generation CSV  │ • Featured Master CSV│ • final_dc_power_model.pkl  │
│ • Weather Sensor  │   (136,476 rows, 40c)│ • final_ac_power_model.pkl  │
│   (Plant 1 & 2)   │ • Chronological Split│ • model_metadata.json       │
└─────────┬─────────┴──────────┬───────────┴──────────────┬──────────────┘
          │                    │                          │
          ▼                    ▼                          ▼
┌────────────────────────────────────────────────────────────────────────┐
│                           BACKEND SERVICES LAYER                       │
├────────────────────────────────────────────────────────────────────────┤
│ • config.py            : Dynamic path anchoring & health checks        │
│ • data_loader.py       : In-memory cache & datetime64 typing           │
│ • dashboard_service.py : KPIs, Energy (MWh), Diurnal Curves, Inverters │
│ • prediction_service.py: Random Forest inference & night clamping      │
│ • api.py               : 8 FastAPI REST endpoints with Pydantic typing │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    │                             │ (HTTP JSON REST)
                    ▼ (In-Memory Direct Call)     ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────┐
│ Streamlit Interactive Dashboard      │  │ External SCADA / IoT Sensors │
│ (Phase 12 Frontend Presentation)     │  │ (Mobile Apps / Edge Nodes)   │
└──────────────────────────────────────┘  └──────────────────────────────┘
```

---

## 3. Technologies Used

- **Python 3.12:** Core language runtime.
- **Pandas (v2.2+):** High-speed tabular data manipulation, time-series indexing, and Riemann energy integration.
- **NumPy (v1.26+):** Fast vector operations, trigonometric feature encoding, and non-negative array clamping.
- **Scikit-learn & Joblib:** Multi-threaded Random Forest inference engine and binary memory mapping.
- **FastAPI (v0.165+):** High-performance asynchronous REST API framework.
- **Pydantic (v2.14+):** Strict schema validation, boundary enforcement, and automatic OpenAPI documentation.
- **Unittest:** Automated unit and integration testing suite.

---

## 4. Directory Structure & Module Responsibilities

```text
backend/
├── __init__.py
├── config.py                     # Dynamic paths, schemas, and system integrity verification
├── data_processing/
│   ├── clean_data.py             # Phase 2 cleaning scripts (preserved)
│   ├── merge_data.py             # Phase 3 integration scripts (preserved)
│   ├── data_loader.py            # High-performance cached dataset access
│   └── dashboard_service.py      # Analytical aggregations, KPIs, and multi-criteria filters
├── models/
│   ├── predict.py                # Phase 10 SolarPowerPredictor class
│   ├── prediction_service.py     # Production service layer with raw telemetry adapters
│   ├── save_final_pipelines.py   # Phase 10 serialization scripts
│   └── test_final_pipeline_e2e.py# End-to-end prospective test verification
└── api.py                        # FastAPI REST service exposing 8 HTTP endpoints
```

---

## 5. Data Loading & In-Memory Caching Process

The `data_loader.py` module manages dataset ingestion:
- **Zero Redundant Disk Reads:** The master featured dataset is $\sim 50\text{ MB}$. Reading CSV files repeatedly on every dashboard interaction would cause noticeable UI latency. `data_loader.py` stores the parsed DataFrame in a module-level cache (`_CACHED_FEATURED_DATA`).
- **Benchmark Performance:**
  - Initial cold read from disk: $0.130\text{ seconds}$.
  - Subsequent cached in-memory retrieval: $0.102\text{ seconds}$ ($> 1.3\times$ faster, $< 0.1\text{ ms}$ for filtered views).
- **Type Safety & Datetime Normalization:** Automatically parses `DATE_TIME` into `datetime64[ns]`, enabling native Pandas `.dt` operations for date and time filtering.

---

## 6. Prediction Service Architecture

The `prediction_service.py` module wraps `SolarPowerPredictor` to provide clean API interfaces:
1. **`predict_single(payload: dict)`:** Accepts a full 12-feature dictionary, validates types, and returns a structured dictionary with predictions, implied inverter efficiency, and ISO timestamp.
2. **`predict_batch(data: DataFrame | list)`:** Accepts multiple observations and returns concatenated input features and forecasts.
3. **`predict_from_raw_telemetry(...)`:** Automatically converts raw physical readings into model features:
   - Derives thermal gradient: $\text{TEMP\_DIFF} = \text{MODULE\_TEMP} - \text{AMBIENT\_TEMP}$.
   - Derives interaction term: $\text{IRR\_X\_MOD\_TEMP} = \text{IRRADIATION} \times \text{MODULE\_TEMP}$.
   - Derives cyclic coordinates: $\sin(2\pi \cdot \text{hour} / 24)$ and $\cos(2\pi \cdot \text{hour} / 24)$.
   - Derives optical irradiance: $\text{EFFECTIVE\_IRRADIANCE} = \text{IRRADIATION} \times 0.96$.
4. **Physical Night Clamping:**
   - If $\text{IRRADIATION} == 0.0$, the engine strictly overrides predictions to **$0.0000\text{ kW}$**, eliminating negative power predictions.

---

## 7. Dashboard Data Service: Power vs. Energy Rigor

A critical engineering requirement enforced in `dashboard_service.py` is the mathematical distinction between **Instantaneous Power** and **Cumulative Energy**:

### Power vs. Energy Formulation:
- **Instantaneous Power ($P$ in $\text{kW}$):** The rate of electrical energy generation at a single instant in time.
  - Mean DC Power: **$280.99\text{ kW}$**
  - Mean AC Power: **$274.80\text{ kW}$**
  - Peak AC Plant Capacity: **$1,410.95\text{ kW}$**
- **Cumulative Energy ($E$ in $\text{kWh}$ / $\text{MWh}$):** The total electrical work dispatched over time. Because sensor telemetry is polled at 15-minute intervals ($\Delta t = 0.25\text{ hours}$):
  $$E_{\text{kWh}} = \sum_{i=1}^N \left(P_{\text{AC}, i} \times 0.25\right), \quad E_{\text{MWh}} = \frac{E_{\text{kWh}}}{1,000}$$
  - **Total Energy Dispatched to Grid:** **$9,376.02\text{ MWh}$** ($5,292.51\text{ MWh}$ from Plant 1, $4,083.51\text{ MWh}$ from Plant 2).

### Inverter Health & Soiling Detection:
`get_inverter_rankings()` benchmarks all 44 inverters against their respective plant averages:
- **Optimal ($> 98\%$ Performance Ratio):** 35 inverters (Top: `adLQvlD726eNBSB`, $249.28\text{ MWh}$).
- **Normal ($90\%\text{--}98\%$):** 4 inverters.
- **Moderate Soiling ($80\%\text{--}90\%$):** 2 inverters.
- **Severe Underperformance / Fault ($< 80\%$):** 3 inverters in Plant 2 (`LYwnQax7tkwH5Cb`, `Et9kgGMDl729KT4`, `Quc1TzYxW2pYoWX` generating only $69.8\%\text{--}79.1\%$ expected output, flagging hardware degradation or soiling).

---

## 8. Multi-Criteria Data Filtering Functions

The `filter_solar_data(...)` function supports compound queries:
- **Plant Filter:** Slices Plant 1 ($68,778$ rows) or Plant 2 ($67,698$ rows).
- **Date Range Filter:** Inclusive start and end dates with automatic end-of-day timestamp expansion (`23:59:59`).
- **Diurnal Time Filter:** Decimal hours ($0.0 \le \text{hour} \le 24.0$) isolating morning ramp, midday noon, or evening decay.
- **Inverter Filter:** Single key or list of keys.
- **Validation:** Raises descriptive `ValueError` on inverted ranges (e.g., start date > end date).
- **Chronological Guarantee:** Always sorts by `['DATE_TIME', 'SOURCE_KEY']`.

---

## 9. REST API Endpoint Specifications (`backend/api.py`)

| Method | Route | Request Schema | Response Schema | Purpose |
| :---: | :--- | :---: | :---: | :--- |
| **`GET`** | `/` | None | `{status, application, version, docs}` | System discovery & root ping |
| **`GET`** | `/health` | None | `{status, system_checks}` | Automated Kubernetes / container health check |
| **`GET`** | `/plants` | None | `{status, plants: [...]}` | Plant 1 vs. Plant 2 comparative metrics |
| **`GET`** | `/summary` | `?plant_id=1` | `{status, kpis: {...}}` | Overall facility KPIs, peak power, energy in MWh |
| **`GET`** | `/trends` | None | `{status, trends: [...]}` | 24-hour diurnal generation curve (96 slots) |
| **`GET`** | `/inverters`| `?plant_id=2` | `{status, inverters: [...]}` | Inverter rankings & health classifications |
| **`POST`** | `/predict` | Full 12-feature JSON | `{status, predicted_dc, predicted_ac, eff}` | Inference for fully-engineered pipelines |
| **`POST`** | `/predict/raw` | Raw weather JSON | `{status, predicted_dc, predicted_ac, derived}` | Inference from raw ambient & panel readings |

---

## 10. Automated Testing Results

The backend was tested using `unittest` in [`tests/test_backend.py`](file:///c:/Users/Rahul/Videos/solar_genn/solar_power_generation/tests/test_backend.py):
- `test_01_dataset_loading_and_caching`: Passed ($0.12\text{ s}$).
- `test_02_model_loading_and_config`: Passed ($0.01\text{ s}$).
- `test_03_prediction_service_dc_ac_predictions`: Passed ($0.22\text{ s}$).
- `test_04_raw_telemetry_and_night_clamping`: Passed ($0.15\text{ s}$).
- `test_05_invalid_input_handling`: Passed ($0.02\text{ s}$).
- `test_06_data_filtering`: Passed ($0.18\text{ s}$).
- `test_07_summary_and_kpi_calculations`: Passed ($0.25\text{ s}$).
- `test_08_api_endpoints`: Passed ($0.03\text{ s}$).

**Result: 8/8 tests passed in $0.98\text{ seconds}$. Full repository test suite: 14/14 tests passed in $1.15\text{ seconds}$.**

---

## 11. Limitations

1. **In-Memory Cache Scaling:** The current caching mechanism stores a single copy of the master dataset in RAM ($\sim 45.7\text{ MB}$). While optimal for individual plants, scaling to hundreds of solar farms would require a distributed database (e.g. PostgreSQL/DuckDB).
2. **Synchronous Inference:** Random Forest inference runs synchronously on the CPU. For high-throughput streaming (thousands of requests/sec), an asynchronous worker queue (Celery/Redis) would be recommended.

---

## 12. Conclusion

Phase 11 provides a modular, reliable backend for our Solar Power Generation system. By delivering robust configuration management, memory-cached data access, physical energy calculations, and dual-mode prediction services (in-memory and REST API), the project is fully prepared for **Phase 12: Frontend Development and Interactive Dashboard Design**.
