# ☀️ Solar Power Generation — End-to-End Monitoring & Predictive Intelligence System

[![Python Version](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-CC0%201.0%20Universal-green.svg)](https://creativecommons.org/publicdomain/zero/1.0/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-teal.svg)](https://fastapi.tiangolo.com/)
[![Tests Passing](https://img.shields.io/badge/Tests-67%2F67%20Passed-brightgreen.svg)](tests/)

An enterprise-grade, end-to-end Data Science and Machine Learning application designed to monitor solar power plant telemetry, harmonize multi-plant sensor readings, forecast Direct Current (DC) and Alternating Current (AC) power outputs, detect inverter underperformance, and provide real-time interactive analytics through a multi-page Streamlit dashboard and FastAPI backend.

---

## 📋 Table of Contents
1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Information & Setup](#4-dataset-information--setup)
5. [Technologies Used](#5-technologies-used)
6. [Machine Learning Models & Physical Constraints](#6-machine-learning-models--physical-constraints)
7. [Model Performance & Evaluation](#7-model-performance--evaluation)
8. [Project Folder Structure](#8-project-folder-structure)
9. [Installation & Setup](#9-installation--setup)
10. [How to Run the Application](#10-how-to-run-the-application)
11. [Dashboard Architecture & Features](#11-dashboard-architecture--features)
12. [Automated Testing & Quality Assurance](#12-automated-testing--quality-assurance)
13. [Project Limitations](#13-project-limitations)
14. [Future Scope](#14-future-scope)
15. [Author & Academic Attribution](#15-author--academic-attribution)

---

## 1. Project Overview
Photovoltaic (PV) power plants are subject to extreme diurnal fluctuations, weather intermittency, and thermal efficiency losses. This project builds a unified Data Science platform that combines 34 days of 15-minute telemetry from two commercial solar plants (44 total inverters) and weather stations into an integrated analytical pipeline:
- **Data Harmonization**: Solved an undocumented $10\times$ deci-kW telemetry scaling discrepancy in Plant 1 DC measurements, aligning both plants to an empirical $97.80\%$ inverter conversion efficiency.
- **Physics-Informed Feature Engineering**: Derived thermodynamic gradients ($\Delta T = T_{\text{module}} - T_{\text{ambient}}$), non-linear thermal interactions, cyclical solar trigonometric projections, and temperature-derated effective irradiance.
- **Dual-Target Machine Learning**: Deployed optimized Random Forest regressors delivering sub-millisecond predictions for both DC generation and grid AC power.
- **Interactive Multi-Page Web App**: Built a modern Streamlit monitoring dashboard featuring executive summaries, plant benchmarks, weather dynamics, what-if forecasting, and fleet health diagnostics.

---

## 2. Problem Statement
Solar plant operators and grid managers face three critical challenges:
1. **Unreliable Power Forecasts**: Solar generation varies dramatically based on cloud cover, solar elevation, and panel surface heating (panels lose $\approx 0.4\%$ efficiency per $^\circ\text{C}$ above STC).
2. **Telemetry Scale Inconsistencies**: Multi-plant SCADA systems often report differing sensor unit scales (e.g., Plant 1 reporting DC power in deci-kW while Plant 2 reports in standard kW).
3. **Inverter Degradation & Soiling**: Inverter faults or module dust accumulation reduce energy dispatch by $10\text{--}25\%$ without triggering hard electrical shutdowns.

This system provides continuous predictive baselines, allowing operators to compare real-time generation against physics-based expected yields and identify degraded inverters immediately.

---

## 3. Objectives
1. **Clean & Merge**: Clean, deduplicate, and join solar generation telemetry with weather sensor stations without data leakage or row explosion (136,476 synchronized observations).
2. **Perform Exploratory & Statistical Analysis**: Statistically validate the diurnal solar cycle, weather correlations, and plant performance differentials using parametric and non-parametric hypothesis tests.
3. **Engineer Domain Features**: Formulate continuous decimal solar hours, cyclical unit-circle harmonic angles, thermal gradients, and optical interaction terms.
4. **Train & Benchmark ML Models**: Compare baseline Linear Regression, regularized Ridge Regression, and non-linear Random Forest against naive dummy baselines using a strict prospective chronological split (27 days train / 7 days test).
5. **Enforce Physical Constraints**: Guarantee non-negative power output ($P \ge 0.0\text{ kW}$), strict night-time zero clamping ($P = 0.0\text{ kW}$ when $\text{Irradiation} = 0.0$), and thermodynamic inverter conversion limits ($P_{\text{AC}} \le P_{\text{DC}}$).
6. **Deploy Interactive Dashboard & API**: Deliver a multi-page Streamlit web suite and RESTful FastAPI microservice.

---

## 4. Dataset Information & Setup
The project utilizes the public **Solar Power Generation Data** from Kaggle:
- **Source Link**: [Kaggle: Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) (by Ani Kannal)
- **License**: Creative Commons Zero (CC0: Public Domain)
- **Monitoring Period**: May 15, 2020 – June 17, 2020 (34 consecutive days, 15-minute intervals)

### Raw Files Description
| File Name | Rows | Columns | Description |
| :--- | :--- | :--- | :--- |
| `Plant_1_Generation_Data.csv` | 68,778 | 7 | Telemetry from 22 central inverters at Plant 1 |
| `Plant_1_Weather_Sensor_Data.csv` | 3,182 | 6 | Ambient temp, module temp, and plane-of-array irradiance |
| `Plant_2_Generation_Data.csv` | 67,698 | 7 | Telemetry from 22 central inverters at Plant 2 |
| `Plant_2_Weather_Sensor_Data.csv` | 3,259 | 6 | Weather station telemetry for Plant 2 |

### Dataset Setup Instructions
To reproduce the full pipeline locally:
1. Download the raw dataset from [Kaggle](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data).
2. Unzip and place the four raw CSV files directly into `data/raw/`:
   ```text
   data/raw/Plant_1_Generation_Data.csv
   data/raw/Plant_1_Weather_Sensor_Data.csv
   data/raw/Plant_2_Generation_Data.csv
   data/raw/Plant_2_Weather_Sensor_Data.csv
   ```
3. A 100-row sample dataset is included in `data/sample/sample_featured_data.csv` for immediate testing without downloading the full data.

---

## 5. Technologies Used
- **Programming Language**: Python 3.12+
- **Data Manipulation & Mathematics**: Pandas 3.1, NumPy 2.5, SciPy 1.18
- **Machine Learning & Serialization**: Scikit-Learn 1.9, Joblib 1.6
- **Data Visualization & Plotting**: Plotly 7.2, Matplotlib 3.11, Seaborn 0.13
- **Frontend Dashboard**: Streamlit 1.67
- **RESTful API Service**: FastAPI 0.165, Pydantic 2.14, Uvicorn
- **Testing & Quality Assurance**: Pytest 9.2, Unittest, Psutil
- **Version Control**: Git, GitHub

---

## 6. Machine Learning Models & Physical Constraints

### Implemented Algorithms
1. **Random Forest Regressor (Production Champion)**:
   - Hyperparameters: `n_estimators=100`, `max_depth=16`, `min_samples_split=6`, `min_samples_leaf=3`, `max_features=0.8`, `random_state=42`.
   - Captures non-linear thermal degradation, cloud scattering, and diurnal interactions.
2. **Linear Regression (Baseline)**: Standard ordinary least squares regression with scaled inputs.
3. **Ridge Regression (L2 Regularized)**: Penalized regression to inspect multicollinearity stability ($\alpha=100.0$).
4. **Dummy Regressor (Naive Baseline)**: Mean strategy baseline for statistical benchmarking.

### The 12 Predictive Input Features
1. `IRRADIATION`: Plane-of-array solar photon flux ($\text{kW/m}^2$)
2. `EFFECTIVE_IRRADIANCE`: Temperature-derated optical irradiance ($\text{kW/m}^2$)
3. `MODULE_TEMPERATURE`: PV panel back-surface temperature ($^\circ\text{C}$)
4. `AMBIENT_TEMPERATURE`: Weather station air temperature ($^\circ\text{C}$)
5. `TEMP_DIFF`: Thermal gradient $\Delta T = T_{\text{mod}} - T_{\text{amb}}$ ($^\circ\text{C}$)
6. `IRR_X_MOD_TEMP`: Physical interaction term capturing panel surface heat loss
7. `TIME_DECIMAL`: Continuous solar decimal hour ($[0.0\text{--}23.75]$)
8. `HOUR_SIN`: Cyclic sine component of diurnal solar cycle
9. `HOUR_COS`: Cyclic cosine component of diurnal solar cycle
10. `IS_DAYLIGHT`: Astronomical daylight flag ($1=\text{Day}$, $0=\text{Night}$)
11. `IS_PLANT_2`: Binary facility identifier ($0=\text{Plant 1}$, $1=\text{Plant 2}$)
12. `DAY_OF_YEAR`: Julian day index ($[136\text{--}169]$)

### Physical Safety & Conservation Constraints
Inference outputs strictly obey physical solar laws:
- **Non-Negativity**: $P_{\text{DC}} \ge 0.0\text{ kW}$, $P_{\text{AC}} \ge 0.0\text{ kW}$.
- **Night-Time Zero Clamping**: If $\text{Irradiation} = 0.0\text{ kW/m}^2 \implies P_{\text{DC}} = 0.0\text{ kW}$ and $P_{\text{AC}} = 0.0\text{ kW}$.
- **Inverter Conservation Limit**: $P_{\text{AC}} \le P_{\text{DC}}$ (inverters cannot generate energy out of nothing).

---

## 7. Model Performance & Evaluation
Models were evaluated on an untouched, prospective 7-day test period (June 11–17, 2020; 29,524 samples) with **zero temporal data leakage**:

| Model | Target | MAE (kW) | MSE (kW²) | RMSE (kW) | $R^2$ Score | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **DC Power** | **40.56** | **13,894.82** | **117.88** | **0.8736** | **Champion** |
| **Random Forest** | **AC Power** | **39.12** | **13,123.30** | **114.56** | **0.8752** | **Champion** |
| Linear Regression | DC Power | 62.30 | 16,478.66 | 128.37 | 0.8501 | Baseline |
| Linear Regression | AC Power | 60.88 | 15,738.98 | 125.46 | 0.8503 | Baseline |
| Ridge Regression | DC Power | 62.86 | 16,520.78 | 128.53 | 0.8497 | Baseline |
| Ridge Regression | AC Power | 61.44 | 15,779.97 | 125.62 | 0.8499 | Baseline |
| Dummy Regressor | DC Power | 295.00 | 112,556.42 | 335.49 | -0.0242 | Naive Baseline |
| Dummy Regressor | AC Power | 288.70 | 107,647.82 | 328.10 | -0.0240 | Naive Baseline |

*Key Result*: The Random Forest champion model reduced Mean Absolute Error by **$35.7\%$** compared to linear models while explaining **$87.52\%$** of the prospective variance in power dispatch.

---

## 8. Project Folder Structure
```text
solar_power_generation/
├── backend/
│   ├── analysis/               # Univariate, bivariate, multivariate, & time series modules
│   ├── data_processing/        # Cleaning, merging, validation, data loader & dashboard service
│   ├── feature_engineering/    # Time features, thermodynamic features, & scaling strategies
│   ├── models/                 # Model utils, training scripts, & prediction inference engine
│   ├── statistics/             # Hypothesis testing & correlation analysis
│   ├── api.py                  # FastAPI REST endpoints
│   └── config.py               # Centralized dynamic configuration & logger
├── data/
│   ├── raw/                    # Raw Kaggle CSV files (.gitkeep tracked)
│   ├── processed/              # Engineered datasets & summary metrics (.csv)
│   └── sample/                 # 100-row lightweight sample dataset
├── docs/
│   ├── figures/                # High-resolution phase visualization artifacts
│   └── phase*_report.md        # Comprehensive milestone reports (Phases 2-14)
├── frontend/
│   ├── app.py                  # Main Executive Dashboard entry point
│   ├── components/             # Reusable Plotly chart factory (charts.py)
│   └── pages/                  # Multi-page interactive application
│       ├── 1_Plant_Comparison.py
│       ├── 2_Weather_Monitoring.py
│       ├── 3_Power_Prediction.py
│       ├── 4_Model_Performance.py
│       └── 5_Project_Information.py
├── notebooks/                  # 9 step-by-step Jupyter notebooks (02 to 10)
├── saved_models/               # Serialized models (.pkl) & model_metadata.json
├── tests/                      # Automated unit, integration, edge-case, & QA test suites
├── .gitignore                  # Professional Git exclusion rules
├── requirements.txt            # Production dependencies
└── README.md                   # Complete system documentation
```

---

## 9. Installation & Setup

### Prerequisites
- Python 3.12 installed on your operating system.
- Git installed.

### 1. Clone the Repository
```bash
git clone https://github.com/Bonthiralla-surendra/solar-power-generation.git
cd solar-power-generation
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 10. How to Run the Application

### Option A: Launch Interactive Streamlit Dashboard (Primary)
```bash
streamlit run frontend/app.py
```
Open your web browser at `http://localhost:8501`.

### Option B: Launch FastAPI REST Microservice
```bash
uvicorn backend.api:app --reload --port 8000
```
- Interactive Swagger API Documentation: `http://localhost:8000/docs`
- Redoc Alternative API Documentation: `http://localhost:8000/redoc`

---

## 11. Dashboard Architecture & Features
The interactive dashboard is organized into 6 specialized views:
1. **Executive Dashboard (`app.py`)**: Real-time facility KPIs, total energy dispatched ($9,376.02\text{ MWh}$), overall conversion efficiency ($97.80\%$), active inverter status, and diurnal power curves.
2. **Plant Comparison (`pages/1_Plant_Comparison.py`)**: Multi-plant benchmarks, energy yield differentials, inverter distribution box plots, and fleet ranking tables.
3. **Weather Monitoring (`pages/2_Weather_Monitoring.py`)**: Ambient vs module temperature dynamics, plane-of-array irradiance trends, and thermal gradient heat maps.
4. **Power Prediction (`pages/3_Power_Prediction.py`)**: Interactive prediction lab with real-time sliders for irradiance, temperatures, and solar hour with physical non-negativity and night zero-clamping.
5. **Model Performance (`pages/4_Model_Performance.py`)**: Comparative performance metrics, residual error distributions, and regression scatter plots.
6. **Project Information (`pages/5_Project_Information.py`)**: Comprehensive documentation covering engineering insights, mathematical equations, and architectural design.

---

## 12. Automated Testing & Quality Assurance
The codebase includes comprehensive automated test coverage executed via **pytest**:
```bash
pytest -v
```
- **Total Test Cases**: **67**
- **Passing Rate**: **100% (67 passed, 0 failed, 0 errors)**
- **Test Modules Covered**:
  - `tests/test_data_loading.py`: Dataset loading, schema validation, and plant filtering.
  - `tests/test_preprocessing.py`: Feature engineering, time extraction, and data leakage checks.
  - `tests/test_prediction.py`: Prediction engine, model loading, and physical bounds.
  - `tests/test_backend.py`: Service caching, multi-criteria filtering, and API endpoints.
  - `tests/test_integration.py`: End-to-end full stack workflows.
  - `tests/test_frontend_pages.py`: Streamlit `AppTest` execution across all 6 pages.
  - `tests/test_edge_cases.py`: 10 stress scenarios (empty data, corrupted inputs, 10,000-row batch).
  - `tests/test_security_and_reliability.py`: Secrets scanning, PII protection, and path portability.

---

## 13. Project Limitations
1. **Temporal Horizon**: The dataset covers 34 consecutive days (May 15 – June 17, 2020), capturing early summer dynamics but omitting winter solar declination and monsoon season variations.
2. **Unmeasured Atmospheric Factors**: Parameters such as relative humidity, wind velocity (which actively cools panels), and barometric pressure were not recorded by the station pyranometers.
3. **Hardware Provenance**: The dataset does not specify panel tilt angle or inverter MPPT tracker configurations.

---

## 14. Future Scope
1. **Deep Learning Forecasting**: Train temporal Transformer or LSTM networks for multi-step lookahead generation forecasting (1 hour to 24 hours ahead).
2. **Automated Soiling & Fault Alerting**: Implement an automated anomaly detection service that triggers maintenance tickets when an inverter drops below $80\%$ of its expected performance ratio for $>3$ consecutive hours.
3. **Live SCADA Ingestion**: Connect real-time MQTT / Modbus telemetry streams into the FastAPI inference pipeline.

---

## 15. Author & Academic Attribution
- **Author**: Bonthiralla Surendra (`Bonthiralla-surendra`)
- **Project**: Solar Power Generation — End-to-End Data Science & Machine Learning System
- **Academic Purpose**: Individual Final Year Data Science Project
