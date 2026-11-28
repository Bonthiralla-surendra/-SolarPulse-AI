"""
Phase 12 Task 12: Project Information & Engineering Architecture Page
Project Overview, Problem Statement, Objectives, Dataset Schema, Tech Stack, and Limitations
"""

import sys
from pathlib import Path
import streamlit as st

# Resolve project root dynamically so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import APP_VERSION

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Project Information | Solar ML",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .info-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 5px;
    }
    .info-sub {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 25px;
    }
    .project-header-box {
        background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
        color: white;
        padding: 22px 28px;
        border-radius: 12px;
        margin-bottom: 30px;
        box-shadow: 0 4px 12px rgba(44, 62, 80, 0.2);
    }
    .card-box {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 20px 24px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .section-title {
        color: #2c3e50;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 15px;
    }
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 15px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .badge-tech { background-color: #e8f4fd; color: #1976d2; }
    .badge-algo { background-color: #fef9e7; color: #d35400; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. HEADER
# ==============================================================================
st.markdown('<p class="info-title">📖 PROJECT INFORMATION & ARCHITECTURE</p>', unsafe_allow_html=True)
st.markdown('<p class="info-sub">Comprehensive Documentation of the Solar Power Generation ML & Monitoring System</p>', unsafe_allow_html=True)

st.markdown(f"""
<div class="project-header-box">
    <h2 style="margin: 0; font-size: 1.6rem; color: #f1c40f;">☀️ SOLAR POWER GENERATION SYSTEM</h2>
    <p style="margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.95;">
        An End-to-End Data Science, Meteorological Analysis, Machine Learning Forecasting, and Interactive Telemetry Monitoring Platform
    </p>
    <div style="margin-top: 12px;">
        <span style="background: rgba(255,255,255,0.2); padding: 3px 10px; border-radius: 12px; font-size: 0.85rem;">Version: {APP_VERSION}</span>
        <span style="background: rgba(255,255,255,0.2); padding: 3px 10px; border-radius: 12px; font-size: 0.85rem; margin-left: 8px;">Architecture: Decoupled FastAPI Backend + Streamlit UI</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. TABBED PRESENTATION OF ALL 9 PROJECT DIMENSIONS
# ==============================================================================
tab_overview, tab_data_tech, tab_workflow, tab_limits = st.tabs([
    "🎯 Problem & Objectives",
    "💾 Dataset & Technologies",
    "🔄 12-Phase Project Workflow",
    "⚠️ Limitations & Future Scope"
])

# ------------------------------------------------------------------------------
# TAB 1: PROBLEM STATEMENT & OBJECTIVES
# ------------------------------------------------------------------------------
with tab_overview:
    col_prob, col_obj = st.columns(2)

    with col_prob:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">🛑 Problem Statement</h3>
            <p>
                Solar photovoltaic power generation is inherently volatile and weather-dependent. Grid operators face 
                severe challenges balancing supply and demand due to stochastic atmospheric conditions:
            </p>
            <ul>
                <li><strong>Rapid Solar Fluctuations:</strong> Sudden changes in solar irradiance cause abrupt output spikes and drops.</li>
                <li><strong>Thermal Degradation (Derating):</strong> High ambient heat elevates silicon panel temperatures up to 65°C, causing voltage collapse and losing up to 14% efficiency.</li>
                <li><strong>Unnoticed Equipment Faults:</strong> Inverter failures, string disconnects, and dust soiling often go undetected for weeks without predictive benchmarks.</li>
                <li><strong>Grid Integration Hurdles:</strong> Utility power transmission requires accurate next-hour and real-time generation forecasts to schedule reserve spinning capacity.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_obj:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">🎯 Project Objectives</h3>
            <p>
                This project establishes an enterprise-grade predictive and analytical telemetry solution:
            </p>
            <ul>
                <li><strong>Harmonize Multimodal Telemetry:</strong> Ingest and merge 15-minute inverter generation telemetry with meteorological sensor streams across two commercial solar facilities.</li>
                <li><strong>Resolve Domain Inconsistencies:</strong> Correct physical discrepancies (standardizing Plant 1 DC power from deci-kW to true kW).</li>
                <li><strong>Engineer Domain Features:</strong> Extract physical features including thermal gradients (ΔT), effective irradiance with thermal derating, and harmonic diurnal cycles.</li>
                <li><strong>Train & Benchmark ML Algorithms:</strong> Train Multiple Linear Regression, Ridge Regression, and Tuned Random Forest Regressors against heuristic baselines.</li>
                <li><strong>Deploy Production Service & Dashboard:</strong> Package champion models into clean REST endpoints and an interactive Streamlit monitoring dashboard.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2: DATASET SCHEMA & TECHNOLOGIES
# ------------------------------------------------------------------------------
with tab_data_tech:
    col_data, col_tech = st.columns(2)

    with col_data:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">📊 Dataset Information</h3>
            <p><strong>Source:</strong> Utility Grid Solar Telemetry & Meteorological Sensor Archive (India).</p>
            <ul>
                <li><strong>Monitoring Period:</strong> May 15, 2020 – June 17, 2020 (34 consecutive days).</li>
                <li><strong>Sampling Resolution:</strong> Continuous 15-minute telemetry intervals.</li>
                <li><strong>Observation Volume:</strong> 136,476 total generation records (68,778 in Plant 1; 67,698 in Plant 2).</li>
                <li><strong>Equipment Fleet:</strong> 44 central inverters (22 units per facility).</li>
                <li><strong>Sensor Telemetry Fields:</strong>
                    <ul>
                        <li><code>DATE_TIME</code>: High-resolution timestamp</li>
                        <li><code>PLANT_ID</code>: Facility ID (4135001 or 4136001)</li>
                        <li><code>SOURCE_KEY</code>: Unique 16-character inverter identifier</li>
                        <li><code>DC_POWER</code>: Direct Current generated by panel strings (kW)</li>
                        <li><code>AC_POWER</code>: Alternating Current dispatched to grid (kW)</li>
                        <li><code>DAILY_YIELD</code>: Cumulative daily generation counter (kWh)</li>
                        <li><code>TOTAL_YIELD</code>: Lifetime inverter generation counter (kWh)</li>
                        <li><code>IRRADIATION</code>: Plane-of-array solar flux (kW/m²)</li>
                        <li><code>AMBIENT_TEMPERATURE</code>: Meteorological shade air temperature (°C)</li>
                        <li><code>MODULE_TEMPERATURE</code>: Back-of-panel silicon temperature (°C)</li>
                    </ul>
                </li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_tech:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">🛠️ Technologies & Machine Learning Stack</h3>
            <p><strong>Core Languages & Web Frameworks:</strong></p>
            <div>
                <span class="badge badge-tech">Python 3.12</span>
                <span class="badge badge-tech">Streamlit 1.40+</span>
                <span class="badge badge-tech">FastAPI</span>
                <span class="badge badge-tech">Pydantic v2</span>
                <span class="badge badge-tech">Uvicorn</span>
            </div>
            <p style="margin-top: 12px;"><strong>Data Science & Analytics:</strong></p>
            <div>
                <span class="badge badge-tech">Pandas 2.2+</span>
                <span class="badge badge-tech">NumPy 2.0+</span>
                <span class="badge badge-tech">Scipy</span>
                <span class="badge badge-tech">Joblib</span>
            </div>
            <p style="margin-top: 12px;"><strong>Visualization Engines:</strong></p>
            <div>
                <span class="badge badge-tech">Plotly Express & Graph Objects</span>
                <span class="badge badge-tech">Matplotlib</span>
                <span class="badge badge-tech">Seaborn</span>
            </div>
            <p style="margin-top: 12px;"><strong>Machine Learning Algorithms Evaluated:</strong></p>
            <div>
                <span class="badge badge-algo">Dummy Regressor (Mean Baseline)</span>
                <span class="badge badge-algo">Multiple Linear Regression (OLS)</span>
                <span class="badge badge-algo">Ridge Regression (L2 Penalty)</span>
                <span class="badge badge-algo">Random Forest Regressor (100 Trees - Champion)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 3: PROJECT WORKFLOW (12 PHASES)
# ------------------------------------------------------------------------------
with tab_workflow:
    st.markdown("""
    <div class="card-box">
        <h3 class="section-title">🔄 End-to-End 12-Phase Engineering Roadmap</h3>
        <p>The project adhered strictly to professional data engineering and MLOps lifecycle best practices:</p>
        <ol>
            <li><strong>Phase 1: Project Framing & Data Inspection</strong> — Validated schemas, timestamp alignments, and inverter counts across both facilities.</li>
            <li><strong>Phase 2: Data Cleaning & Preprocessing</strong> — Discovered and fixed Plant 1 DC power scaling (deci-kW factor of 10) to harmonize physical inverter efficiency (~97.8%).</li>
            <li><strong>Phase 3: Exploratory Data Analysis (EDA)</strong> — Analyzed diurnal cycles, peak solar windows (11:00-13:00), and generation spreads.</li>
            <li><strong>Phase 4: Weather & Correlation Diagnostics</strong> — Confirmed strong irradiance coupling (r > 0.98) and quantified thermal derating effects.</li>
            <li><strong>Phase 5: Inverter Fleet Health & Soiling Analysis</strong> — Ranked all 44 inverters and identified 3 underperforming units in Plant 2 (operating at <80% performance ratio).</li>
            <li><strong>Phase 6: Feature Engineering Pipeline</strong> — Constructed physical interaction terms (ΔT, Effective Irradiance) and cyclical time harmonics (sin/cos hour).</li>
            <li><strong>Phase 7: Preprocessing Pipeline & Dataset Splitting</strong> — Built scikit-learn ColumnTransformer pipelines with zero data leakage.</li>
            <li><strong>Phase 8: Model Development & Cross-Validation</strong> — Trained and tuned Linear, Ridge, and Random Forest architectures.</li>
            <li><strong>Phase 9: Model Evaluation & Error Analysis</strong> — Benchmarked test metrics (MAE, RMSE, R²), confirming Random Forest as the decisive winner (R² = 0.8752).</li>
            <li><strong>Phase 10: Final Pipeline Packaging & Serialization</strong> — Exported production models (.pkl) with comprehensive JSON metadata and test suites.</li>
            <li><strong>Phase 11: Backend Architecture & REST API</strong> — Built decoupled data loader, dashboard aggregator, and high-performance FastAPI service.</li>
            <li><strong>Phase 12: Frontend Development & Interactive Dashboard</strong> — Implemented enterprise Streamlit monitoring application with Plotly analytics and prediction forms.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 4: LIMITATIONS & FUTURE IMPROVEMENTS
# ------------------------------------------------------------------------------
with tab_limits:
    col_lim, col_fut = st.columns(2)

    with col_lim:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">⚠️ Current Project Limitations</h3>
            <ul>
                <li><strong>Temporal Window Duration:</strong> Dataset spans 34 days during summer (May-June 2020); seasonal monsoon and winter solar angles are not represented.</li>
                <li><strong>Geographic Diversity:</strong> Telemetry originates from two utility sites in India; performance in high-latitude or snow-prone regions requires retraining.</li>
                <li><strong>Tree Model Extrapolation Limits:</strong> Random Forest decision trees cannot extrapolate beyond observed training bounds (irradiance > 1.3 kW/m²).</li>
                <li><strong>No String-Level Current Sensors:</strong> Inverter degradation is identified at the central unit level rather than individual string fuses.</li>
                <li><strong>Unlabeled Soiling Telemetry:</strong> Dust accumulation is inferred statistically from performance ratio dropoffs rather than dedicated soiling stations.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col_fut:
        st.markdown("""
        <div class="card-box">
            <h3 class="section-title">🚀 Future Improvements & Extensions</h3>
            <ul>
                <li><strong>Numerical Weather Prediction (NWP) Integration:</strong> Ingest real-time GFS/ECMWF satellite cloud-motion vectors for 1-to-24 hour ahead generation forecasting.</li>
                <li><strong>Deep Learning Sequence Models:</strong> Implement Temporal Fusion Transformers (TFT) or Bidirectional LSTMs with self-attention for continuous multi-step forecasting.</li>
                <li><strong>Automated Inverter Anomaly Alerting:</strong> Deploy real-time Mahalanobis distance or Isolation Forest anomaly detection to dispatch automated maintenance tickets for underperforming inverters.</li>
                <li><strong>Automated Drone Cleaning Scheduling:</strong> Optimize washing schedules dynamically by trading off clean water costs against reclaimed MWh revenue.</li>
                <li><strong>Battery Storage (BESS) Co-Optimization:</strong> Predict power curtailment and optimize solar-plus-storage arbitrage into the regional power grid.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
