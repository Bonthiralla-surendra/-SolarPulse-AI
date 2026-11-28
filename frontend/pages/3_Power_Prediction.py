"""
Phase 12 Task 10: Machine Learning Power Prediction Interface
Real-Time DC String and AC Grid Power Forecasting via Champion Random Forest Models
"""

import sys
from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Resolve project root dynamically so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import APP_VERSION
from backend.models.prediction_service import PredictionService

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Power Prediction | Solar ML",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 10px rgba(0,0,0,0.08);
        border-color: #f39c12;
    }
    .predict-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 5px;
    }
    .predict-sub {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 25px;
    }
    .callout-box {
        background-color: #fcfbf7;
        border-left: 4px solid #27ae60;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 25px;
    }
    .alert-box {
        background-color: #fdfefe;
        border-left: 4px solid #3498db;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-top: 15px;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. MODEL INITIALIZATION & BACKEND CONNECTION
# ==============================================================================
@st.cache_resource(show_spinner="Initializing trained Machine Learning pipelines...")
def get_prediction_service():
    """Initializes and caches the Phase 10/11 Production Prediction Service."""
    return PredictionService()

try:
    predictor_service = get_prediction_service()
    status_info = predictor_service.get_service_status()
    models_ready = (status_info.get('service_status') == 'OPERATIONAL')
except Exception as e:
    st.error(f"⚠️ **Model Initialization Error:** Could not load machine learning models from disk. Error: {e}")
    st.info("Please verify that `saved_models/final_dc_power_model.pkl` and `saved_models/final_ac_power_model.pkl` are present.")
    models_ready = False
    st.stop()

# ==============================================================================
# 3. HEADER & ARCHITECTURAL CONTEXT
# ==============================================================================
st.markdown('<p class="predict-title">⚡ REAL-TIME MACHINE LEARNING POWER FORECASTING</p>', unsafe_allow_html=True)
st.markdown('<p class="predict-sub">Production Inference Engine: DC String Power & AC Grid Power Predictions</p>', unsafe_allow_html=True)

st.markdown("""
<div class="callout-box">
<strong>Predictive Pipeline Architecture:</strong> 
<code>User Meteorological Inputs</code> → <code>Client-Side Physical Validation</code> → 
<code>12-Feature Engineering Pipeline</code> → <code>Trained Random Forest Champion Models</code> → 
<code>DC & AC Power Forecasts (kW)</code> + <code>Conversion Efficiency Diagnostics</code>.
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. PRESET SCENARIO SELECTOR
# ==============================================================================
st.markdown("### 🎛️ Operational Scenario & Input Parameters")
st.caption("Select a pre-configured operational scenario or adjust physical sliders below.")

preset_choice = st.selectbox(
    "⚡ Select Operational Weather Scenario",
    options=[
        "Custom Parameters",
        "Peak Clear-Sky Midday (Summer High Sun)",
        "Overcast / Cloudy Morning (Low Irradiance)",
        "Hot Afternoon with Thermal Derating (High Module Temp)",
        "Late Evening / Sunset Ramp-Down",
        "Nighttime Standby (Zero Irradiance)"
    ],
    index=0
)

# Preset default values
default_irr = 0.650
default_mod_temp = 48.0
default_amb_temp = 32.0
default_hour = 12.5
default_doy = 150
default_plant = "Plant 1 (ID: 4135001)"

if preset_choice == "Peak Clear-Sky Midday (Summer High Sun)":
    default_irr = 0.950
    default_mod_temp = 58.0
    default_amb_temp = 36.0
    default_hour = 12.0
    default_doy = 160
    default_plant = "Plant 1 (ID: 4135001)"
elif preset_choice == "Overcast / Cloudy Morning (Low Irradiance)":
    default_irr = 0.180
    default_mod_temp = 28.0
    default_amb_temp = 24.0
    default_hour = 9.0
    default_doy = 145
    default_plant = "Plant 1 (ID: 4135001)"
elif preset_choice == "Hot Afternoon with Thermal Derating (High Module Temp)":
    default_irr = 0.780
    default_mod_temp = 64.0
    default_amb_temp = 38.5
    default_hour = 14.0
    default_doy = 155
    default_plant = "Plant 2 (ID: 4136001)"
elif preset_choice == "Late Evening / Sunset Ramp-Down":
    default_irr = 0.040
    default_mod_temp = 31.0
    default_amb_temp = 29.0
    default_hour = 18.0
    default_doy = 150
    default_plant = "Plant 1 (ID: 4135001)"
elif preset_choice == "Nighttime Standby (Zero Irradiance)":
    default_irr = 0.000
    default_mod_temp = 22.0
    default_amb_temp = 23.0
    default_hour = 23.0
    default_doy = 150
    default_plant = "Plant 1 (ID: 4135001)"

# ==============================================================================
# 5. INPUT PARAMETERS FORM
# ==============================================================================
with st.form("power_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ☀️ Solar Radiation & Ambient Weather")
        input_irradiance = st.slider(
            "Plane-of-Array Solar Irradiance (kW/m²)",
            min_value=0.0,
            max_value=1.30,
            value=float(default_irr),
            step=0.01,
            format="%.3f kW/m²",
            help="Measured solar flux from pyranometer sensor. Values above 1.0 kW/m² represent intense direct sunlight."
        )

        input_amb_temp = st.slider(
            "Ambient Air Temperature (°C)",
            min_value=-5.0,
            max_value=50.0,
            value=float(default_amb_temp),
            step=0.5,
            format="%.1f °C",
            help="Atmospheric outdoor shade temperature."
        )

        selected_plant = st.selectbox(
            "Target Solar Facility",
            options=["Plant 1 (ID: 4135001)", "Plant 2 (ID: 4136001)"],
            index=0 if "Plant 1" in default_plant else 1,
            help="Facility identifier encoding geographical location and array characteristics."
        )
        plant_num = 1 if "Plant 1" in selected_plant else 2

    with col2:
        st.markdown("#### 🌡️ Module Surface & Temporal Features")
        input_mod_temp = st.slider(
            "PV Module Surface Temperature (°C)",
            min_value=0.0,
            max_value=75.0,
            value=float(default_mod_temp),
            step=0.5,
            format="%.1f °C",
            help="Back-of-module surface temperature. High temperatures cause thermal derating voltage losses."
        )

        input_hour = st.slider(
            "Time of Day (Diurnal Hour: 00:00 - 23:30)",
            min_value=0.0,
            max_value=23.5,
            value=float(default_hour),
            step=0.5,
            format="%.1f h",
            help="Decimal hour of the day. 12.0 = Noon; 18.5 = 6:30 PM."
        )

        input_doy = st.number_input(
            "Day of the Year (1 - 365)",
            min_value=1,
            max_value=365,
            value=int(default_doy),
            step=1,
            help="Day index (e.g., May 15 = 135; June 15 = 166). Encodes seasonal solar elevation angle."
        )

    # Submit button
    submitted = st.form_submit_button("⚡ Compute Machine Learning Forecast", use_container_width=True)

# ==============================================================================
# 6. VALIDATION & INFERENCE EXECUTION
# ==============================================================================
if submitted and models_ready:
    # 1. Physical Validation Guardrails
    validation_passed = True
    warnings_list = []

    if input_irradiance < 0.0:
        st.error("❌ **Physical Invalidation:** Solar irradiance cannot be negative.")
        validation_passed = False

    if (input_hour < 5.0 or input_hour > 19.5) and input_irradiance > 0.05:
        warnings_list.append("⚠️ **Temporal Anomaly:** Solar irradiance was supplied during nighttime hours (00:00-05:00 or 19:30-24:00). Sunlight cannot physically exist at night.")

    if input_irradiance > 0.4 and input_mod_temp < input_amb_temp:
        warnings_list.append("⚠️ **Thermodynamic Anomaly:** Solar panel temperature is lower than ambient air temperature despite intense solar radiation. In real operations, panels heat up +15°C to +35°C above ambient.")

    # Display advisory warnings if any
    for warn in warnings_list:
        st.warning(warn)

    if validation_passed:
        # Run inference via backend PredictionService
        try:
            with st.spinner("Executing Random Forest multi-tree regression inference..."):
                prediction_res = predictor_service.predict_from_raw_telemetry(
                    irradiation=input_irradiance,
                    module_temp=input_mod_temp,
                    ambient_temp=input_amb_temp,
                    hour=input_hour,
                    day_of_year=input_doy,
                    plant_id=plant_num
                )

            if prediction_res.get('status') == 'ERROR':
                st.error(f"❌ **Prediction Pipeline Error:** {prediction_res.get('error_message', 'Inference failed.')}")
                st.stop()

            pred_dc = prediction_res['predicted_dc_power_kw']
            pred_ac = prediction_res['predicted_ac_power_kw']
            pred_eff = prediction_res['inverter_efficiency_pct']
            derived = prediction_res['derived_features']

            st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
            st.markdown("### 🎯 Machine Learning Prediction Results")
            st.caption(f"Inference generated successfully at `{prediction_res['timestamp'][:19]}`")

            # Prediction Metric Cards
            card_c1, card_c2, card_c3 = st.columns(3)
            with card_c1:
                st.metric(
                    label="🔋 Predicted DC String Power",
                    value=f"{pred_dc:,.1f} kW",
                    delta=f"Solar Input Flux: {input_irradiance:.3f} kW/m²",
                    delta_color="normal",
                    help="Direct Current generated by the solar photovoltaic panel array before inverter conversion."
                )
            with card_c2:
                st.metric(
                    label="🔌 Predicted AC Grid Power",
                    value=f"{pred_ac:,.1f} kW",
                    delta=f"Grid Dispatch Ready",
                    delta_color="normal",
                    help="Alternating Current produced by the central inverter and dispatched into the electrical grid."
                )
            with card_c3:
                eff_status = "Nominal (Healthy)" if pred_eff >= 95.0 else ("Derated / Standby" if pred_eff > 0 else "Offline")
                st.metric(
                    label="⚙️ Implied Inverter Efficiency",
                    value=f"{pred_eff:.2f}%",
                    delta=eff_status,
                    delta_color="normal" if pred_eff >= 95.0 else "off",
                    help="Predicted ratio of AC output to DC input: (AC_Power / DC_Power) * 100."
                )

            # Capacity Utilization Bar
            nominal_capacity = 1400.0  # Max inverter capacity is ~1,400 kW
            capacity_util = min((pred_ac / nominal_capacity) * 100.0, 100.0)

            st.markdown(f"**⚡ Facility Inverter Capacity Utilization:** `{capacity_util:.1f}%` of rated 1,400 kW peak")
            st.progress(float(capacity_util / 100.0))

            # Feature Engineering Transparency Expander
            with st.expander("🔍 View Derived Machine Learning Features (Engineered Inputs)"):
                st.markdown("These 12 mathematical features were derived dynamically by the backend pipeline and fed to the Random Forest model:")
                feat_col1, feat_col2, feat_col3, feat_col4 = st.columns(4)
                feat_col1.metric("Thermal Gradient (ΔT)", f"+{derived.get('TEMP_DIFF', 0.0):.1f} °C")
                feat_col2.metric("Effective Irradiance", f"{derived.get('EFFECTIVE_IRRADIANCE', 0.0):.3f} kW/m²")
                feat_col3.metric("Irr × ModTemp", f"{derived.get('IRR_X_MOD_TEMP', 0.0):.1f}")
                feat_col4.metric("Daylight Flag", "1 (Daylight)" if derived.get('IS_DAYLIGHT', 0) == 1 else "0 (Night)")

        except Exception as err:
            st.error(f"❌ **Prediction Execution Error:** An unexpected error occurred during model prediction: {err}")

# ==============================================================================
# 7. DOMAIN & MODEL TRANSPARENCY NOTICE (TASK 10 REQUIREMENT)
# ==============================================================================
st.divider()
st.markdown("### ℹ️ Operational Transparency & Model Domain Limitations")

st.markdown(r"""
Please review these important engineering principles when interpreting model predictions:

1. **Training Domain Dependency:**
   - The Random Forest regression models were trained on empirical telemetry collected across 34 consecutive days (May 15 – June 17, 2020) at grid-scale solar facilities in India.
   - Predictions are highly accurate within the observed domain: irradiance $0.0\text{--}1.25\text{ kW/m}^2$, ambient temperature $20.0\text{--}40.0^\circ\text{C}$, and module temperature $20.0\text{--}65.0^\circ\text{C}$.
   - Predictions generated outside this physical envelope (extrapolation) are bounded by Random Forest decision trees and should be interpreted with caution.

2. **Feature Lineage & No Retraining in Frontend:**
   - The frontend interface **never retrains models**. It connects strictly to pre-trained, serialised champion pipelines (`final_dc_power_model.pkl` and `final_ac_power_model.pkl`) stored in the `saved_models/` registry.
   - The exact 12 features expected by the scikit-learn models are automatically derived in-memory by the backend `PredictionService`.

3. **Inverter Health Assumption:**
   - Predictions reflect nominal, clean-array inverter operation. If an individual inverter suffers from physical dust soiling, string disconnection, or hardware inverter tripping, actual field generation will be lower than the predicted nominal benchmark.
""")
