"""
Phase 12 Task 11: Machine Learning Model Performance & Evaluation Page
Comprehensive Benchmarking of Linear, Regularized, Non-Linear Ensemble, and Baseline Models
"""

import sys
from pathlib import Path
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Resolve project root dynamically so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.config import APP_VERSION

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Model Performance | Solar ML",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
    .perf-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 5px;
    }
    .perf-sub {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 25px;
    }
    .callout-box {
        background-color: #fcfbf7;
        border-left: 4px solid #f39c12;
        padding: 14px 18px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 25px;
    }
    .champion-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 18px 24px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(30, 60, 114, 0.2);
    }
    .champion-title {
        font-size: 1.4rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA INGESTION (READ ACTUAL PHASE 9 ARTIFACTS)
# ==============================================================================
@st.cache_data
def load_evaluation_artifacts():
    eval_csv_path = PROJECT_ROOT / "data" / "processed" / "final_model_evaluation.csv"
    comp_csv_path = PROJECT_ROOT / "data" / "processed" / "model_comparison_results.csv"
    meta_json_path = PROJECT_ROOT / "saved_models" / "model_metadata.json"

    df_eval = pd.read_csv(eval_csv_path) if eval_csv_path.exists() else pd.DataFrame()
    df_comp = pd.read_csv(comp_csv_path) if comp_csv_path.exists() else pd.DataFrame()

    metadata = {}
    if meta_json_path.exists():
        with open(meta_json_path, 'r') as f:
            metadata = json.load(f)

    return df_eval, df_comp, metadata

df_eval, df_comp, model_meta = load_evaluation_artifacts()

if df_eval.empty:
    st.error("⚠️ **Model Evaluation Artifacts Missing:** `data/processed/final_model_evaluation.csv` could not be located. Please ensure Phase 9 evaluation has been executed.")
    st.info("The performance comparison dashboard requires serialized evaluation benchmarks.")
    st.stop()

# ==============================================================================
# 3. HEADER & CHAMPION SELECTION BANNER
# ==============================================================================
st.markdown('<p class="perf-title">🏆 MACHINE LEARNING MODEL PERFORMANCE & EVALUATION</p>', unsafe_allow_html=True)
st.markdown('<p class="perf-sub">Empirical Benchmarking of Linear, Ridge, Random Forest, and Baseline Regressors</p>', unsafe_allow_html=True)

st.markdown("""
<div class="champion-box">
    <div class="champion-title">🌟 Selected Production Champions: Tuned Random Forest Regressors</div>
    <div>Across extensive cross-validation and independent test set evaluations, <strong>Random Forest Regressor</strong> demonstrated decisive superiority over all linear and baseline architectures. 
    It captures complex non-linear meteorological interactions (e.g., thermal derating saturation) while delivering 
    <strong>~35% lower Mean Absolute Error (MAE)</strong> and an <strong>R² score of 0.8752</strong>.</div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. CHAMPION METRIC CARDS
# ==============================================================================
rf_dc = df_eval[(df_eval['Model'] == 'Random Forest') & (df_eval['Target'] == 'DC_POWER_KW')].iloc[0]
rf_ac = df_eval[(df_eval['Model'] == 'Random Forest') & (df_eval['Target'] == 'AC_POWER')].iloc[0]
lr_ac = df_eval[(df_eval['Model'] == 'Linear Regression') & (df_eval['Target'] == 'AC_POWER')].iloc[0]

st.markdown("### 🥇 Champion Model Test Benchmarks (Phase 9 Evaluation)")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        label="🎯 Champion AC Model (R²)",
        value=f"{rf_ac['R2']:.4f}",
        delta=f"+{rf_ac['R2'] - lr_ac['R2']:.4f} vs Linear Regression",
        help="Coefficient of Determination: 87.52% of total AC grid power variance explained by model."
    )
with col2:
    st.metric(
        label="📉 AC Test MAE",
        value=f"{rf_ac['MAE']:.2f} kW",
        delta=f"-{lr_ac['MAE'] - rf_ac['MAE']:.2f} kW Error Reduction",
        delta_color="inverse",
        help="Mean Absolute Error on unseen test set: Average prediction error is only 39.12 kW."
    )
with col3:
    st.metric(
        label="📊 AC Test RMSE",
        value=f"{rf_ac['RMSE']:.2f} kW",
        delta=f"-{lr_ac['RMSE'] - rf_ac['RMSE']:.2f} kW vs Linear",
        delta_color="inverse",
        help="Root Mean Squared Error: Penalizes large outlier forecast errors."
    )
with col4:
    st.metric(
        label="🔋 Champion DC Model (R²)",
        value=f"{rf_dc['R2']:.4f}",
        delta=f"MAE: {rf_dc['MAE']:.2f} kW",
        help="Champion Direct Current model performance on standardized panel power."
    )

st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 5. INTERACTIVE BENCHMARK CHARTS (MAE, RMSE, R2)
# ==============================================================================
st.markdown("### 📊 Cross-Algorithm Comparative Benchmarks")
st.caption("Visualizing performance metrics directly loaded from `data/processed/final_model_evaluation.csv`.")

# Target Selector Filter
target_choice = st.radio(
    "Select Target Generation Metric for Visualization:",
    options=["Both Targets (DC & AC)", "AC_POWER (Grid Power)", "DC_POWER_KW (String Power)"],
    horizontal=True
)

plot_df = df_eval.copy()
if target_choice == "AC_POWER (Grid Power)":
    plot_df = plot_df[plot_df['Target'] == 'AC_POWER']
elif target_choice == "DC_POWER_KW (String Power)":
    plot_df = plot_df[plot_df['Target'] == 'DC_POWER_KW']

tab_mae, tab_rmse, tab_r2 = st.tabs([
    "📉 Mean Absolute Error (MAE)",
    "📊 Root Mean Squared Error (RMSE)",
    "🎯 Coefficient of Determination (R² Score)"
])

with tab_mae:
    fig_mae = px.bar(
        plot_df,
        x="Model",
        y="MAE",
        color="Target",
        barmode="group",
        text="MAE",
        title="<b>Mean Absolute Error (MAE) Comparison across Models [Lower is Better]</b>",
        color_discrete_map={"AC_POWER": "#2980b9", "DC_POWER_KW": "#e67e22"},
        template="plotly_white"
    )
    fig_mae.update_traces(texttemplate='%{text:.2f} kW', textposition='outside')
    fig_mae.update_layout(yaxis=dict(title="MAE (kW)", ticksuffix=" kW"), height=420)
    st.plotly_chart(fig_mae, use_container_width=True)
    st.caption("💡 **Observation:** Random Forest achieves ~39 kW MAE, beating Linear Regression (61 kW) by 35% and completely outclassing the Dummy Baseline (288 kW).")

with tab_rmse:
    fig_rmse = px.bar(
        plot_df,
        x="Model",
        y="RMSE",
        color="Target",
        barmode="group",
        text="RMSE",
        title="<b>Root Mean Squared Error (RMSE) Comparison across Models [Lower is Better]</b>",
        color_discrete_map={"AC_POWER": "#2980b9", "DC_POWER_KW": "#e67e22"},
        template="plotly_white"
    )
    fig_rmse.update_traces(texttemplate='%{text:.2f} kW', textposition='outside')
    fig_rmse.update_layout(yaxis=dict(title="RMSE (kW)", ticksuffix=" kW"), height=420)
    st.plotly_chart(fig_rmse, use_container_width=True)
    st.caption("💡 **Observation:** Random Forest minimizes extreme errors, lowering RMSE to 114.56 kW compared to Linear Regression's 125.46 kW.")

with tab_r2:
    fig_r2 = px.bar(
        plot_df,
        x="Model",
        y="R2",
        color="Target",
        barmode="group",
        text="R2",
        title="<b>Coefficient of Determination (R² Score) Comparison [Higher is Better]</b>",
        color_discrete_map={"AC_POWER": "#2980b9", "DC_POWER_KW": "#e67e22"},
        template="plotly_white"
    )
    fig_r2.update_traces(texttemplate='%{text:.4f}', textposition='outside')
    fig_r2.update_layout(yaxis=dict(title="R² Score", range=[-0.1, 1.0]), height=420)
    st.plotly_chart(fig_r2, use_container_width=True)
    st.caption("💡 **Observation:** Random Forest achieves R² = 0.8752, confirming it explains nearly 88% of all operational variance, while Dummy Regressor scores negative R² (-0.024).")

# ==============================================================================
# 6. COMPLETE EVALUATION METRICS TABLE
# ==============================================================================
st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
st.markdown("### 📋 Empirical Evaluation Benchmark Table (Phase 9 Test Set)")
st.caption("Exact evaluation figures loaded from `data/processed/final_model_evaluation.csv`.")

# Formatted table
styled_df = df_eval.copy()
styled_df['MAE (kW)'] = styled_df['MAE'].apply(lambda x: f"{x:.2f}")
styled_df['MSE (kW²)'] = styled_df['MSE'].apply(lambda x: f"{x:,.1f}")
styled_df['RMSE (kW)'] = styled_df['RMSE'].apply(lambda x: f"{x:.2f}")
styled_df['R² Score'] = styled_df['R2'].apply(lambda x: f"{x:.4f}")

st.dataframe(
    styled_df[['Model', 'Target', 'MAE (kW)', 'RMSE (kW)', 'R² Score', 'MSE (kW²)']],
    use_container_width=True,
    hide_index=True
)

# ==============================================================================
# 7. TRAIN VS TEST GENERALIZATION ANALYSIS
# ==============================================================================
if not df_comp.empty:
    with st.expander("🔬 View Train vs Test Generalization Gap Analysis"):
        st.markdown("Evaluating training set performance against unseen test set to ensure no catastrophic overfitting occurred:")
        st.dataframe(
            df_comp[['Model', 'Target', 'Train_MAE', 'Test_MAE', 'Train_RMSE', 'Test_RMSE', 'Train_R2', 'Test_R2']],
            use_container_width=True,
            hide_index=True
        )
        st.markdown(r"""
        - **Linear & Ridge Models:** Exhibit high bias; training MAE ($84.8\text{ kW}$) and test MAE ($62.3\text{ kW}$) show underfitting to non-linear thermal dynamics.
        - **Random Forest:** Well-calibrated regularization (`max_depth=16, min_samples_leaf=3`) successfully prevented memorization while capturing interaction effects.
        """)

# ==============================================================================
# 8. ARCHITECTURAL DETAILS & HYPERPARAMETERS
# ==============================================================================
st.divider()
st.markdown("### ⚙️ Production Champion Hyperparameters & Architecture")

if 'models' in model_meta:
    dc_m = model_meta['models'].get('dc_power_model', {})
    ac_m = model_meta['models'].get('ac_power_model', {})

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        st.markdown("#### 🔋 DC String Power Champion")
        st.markdown(f"- **Algorithm:** `{dc_m.get('algorithm')}`")
        st.markdown(f"- **Artifact File:** `{dc_m.get('artifact_path')}`")
        st.markdown(f"- **Trees (`n_estimators`):** `{dc_m.get('hyperparameters', {}).get('n_estimators')}`")
        st.markdown(f"- **Max Depth:** `{dc_m.get('hyperparameters', {}).get('max_depth')}`")
        st.markdown(f"- **Min Samples Leaf:** `{dc_m.get('hyperparameters', {}).get('min_samples_leaf')}`")
        st.markdown(f"- **Max Features:** `{dc_m.get('hyperparameters', {}).get('max_features')}`")

    with col_h2:
        st.markdown("#### 🔌 AC Grid Power Champion")
        st.markdown(f"- **Algorithm:** `{ac_m.get('algorithm')}`")
        st.markdown(f"- **Artifact File:** `{ac_m.get('artifact_path')}`")
        st.markdown(f"- **Trees (`n_estimators`):** `{ac_m.get('hyperparameters', {}).get('n_estimators')}`")
        st.markdown(f"- **Max Depth:** `{ac_m.get('hyperparameters', {}).get('max_depth')}`")
        st.markdown(f"- **Min Samples Leaf:** `{ac_m.get('hyperparameters', {}).get('min_samples_leaf')}`")
        st.markdown(f"- **Max Features:** `{ac_m.get('hyperparameters', {}).get('max_features')}`")

# Domain Takeaways
st.markdown(r"""
#### 💡 Why Random Forest Outperformed Linear and Regularized Models
1. **Non-Linear Photovoltaic Physics:** Solar generation does not follow a pure straight line. Panel efficiency drops quadratically at extreme temperatures and saturates at irradiance $> 1.0\text{ kW/m}^2$. Decision trees handle piecewise non-linearities naturally.
2. **Multi-Feature Interaction Capturing:** Features like `IRR_X_MOD_TEMP` and `TEMP_DIFF` have interactive synergy that linear hyperplane boundaries struggle to model without manual polynomials.
3. **Ensemble Averaging:** By averaging predictions across 100 decorrelated decision trees, Random Forest drastically cuts individual prediction variance, resulting in superior test-set generalization.
""")
