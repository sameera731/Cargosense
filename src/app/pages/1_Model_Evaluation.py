"""
Page 1: Model Evaluation
Clean, modern interface for multi-model performance benchmarks.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import pandas as pd

from src.app.services.evaluation_loader import (
    MODELS,
    THRESHOLDS,
    get_split_metrics_table,
    get_cv_metrics_table,
    get_comparison_baseline_vs_custom,
)
from src.app.components.comparison_charts import (
    create_metrics_bar_chart,
    create_cv_stability_chart,
    create_confusion_matrices_chart,
)
from src.app.components.comparison_tables import render_metrics_table

st.set_page_config(page_title="CargoSense — Model Evaluation", layout="wide")

# Custom lightweight CSS for clean, professional layout
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3, h4 {
        color: #0F172A;
        font-weight: 600;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .metric-label {
        font-size: 12px;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-sub {
        font-size: 12px;
        color: #2563EB;
        margin-top: 2px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Model Evaluation")

# Top controls
col_ctrl1, col_ctrl2 = st.columns([1, 3])
with col_ctrl1:
    config_choice = st.selectbox(
        "Feature Configuration",
        options=["Custom Features (18 Features)", "Baseline Features (14 Features)"],
        index=0,
    )
    config = "custom" if "Custom" in config_choice else "baseline"

tab_test, tab_cv, tab_comp, tab_val = st.tabs([
    "Temporal Hold-Out Test (N=327)",
    "Stratified 5-Fold Cross-Validation (N=1,854)",
    "Baseline vs Custom Comparison",
    "Validation Split (N=321)",
])

# ----------------- TAB 1: TEMPORAL HOLD-OUT TEST -----------------
with tab_test:
    test_metrics = get_split_metrics_table("test", config)
    
    # Compact KPI summary cards
    best_pr_row = test_metrics.loc[test_metrics["PR-AUC"].idxmax()]
    best_f1_row = test_metrics.loc[test_metrics["F1 Score"].idxmax()]
    best_rec_row = test_metrics.loc[test_metrics["Recall"].idxmax()]
    best_acc_row = test_metrics.loc[test_metrics["Accuracy"].idxmax()]
    
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Best Test PR-AUC</div>
            <div class="metric-value">{best_pr_row['PR-AUC']:.4f}</div>
            <div class="metric-sub">{best_pr_row['Model']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Best F1 Score</div>
            <div class="metric-value">{best_f1_row['F1 Score']:.4f}</div>
            <div class="metric-sub">{best_f1_row['Model']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Highest Recall</div>
            <div class="metric-value">{best_rec_row['Recall']:.4f}</div>
            <div class="metric-sub">{best_rec_row['Model']}</div>
        </div>
        """, unsafe_allow_html=True)
    with k4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Highest Accuracy</div>
            <div class="metric-value">{best_acc_row['Accuracy']:.4f}</div>
            <div class="metric-sub">{best_acc_row['Model']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Performance Summary")
    render_metrics_table(test_metrics)

    # Confusion Matrices
    st.plotly_chart(create_confusion_matrices_chart("test", config), use_container_width=True)

    # Grouped Bar Chart
    st.plotly_chart(create_metrics_bar_chart(test_metrics, f"Evaluation Metrics by Model ({config_choice})"), use_container_width=True)

# ----------------- TAB 2: CROSS-VALIDATION -----------------
with tab_cv:
    cv_metrics = get_cv_metrics_table(config)
    st.subheader("5-Fold Cross-Validation Summary")
    render_metrics_table(cv_metrics)
    st.plotly_chart(create_cv_stability_chart(cv_metrics), use_container_width=True)

# ----------------- TAB 3: BASELINE VS CUSTOM -----------------
with tab_comp:
    st.subheader("Baseline (14 Features) vs Custom Feature Performance")
    comp_df = get_comparison_baseline_vs_custom("test")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ----------------- TAB 4: VALIDATION SPLIT -----------------
with tab_val:
    val_metrics = get_split_metrics_table("validation", config)
    st.subheader("Validation Split Summary (Threshold Tuning Window)")
    render_metrics_table(val_metrics)

    st.plotly_chart(create_confusion_matrices_chart("validation", config), use_container_width=True)
