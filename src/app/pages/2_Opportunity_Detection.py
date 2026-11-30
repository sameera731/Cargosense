"""
Page 2: Opportunity Detection
Practical workflow for uploading candidate shipment opportunities,
running multi-model inference, and exporting prioritization results.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import pandas as pd

from src.app.services.csv_validator import validate_input_dataframe, REQUIRED_BASE_COLS
from src.app.services.predictor import run_predictions

st.set_page_config(page_title="CargoSense — Opportunity Detection", layout="wide")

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

st.title("Opportunity Detection")

# Setup layout columns
left_col, right_col = st.columns([1, 2], gap="large")

with left_col:
    st.subheader("Input Data")
    
    # Template download helper
    template_path = REPO_ROOT / "sample_data" / "input.csv"
    if not template_path.exists():
        template_path = REPO_ROOT / "sample_data" / "input_template.csv"
    if template_path.exists():
        with open(template_path, "rb") as f:
            template_bytes = f.read()
        st.download_button(
            label="Download Input CSV (input.csv)",
            data=template_bytes,
            file_name="input.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader(
        "Upload Candidate Opportunities CSV",
        type=["csv"],
        help=f"Must include required baseline features.",
    )

    use_sample = False
    if uploaded_file is None:
        st.caption("Or load the built-in test sample to test the pipeline:")
        if st.button("Load Sample Dataset"):
            use_sample = True

    st.subheader("Configuration")
    feature_config = st.selectbox(
        "Feature Set",
        options=["Custom Features (18 Features)", "Baseline Features (14 Features)"],
        index=0,
    )
    cfg_key = "custom" if "Custom" in feature_config else "baseline"

    model_options = {
        "Random Forest": "random_forest",
        "XGBoost": "xgboost",
        "AdaBoost": "adaboost",
        "Gaussian Naive Bayes": "naive_bayes",
    }
    selected_model_labels = st.multiselect(
        "Active Models",
        options=list(model_options.keys()),
        default=list(model_options.keys()),
    )
    selected_models = [model_options[lbl] for lbl in selected_model_labels]

df_to_process = None

if uploaded_file is not None:
    try:
        df_to_process = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
elif use_sample and template_path.exists():
    df_to_process = pd.read_csv(template_path)

with right_col:
    if df_to_process is not None:
        is_valid, errors, warnings = validate_input_dataframe(df_to_process)
        
        st.subheader("Validation Status")
        if not is_valid:
            st.error("Validation Failed")
            for err in errors:
                st.write(f"- {err}")
        else:
            st.success(f"Data validated: {len(df_to_process)} records loaded.")
            if warnings:
                with st.expander("Warnings"):
                    for w in warnings:
                        st.write(f"- {w}")

            with st.expander("Preview Input Records", expanded=False):
                st.dataframe(df_to_process.head(5), use_container_width=True)

            if len(selected_models) == 0:
                st.warning("Please select at least one active model.")
            else:
                if st.button("Run Opportunity Detection", type="primary"):
                    with st.spinner("Processing candidate opportunities..."):
                        try:
                            results_df = run_predictions(
                                df_to_process,
                                feature_config=cfg_key,
                                active_models=selected_models,
                            )
                            st.session_state["opp_results"] = results_df
                            st.success("Analysis complete.")
                        except Exception as e:
                            st.error(f"Prediction failed: {e}")
    else:
        st.info("Upload a CSV file or load the sample dataset to begin opportunity detection.")

# Results section
if "opp_results" in st.session_state:
    res = st.session_state["opp_results"]
    
    st.markdown("---")
    st.subheader("Opportunity Analysis Results")
    
    total = len(res)
    high_prio = int((res["opportunity_priority"] == "High").sum())
    consensus = int((res["positive_model_count"] == len(selected_models)).sum())
    phys_fit = int(res["physical_ftl_eligible"].sum())
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Analyzed</div>
            <div class="metric-value">{total}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">High Priority</div>
            <div class="metric-value">{high_prio}</div>
            <div class="metric-sub">{high_prio/total*100:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Consensus</div>
            <div class="metric-value">{consensus}</div>
            <div class="metric-sub">{consensus/total*100:.1f}% agreement</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Physical FTL Fit</div>
            <div class="metric-value">{phys_fit}</div>
            <div class="metric-sub">{phys_fit/total*100:.1f}% capacity fit</div>
        </div>
        """, unsafe_allow_html=True)

    # Filter controls
    f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
    with f_col1:
        prio_filter = st.multiselect(
            "Filter Priority",
            options=["High", "Medium", "Low", "Unlikely"],
            default=["High", "Medium", "Low", "Unlikely"],
        )
    with f_col2:
        agree_options = list(res["model_agreement"].unique())
        agree_filter = st.multiselect(
            "Filter Agreement",
            options=agree_options,
            default=agree_options,
        )

    filtered = res[
        res["opportunity_priority"].isin(prio_filter) &
        res["model_agreement"].isin(agree_filter)
    ]

    # Select columns to display
    prob_cols = [c for c in ["rf_prob", "xgb_prob", "ada_prob", "nb_prob"] if c in res.columns]
    pred_cols = [c for c in ["rf_pred", "xgb_pred", "ada_pred", "nb_pred"] if c in res.columns]
    
    display_cols = [
        "opportunity_id",
        "shipment_id",
        "opportunity_priority",
        "model_agreement",
        "physical_ftl_eligible",
        "projected_weight_util_pct",
        "projected_volume_util_pct",
    ] + prob_cols

    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    csv_out = res.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Predictions (cargosense_predictions.csv)",
        data=csv_out,
        file_name="cargosense_predictions.csv",
        mime="text/csv",
    )
