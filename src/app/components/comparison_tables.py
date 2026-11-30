"""
Comparison table components for CargoSense frontend.
Clean, modern, light-theme table presentation.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

def render_metrics_table(df: pd.DataFrame):
    """Renders a clean, structured table without internal columns."""
    display_df = df.copy()
    cols_to_drop = [c for c in display_df.columns if c.startswith("_") or c == "Model_ID"]
    display_df = display_df.drop(columns=cols_to_drop, errors="ignore")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )
