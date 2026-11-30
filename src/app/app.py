"""
CargoSense Application Entrypoint
Clean, modern navigation between Model Evaluation and Opportunity Detection.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

st.set_page_config(
    page_title="CargoSense",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Navigation
page_eval = st.Page("pages/1_Model_Evaluation.py", title="Model Evaluation", default=True)
page_opp = st.Page("pages/2_Opportunity_Detection.py", title="Opportunity Detection")

pg = st.navigation([page_eval, page_opp])
pg.run()
