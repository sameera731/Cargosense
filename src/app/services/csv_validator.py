"""
CSV validation service for CargoSense.
Validates candidate CSV input files against required schema and domain constraints.
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import numpy as np

REQUIRED_NUMERIC_COLS = [
    "remaining_capacity_kg",
    "remaining_capacity_m3",
    "candidate_added_weight_kg",
    "candidate_added_volume_m3",
    "projected_weight_util_pct",
    "projected_volume_util_pct",
    "n_candidate_skus",
    "candidate_total_qty",
    "mean_demand_last_7d_route",
    "route_transit_hours",
    "days_into_simulation",
]

REQUIRED_CATEGORICAL_COLS = [
    "truck_type",
    "route_id",
    "day_of_week",
]

REQUIRED_BASE_COLS = REQUIRED_NUMERIC_COLS + REQUIRED_CATEGORICAL_COLS

def validate_input_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """
    Validates uploaded dataframe.
    Returns:
        is_valid: bool
        errors: List of blocking error messages
        warnings: List of non-blocking warning messages
    """
    errors = []
    warnings = []
    
    if df.empty:
        errors.append("Uploaded file contains no data rows.")
        return False, errors, warnings
        
    missing_cols = [c for c in REQUIRED_BASE_COLS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns ({len(missing_cols)}): {', '.join(missing_cols)}")
        return False, errors, warnings
        
    null_counts = df[REQUIRED_BASE_COLS].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        for c, cnt in cols_with_nulls.items():
            errors.append(f"Column '{c}' has {cnt} missing values.")
            
    for col in REQUIRED_NUMERIC_COLS:
        try:
            pd.to_numeric(df[col], errors="raise")
        except Exception:
            errors.append(f"Column '{col}' contains non-numeric entries.")

    is_valid = len(errors) == 0
    return is_valid, errors, warnings
