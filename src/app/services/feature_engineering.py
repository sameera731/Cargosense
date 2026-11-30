"""
Feature engineering service for CargoSense.
Computes domain physical ratios and bottleneck indicators on the fly.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

def add_custom_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes custom domain features for candidate PTL-to-FTL conversion opportunities.
    Returns a copy of the dataframe with added feature columns.
    """
    df = df.copy()
    
    vol = df["candidate_added_volume_m3"].astype(float)
    wt = df["candidate_added_weight_kg"].astype(float)
    df["cargo_density_kg_m3"] = np.where(vol > 0, wt / vol, 0.0)
    
    rem_wt = df["remaining_capacity_kg"].astype(float)
    df["weight_fill_ratio"] = np.where(rem_wt > 0, wt / rem_wt, 0.0)
    
    rem_vol = df["remaining_capacity_m3"].astype(float)
    df["volume_fill_ratio"] = np.where(rem_vol > 0, vol / rem_vol, 0.0)
    
    qty = df["candidate_total_qty"].astype(float)
    df["avg_unit_weight_kg"] = np.where(qty > 0, wt / qty, 0.0)
    
    v_fill = df["volume_fill_ratio"]
    w_fill = df["weight_fill_ratio"]
    df["capacity_bottleneck_ratio"] = np.where(v_fill > 0, w_fill / v_fill, 0.0)
    
    for col in ["cargo_density_kg_m3", "weight_fill_ratio", "volume_fill_ratio", "avg_unit_weight_kg", "capacity_bottleneck_ratio"]:
        df[col] = df[col].replace([np.inf, -np.inf], 0.0).fillna(0.0)
        
    return df
