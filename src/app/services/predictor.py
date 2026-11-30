"""
Prediction service for CargoSense.
Loads trained models and preprocessors, runs multi-model inference, applies saved thresholds,
and computes opportunity agreement and operational priority.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore", category=UserWarning)

# Backwards compatibility patch for SimpleImputer across scikit-learn versions
def _get_fill_dtype(self):
    return self.__dict__.get("_fill_dtype", getattr(self, "_fit_dtype", getattr(getattr(self, "statistics_", None), "dtype", None)))

def _set_fill_dtype(self, val):
    self.__dict__["_fill_dtype"] = val

SimpleImputer._fill_dtype = property(_get_fill_dtype, _set_fill_dtype)

def _patch_estimator(obj):
    """Recursively patches preprocessors and pipelines for version compatibility."""
    if obj is None:
        return
    if hasattr(obj, "transformers_"):
        for item in obj.transformers_:
            if len(item) >= 2:
                _patch_estimator(item[1])
    elif hasattr(obj, "transformers"):
        for item in obj.transformers:
            if len(item) >= 2:
                _patch_estimator(item[1])
    elif hasattr(obj, "steps"):
        for item in obj.steps:
            if len(item) >= 2:
                _patch_estimator(item[1])
    elif hasattr(obj, "named_steps"):
        for step in obj.named_steps.values():
            _patch_estimator(step)
            
    if hasattr(obj, "_fit_dtype"):
        fit_dt = getattr(obj, "_fit_dtype", None)
        try:
            setattr(obj, "_fill_dtype", fit_dt)
        except Exception:
            pass

from src.app.services.feature_engineering import add_custom_features
from src.app.services.evaluation_loader import THRESHOLDS

_MODELS_CACHE = {}

def get_loaded_artifacts():
    """Loads, patches, and caches all 8 models and preprocessors in memory."""
    if _MODELS_CACHE:
        return _MODELS_CACHE
        
    models_dir = REPO_ROOT / "models"
    
    base_prep = joblib.load(models_dir / "phase8_preprocessor.joblib")
    _patch_estimator(base_prep)
    
    rf_base = joblib.load(models_dir / "phase9" / "random_forest" / "baseline" / "model.joblib")
    xgb_base = joblib.load(models_dir / "phase9" / "xgboost" / "baseline" / "model.joblib")
    ada_base = joblib.load(models_dir / "phase9" / "adaboost" / "baseline" / "model.joblib")
    nb_base = joblib.load(models_dir / "phase9" / "naive_bayes" / "baseline" / "model.joblib")
    
    rf_prep = joblib.load(models_dir / "phase9" / "random_forest" / "custom" / "preprocessor.joblib")
    xgb_prep = joblib.load(models_dir / "phase9" / "xgboost" / "custom" / "preprocessor.joblib")
    ada_prep = joblib.load(models_dir / "phase9" / "adaboost" / "custom" / "preprocessor.joblib")
    
    _patch_estimator(rf_prep)
    _patch_estimator(xgb_prep)
    _patch_estimator(ada_prep)
    
    rf_cust = joblib.load(models_dir / "phase9" / "random_forest" / "custom" / "model.joblib")
    xgb_cust = joblib.load(models_dir / "phase9" / "xgboost" / "custom" / "model.joblib")
    ada_cust = joblib.load(models_dir / "phase9" / "adaboost" / "custom" / "model.joblib")
    nb_cust = joblib.load(models_dir / "phase9" / "naive_bayes" / "custom" / "model.joblib")
    
    _MODELS_CACHE.update({
        "base_prep": base_prep,
        "rf_base": rf_base,
        "xgb_base": xgb_base,
        "ada_base": ada_base,
        "nb_base": nb_base,
        "rf_prep": rf_prep,
        "xgb_prep": xgb_prep,
        "ada_prep": ada_prep,
        "rf_cust": rf_cust,
        "xgb_cust": xgb_cust,
        "ada_cust": ada_cust,
        "nb_cust": nb_cust,
    })
    return _MODELS_CACHE

def run_predictions(
    input_df: pd.DataFrame,
    feature_config: str = "custom",
    active_models: list = None
) -> pd.DataFrame:
    """
    Executes inference for specified or all 4 models on the input dataframe.
    """
    if active_models is None:
        active_models = ["random_forest", "xgboost", "adaboost", "naive_bayes"]
        
    artifacts = get_loaded_artifacts()
    res = input_df.copy()
    
    if "opportunity_id" not in res.columns:
        res["opportunity_id"] = [f"OPP_{i+1:04d}" for i in range(len(res))]
    if "shipment_id" not in res.columns:
        res["shipment_id"] = [f"SHP_{i+1:04d}" for i in range(len(res))]
        
    cfg = feature_config.lower()
    
    # 1. Baseline transform
    X_base = artifacts["base_prep"].transform(input_df)
    
    # 2. Custom transform
    df_eng = add_custom_features(input_df)
    
    pos_count = np.zeros(len(res), dtype=int)
    
    # Random Forest
    if "random_forest" in active_models:
        th_rf = THRESHOLDS["random_forest"][cfg]
        if cfg == "baseline":
            prob_rf = artifacts["rf_base"].predict_proba(X_base)[:, 1]
        else:
            X_rf = artifacts["rf_prep"].transform(df_eng)
            prob_rf = artifacts["rf_cust"].predict_proba(X_rf)[:, 1]
        pred_rf = (prob_rf >= th_rf).astype(int)
        res["rf_prob"] = np.round(prob_rf, 4)
        res["rf_pred"] = pred_rf
        pos_count += pred_rf
        
    # XGBoost
    if "xgboost" in active_models:
        th_xgb = THRESHOLDS["xgboost"][cfg]
        if cfg == "baseline":
            prob_xgb = artifacts["xgb_base"].predict_proba(X_base)[:, 1]
        else:
            X_xgb = artifacts["xgb_prep"].transform(df_eng)
            prob_xgb = artifacts["xgb_cust"].predict_proba(X_xgb)[:, 1]
        pred_xgb = (prob_xgb >= th_xgb).astype(int)
        res["xgb_prob"] = np.round(prob_xgb, 4)
        res["xgb_pred"] = pred_xgb
        pos_count += pred_xgb

    # AdaBoost
    if "adaboost" in active_models:
        th_ada = THRESHOLDS["adaboost"][cfg]
        if cfg == "baseline":
            prob_ada = artifacts["ada_base"].predict_proba(X_base)[:, 1]
        else:
            X_ada = artifacts["ada_prep"].transform(df_eng)
            prob_ada = artifacts["ada_cust"].predict_proba(X_ada)[:, 1]
        pred_ada = (prob_ada >= th_ada).astype(int)
        res["ada_prob"] = np.round(prob_ada, 4)
        res["ada_pred"] = pred_ada
        pos_count += pred_ada

    # Naive Bayes
    if "naive_bayes" in active_models:
        th_nb = THRESHOLDS["naive_bayes"][cfg]
        if cfg == "baseline":
            prob_nb = artifacts["nb_base"].predict_proba(X_base)[:, 1]
        else:
            X_nb = X_base[:, [4, 7, 2, 6]]
            prob_nb = artifacts["nb_cust"].predict_proba(X_nb)[:, 1]
        pred_nb = (prob_nb >= th_nb).astype(int)
        res["nb_prob"] = np.round(prob_nb, 4)
        res["nb_pred"] = pred_nb
        pos_count += pred_nb

    n_models = len(active_models)
    res["positive_model_count"] = pos_count
    
    # Model agreement
    def calc_agreement(cnt: int, total: int) -> str:
        if total == 0:
            return "N/A"
        if cnt == total:
            return f"Consensus ({cnt}/{total})"
        elif cnt >= (total / 2.0 + 0.5):
            return f"Majority ({cnt}/{total})"
        elif cnt > 0:
            return f"Split ({cnt}/{total})"
        else:
            return f"None (0/{total})"

    res["model_agreement"] = [calc_agreement(c, n_models) for c in pos_count]

    # Physical FTL Eligibility (weight & volume >= 85%)
    wt_util = pd.to_numeric(res["projected_weight_util_pct"], errors="coerce").fillna(0.0)
    vol_util = pd.to_numeric(res["projected_volume_util_pct"], errors="coerce").fillna(0.0)
    res["physical_ftl_eligible"] = (wt_util >= 85.0) & (vol_util >= 85.0)

    # Opportunity Priority
    priorities = []
    threshold_maj = max(1, int(np.ceil(n_models * 0.7)))
    for cnt, phys in zip(pos_count, res["physical_ftl_eligible"]):
        if cnt >= threshold_maj and phys:
            priorities.append("High")
        elif cnt >= threshold_maj or (cnt >= 2 and phys):
            priorities.append("Medium")
        elif cnt >= 1:
            priorities.append("Low")
        else:
            priorities.append("Unlikely")
    res["opportunity_priority"] = priorities

    return res
