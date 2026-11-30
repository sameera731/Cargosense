"""
Evaluation loader service for CargoSense.
Loads validation, hold-out test, and 5-fold cross-validation metrics, predictions,
and generates PR/ROC curves and confusion matrices across all 4 models.
"""
import sys
from pathlib import Path
from typing import Dict, Any, List

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)

MODELS = [
    {
        "id": "random_forest",
        "name": "Random Forest",
        "baseline_name": "Random Forest (Baseline)",
        "custom_name": "Random Forest (Custom)",
    },
    {
        "id": "xgboost",
        "name": "XGBoost",
        "baseline_name": "XGBoost (Baseline)",
        "custom_name": "XGBoost (Custom)",
    },
    {
        "id": "adaboost",
        "name": "AdaBoost",
        "baseline_name": "AdaBoost (Baseline)",
        "custom_name": "AdaBoost (Custom)",
    },
    {
        "id": "naive_bayes",
        "name": "Gaussian Naive Bayes",
        "baseline_name": "Gaussian Naive Bayes (Baseline)",
        "custom_name": "Gaussian Naive Bayes (Custom)",
    },
]

THRESHOLDS = {
    "random_forest": {"baseline": 0.39, "custom": 0.13, "method": "Validation F1-score maximization"},
    "xgboost": {"baseline": 0.64, "custom": 0.48, "method": "Validation F1-score optimization"},
    "adaboost": {"baseline": 0.45, "custom": 0.47, "method": "Validation F1-score optimization"},
    "naive_bayes": {"baseline": 0.90, "custom": 0.92, "method": "Validation F1-score optimization"},
}

CV_RESULTS = {
    "random_forest": {
        "baseline": {
            "threshold": 0.39,
            "pr_auc_mean": 0.3165, "pr_auc_std": 0.0513,
            "roc_auc_mean": 0.8722, "roc_auc_std": 0.0156,
            "f1_mean": 0.3944, "f1_std": 0.0235,
            "precision_mean": 0.2610, "precision_std": 0.0173,
            "recall_mean": 0.8110, "recall_std": 0.0587,
            "accuracy_mean": 0.7794, "accuracy_std": 0.0179,
        },
        "custom": {
            "threshold": 0.13,
            "pr_auc_mean": 0.3323, "pr_auc_std": 0.0421,
            "roc_auc_mean": 0.8774, "roc_auc_std": 0.0197,
            "f1_mean": 0.4128, "f1_std": 0.0314,
            "precision_mean": 0.2749, "precision_std": 0.0219,
            "recall_mean": 0.8354, "recall_std": 0.0910,
            "accuracy_mean": 0.7896, "accuracy_std": 0.0214,
        }
    },
    "xgboost": {
        "baseline": {
            "threshold": 0.64,
            "pr_auc_mean": 0.2644, "pr_auc_std": 0.0316,
            "roc_auc_mean": 0.8573, "roc_auc_std": 0.0079,
            "f1_mean": 0.3927, "f1_std": 0.0488,
            "precision_mean": 0.2566, "precision_std": 0.0395,
            "recall_mean": 0.8451, "recall_std": 0.0409,
            "accuracy_mean": 0.7697, "accuracy_std": 0.0124,
        },
        "custom": {
            "threshold": 0.48,
            "pr_auc_mean": 0.3103, "pr_auc_std": 0.0486,
            "roc_auc_mean": 0.8589, "roc_auc_std": 0.0056,
            "f1_mean": 0.3770, "f1_std": 0.0288,
            "precision_mean": 0.2507, "precision_std": 0.0276,
            "recall_mean": 0.7717, "recall_std": 0.0465,
            "accuracy_mean": 0.7762, "accuracy_std": 0.0070,
        }
    },
    "adaboost": {
        "baseline": {
            "threshold": 0.45,
            "pr_auc_mean": 0.3561, "pr_auc_std": 0.0593,
            "roc_auc_mean": 0.8849, "roc_auc_std": 0.0143,
            "f1_mean": 0.4306, "f1_std": 0.0090,
            "precision_mean": 0.2819, "precision_std": 0.0091,
            "recall_mean": 0.9150, "recall_std": 0.0400,
            "accuracy_mean": 0.7859, "accuracy_std": 0.0115,
        },
        "custom": {
            "threshold": 0.47,
            "pr_auc_mean": 0.3440, "pr_auc_std": 0.0201,
            "roc_auc_mean": 0.8761, "roc_auc_std": 0.0119,
            "f1_mean": 0.4112, "f1_std": 0.0213,
            "precision_mean": 0.2713, "precision_std": 0.0200,
            "recall_mean": 0.8600, "recall_std": 0.0620,
            "accuracy_mean": 0.7810, "accuracy_std": 0.0266,
        }
    },
    "naive_bayes": {
        "baseline": {
            "threshold": 0.90,
            "pr_auc_mean": 0.2272, "pr_auc_std": 0.0507,
            "roc_auc_mean": 0.8375, "roc_auc_std": 0.0210,
            "f1_mean": 0.4221, "f1_std": 0.0449,
            "precision_mean": 0.2717, "precision_std": 0.0360,
            "recall_mean": 0.9548, "recall_std": 0.0357,
            "accuracy_mean": 0.7702, "accuracy_std": 0.0080,
        },
        "custom": {
            "threshold": 0.92,
            "pr_auc_mean": 0.2126, "pr_auc_std": 0.0482,
            "roc_auc_mean": 0.8041, "roc_auc_std": 0.0266,
            "f1_mean": 0.2570, "f1_std": 0.0620,
            "precision_mean": 0.2015, "precision_std": 0.0551,
            "recall_mean": 0.3747, "recall_std": 0.1215,
            "accuracy_mean": 0.8129, "accuracy_std": 0.0193,
        }
    }
}

def load_predictions(model_id: str, config: str, split: str) -> pd.DataFrame:
    """Loads prediction CSV containing ground truth and predicted probabilities."""
    filename = "val_predictions.csv" if split == "validation" else "predictions.csv"
    path = REPO_ROOT / "reports" / "phase9" / model_id / config / filename
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    return pd.read_csv(path)

def get_curve_data(model_id: str, config: str, split: str) -> Dict[str, Any]:
    """Computes PR curve and ROC curve coordinates and AUCs."""
    df = load_predictions(model_id, config, split)
    y_true = df["Became_FTL"].values
    y_prob = df["predicted_prob"].values
    
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    pos_rate = float(np.mean(y_true))
    
    return {
        "recall": rec.tolist(),
        "precision": prec.tolist(),
        "pr_auc": float(pr_auc),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "roc_auc": float(roc_auc),
        "pos_rate": pos_rate,
        "n_samples": len(y_true),
        "n_pos": int(np.sum(y_true)),
    }

def get_split_metrics_table(split: str, config: str) -> pd.DataFrame:
    """Compiles clean comparison metrics table for all 4 models."""
    rows = []
    for m in MODELS:
        mid = m["id"]
        th = THRESHOLDS[mid][config]
        try:
            preds_df = load_predictions(mid, config, split)
            y_true = preds_df["Became_FTL"].values
            y_prob = preds_df["predicted_prob"].values
            y_pred = (y_prob >= th).astype(int)
            
            pr_auc = average_precision_score(y_true, y_prob)
            roc_auc = roc_auc_score(y_true, y_prob)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            acc = accuracy_score(y_true, y_pred)
            
            tn = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 0) & (y_pred == 1))
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            brier = float(np.mean((y_prob - y_true) ** 2))
            
            rows.append({
                "Model": m["name"],
                "Model_ID": mid,
                "PR-AUC": round(pr_auc, 4),
                "ROC-AUC": round(roc_auc, 4),
                "F1 Score": round(f1, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "Accuracy": round(acc, 4),
                "Specificity": round(spec, 4),
                "Brier Score": round(brier, 4),
                "Threshold": th,
            })
        except Exception:
            continue
            
    return pd.DataFrame(rows)

def get_confusion_matrices(split: str, config: str) -> Dict[str, Dict[str, Any]]:
    """Returns confusion matrix values for each model."""
    cms = {}
    for m in MODELS:
        mid = m["id"]
        th = THRESHOLDS[mid][config]
        try:
            df = load_predictions(mid, config, split)
            y_true = df["Became_FTL"].values
            y_pred = (df["predicted_prob"].values >= th).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            cms[mid] = {
                "name": m["name"],
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "total": len(y_true),
                "positives": int(tp + fn),
                "threshold": th,
            }
        except Exception:
            continue
    return cms

def get_cv_metrics_table(config: str) -> pd.DataFrame:
    """Returns 5-fold cross-validation metrics summary table across all 4 models."""
    rows = []
    for m in MODELS:
        mid = m["id"]
        cv_data = CV_RESULTS[mid][config]
        
        rows.append({
            "Model": m["name"],
            "Model_ID": mid,
            "Threshold": cv_data["threshold"],
            "PR-AUC": f"{cv_data['pr_auc_mean']:.4f} ± {cv_data['pr_auc_std']:.4f}",
            "ROC-AUC": f"{cv_data['roc_auc_mean']:.4f} ± {cv_data['roc_auc_std']:.4f}",
            "F1 Score": f"{cv_data['f1_mean']:.4f} ± {cv_data['f1_std']:.4f}",
            "Precision": f"{cv_data['precision_mean']:.4f} ± {cv_data['precision_std']:.4f}",
            "Recall": f"{cv_data['recall_mean']:.4f} ± {cv_data['recall_std']:.4f}",
            "Accuracy": f"{cv_data['accuracy_mean']:.4f} ± {cv_data['accuracy_std']:.4f}",
            "_pr_auc_mean": cv_data["pr_auc_mean"],
            "_pr_auc_std": cv_data["pr_auc_std"],
            "_roc_auc_mean": cv_data["roc_auc_mean"],
            "_roc_auc_std": cv_data["roc_auc_std"],
            "_f1_mean": cv_data["f1_mean"],
            "_f1_std": cv_data["f1_std"],
            "_acc_mean": cv_data["accuracy_mean"],
            "_acc_std": cv_data["accuracy_std"],
        })
    return pd.DataFrame(rows)

def get_comparison_baseline_vs_custom(split: str = "test") -> pd.DataFrame:
    """Compares Baseline vs Custom feature sets side-by-side."""
    base_df = get_split_metrics_table(split, "baseline").set_index("Model_ID")
    cust_df = get_split_metrics_table(split, "custom").set_index("Model_ID")
    
    rows = []
    for m in MODELS:
        mid = m["id"]
        if mid in base_df.index and mid in cust_df.index:
            b_pr = base_df.loc[mid, "PR-AUC"]
            c_pr = cust_df.loc[mid, "PR-AUC"]
            pr_diff = c_pr - b_pr
            
            b_f1 = base_df.loc[mid, "F1 Score"]
            c_f1 = cust_df.loc[mid, "F1 Score"]
            
            b_rec = base_df.loc[mid, "Recall"]
            c_rec = cust_df.loc[mid, "Recall"]

            b_acc = base_df.loc[mid, "Accuracy"]
            c_acc = cust_df.loc[mid, "Accuracy"]

            rows.append({
                "Model": m["name"],
                "Baseline PR-AUC": b_pr,
                "Custom PR-AUC": c_pr,
                "PR-AUC Gain": f"{'+' if pr_diff >= 0 else ''}{pr_diff:.4f}",
                "Baseline F1": b_f1,
                "Custom F1": c_f1,
                "Baseline Recall": b_rec,
                "Custom Recall": c_rec,
                "Baseline Accuracy": b_acc,
                "Custom Accuracy": c_acc,
            })
    return pd.DataFrame(rows)
