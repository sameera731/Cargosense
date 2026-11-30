"""
Plotly comparison charts for CargoSense frontend.
Clean, modern, light-theme styling with professional blue/slate accents.
"""
import sys
from pathlib import Path

# Ensure repository root is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import Dict, Any, List
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from src.app.services.evaluation_loader import get_curve_data, get_confusion_matrices, MODELS

# Professional corporate palette (Navy, Slate, Blue, Teal)
MODEL_COLORS = {
    "random_forest": "#1E40AF",  # Blue 800
    "xgboost": "#0284C7",        # Sky 600
    "adaboost": "#0F766E",       # Teal 700
    "naive_bayes": "#64748B",    # Slate 500
}

LAYOUT_DEFAULTS = dict(
    font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", size=12, color="#0F172A"),
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    margin=dict(l=40, r=40, t=50, b=40),
)

def create_metrics_bar_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Grouped bar chart for key performance metrics."""
    metrics = ["PR-AUC", "ROC-AUC", "F1 Score", "Precision", "Recall", "Accuracy"]
    fig = go.Figure()
    
    for _, row in df.iterrows():
        mid = row["Model_ID"]
        name = row["Model"]
        color = MODEL_COLORS.get(mid, "#2563EB")
        y_vals = [row[m] for m in metrics]
        
        fig.add_trace(go.Bar(
            name=name,
            x=metrics,
            y=y_vals,
            marker_color=color,
            text=[f"{v:.3f}" for v in y_vals],
            textposition="auto",
        ))
        
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text=title, font=dict(size=14, color="#0F172A", weight=600)),
        barmode="group",
        yaxis=dict(range=[0, 1.05], title="Metric Score", gridcolor="#F1F5F9", zeroline=False),
        xaxis=dict(gridcolor="#FFFFFF"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
    )
    return fig

def create_pr_curves_chart(split: str, config: str) -> go.Figure:
    """Multi-model Precision-Recall curves on a single light canvas."""
    fig = go.Figure()
    pos_rate = 0.067

    for m in MODELS:
        mid = m["id"]
        try:
            data = get_curve_data(mid, config, split)
            pos_rate = data["pos_rate"]
            label = f"{m['name']} (AUC: {data['pr_auc']:.3f})"
            color = MODEL_COLORS.get(mid, "#2563EB")
            
            fig.add_trace(go.Scatter(
                x=data["recall"],
                y=data["precision"],
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra>" + m['name'] + "</extra>",
            ))
        except Exception:
            continue
            
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[pos_rate, pos_rate],
        mode="lines",
        name=f"Baseline ({pos_rate*100:.1f}%)",
        line=dict(color="#94A3B8", width=1.5, dash="dash"),
    ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="Precision-Recall Curves", font=dict(size=14, color="#0F172A", weight=600)),
        xaxis=dict(title="Recall", range=[0, 1.01], gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(title="Precision", range=[0, 1.01], gridcolor="#F1F5F9", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
    )
    return fig

def create_roc_curves_chart(split: str, config: str) -> go.Figure:
    """Multi-model ROC curves on a single canvas."""
    fig = go.Figure()
    
    for m in MODELS:
        mid = m["id"]
        try:
            data = get_curve_data(mid, config, split)
            label = f"{m['name']} (AUC: {data['roc_auc']:.3f})"
            color = MODEL_COLORS.get(mid, "#2563EB")
            
            fig.add_trace(go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>" + m['name'] + "</extra>",
            ))
        except Exception:
            continue
            
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Chance (0.50)",
        line=dict(color="#94A3B8", width=1.5, dash="dash"),
    ))

    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="ROC Curves", font=dict(size=14, color="#0F172A", weight=600)),
        xaxis=dict(title="False Positive Rate", range=[0, 1.01], gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(title="True Positive Rate", range=[0, 1.01], gridcolor="#F1F5F9", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
    )
    return fig

def create_cv_stability_chart(cv_df: pd.DataFrame) -> go.Figure:
    """Stratified 5-Fold Cross-Validation metrics with error bars (Mean ± Std)."""
    metrics = [
        ("PR-AUC", "_pr_auc_mean", "_pr_auc_std"),
        ("ROC-AUC", "_roc_auc_mean", "_roc_auc_std"),
        ("F1 Score", "_f1_mean", "_f1_std"),
        ("Accuracy", "_acc_mean", "_acc_std"),
    ]
    
    fig = go.Figure()
    
    for _, row in cv_df.iterrows():
        mid = row["Model_ID"]
        name = row["Model"]
        color = MODEL_COLORS.get(mid, "#2563EB")
        
        means = [row[m[1]] for m in metrics]
        stds = [row[m[2]] for m in metrics]
        metric_names = [m[0] for m in metrics]
        
        fig.add_trace(go.Bar(
            name=name,
            x=metric_names,
            y=means,
            error_y=dict(type="data", array=stds, visible=True, color="#475569"),
            marker_color=color,
            text=[f"{m:.3f}" for m in means],
            textposition="auto",
        ))
        
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(text="Stratified 5-Fold Cross-Validation (Mean ± Std)", font=dict(size=14, color="#0F172A", weight=600)),
        barmode="group",
        yaxis=dict(range=[0, 1.05], title="Score", gridcolor="#F1F5F9", zeroline=False),
        xaxis=dict(gridcolor="#FFFFFF"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
    )
    return fig

def create_confusion_matrices_chart(split: str, config: str) -> go.Figure:
    """Clean 4-subplot layout of confusion matrices for each model."""
    cms = get_confusion_matrices(split, config)
    
    fig = make_subplots(
        rows=1, cols=4,
        subplot_titles=[cms[m["id"]]["name"] for m in MODELS if m["id"] in cms],
        horizontal_spacing=0.08,
    )
    
    col_idx = 1
    for m in MODELS:
        mid = m["id"]
        if mid not in cms:
            continue
        data = cms[mid]
        
        # 2x2 matrix: [[TN, FP], [FN, TP]]
        z = [[data["tn"], data["fp"]], [data["fn"], data["tp"]]]
        annotations_text = [
            [f"TN<br><b>{data['tn']}</b>", f"FP<br><b>{data['fp']}</b>"],
            [f"FN<br><b>{data['fn']}</b>", f"TP<br><b>{data['tp']}</b>"]
        ]
        
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=["Pred 0", "Pred 1"],
                y=["True 0", "True 1"],
                colorscale=[[0, "#F8FAFC"], [1, "#2563EB"]],
                showscale=False,
                text=annotations_text,
                texttemplate="%{text}",
                textfont=dict(size=12, color="#0F172A"),
            ),
            row=1, col=col_idx
        )
        col_idx += 1
        
    layout_opts = LAYOUT_DEFAULTS.copy()
    layout_opts["margin"] = dict(l=30, r=30, t=60, b=20)
    fig.update_layout(
        **layout_opts,
        title=dict(text=f"Confusion Matrices @ Optimal Decision Thresholds ({split.capitalize()} Split)", font=dict(size=14, color="#0F172A", weight=600)),
        height=260,
    )
    fig.update_xaxes(side="bottom")
    return fig
