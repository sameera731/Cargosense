# CargoSense — Phase 9: Random Forest Comparison Report

Comparison of **Baseline Random Forest (14 features)** vs. **Custom Random Forest (18 features: 14 baseline + 4 engineered physical ratios)** on the Phase 8 chronological partitions.

## Summary Table

| Model | Split | PR-AUC | ROC-AUC | F1 | Precision | Recall | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline RF (14 features) | Validation | 0.3042 | 0.8783 | 0.3778 | 0.2537 | 0.7391 | 0.39 |
| Custom RF (18 features) | Validation | 0.2529 | 0.8773 | 0.3902 | 0.2712 | 0.6957 | 0.13 |
| Baseline RF (14 features) | Test | 0.2233 | 0.8615 | 0.3038 | 0.2105 | 0.5455 | 0.39 |
| Custom RF (18 features) | Test | 0.3049 | 0.8651 | 0.3111 | 0.2059 | 0.6364 | 0.13 |

## Figures

- `figures/fig01_pr_curves.png` — Test Set Precision-Recall Curves
- `figures/fig02_roc_curves.png` — Test Set ROC Curves
- `figures/fig03_feature_importance.png` — Custom RF (18 Features) Top 15 Feature Importances
- `figures/fig05_model_comparison.png` — Held-Out Test Metric Comparison
