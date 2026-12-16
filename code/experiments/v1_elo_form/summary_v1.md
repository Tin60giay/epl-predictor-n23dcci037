# Version 1 Experiment: Zero-Leakage Elo + Multi-Window & Venue Form

- Dataset: `matches_clean.csv` (1900 matches; Train=1140, Val=380, Test=380)
- Features (20): h_elo, a_elo, elo_diff, elo_exp_h, hp5, ap5, hgf5, hga5, agf5, aga5, pts5_diff, gd5_diff, pts15_diff, gd15_diff, hh_p5, aa_p5, venue_pts5_diff, sppg_diff, sgd_diff, rest_diff
- Selection rule: best `val_accuracy` (tiebreak `val_macro_f1`) on Validation `2023-24`.

## Test Results (2024-25, 380 matches)

| Model | Best Params | Val Acc | Test Acc | Test Macro-F1 | Recall (H / D / A) |
|---|---|---:|---:|---:|---|
| Majority | `most_frequent` | 46.05% | **40.79%** | 0.1931 | 100.0% / 0.0% / 0.0% |
| DecisionTree | `depth=2,leaf=10` | 55.00% | **52.11%** | 0.3957 | 66.5% / 0.0% / 72.0% |
| RandomForest | `depth=4,leaf=20` | 56.84% | **54.21%** | 0.4108 | 74.2% / 0.0% / 68.9% |
| HistGradientBoosting | `depth=2,lr=0.03` | 55.26% | **53.95%** | 0.4083 | 74.8% / 0.0% / 67.4% |
| LogisticRegression | `C=0.5` | 55.79% | **52.63%** | 0.3977 | 77.4% / 0.0% / 60.6% |

## Weekly Cluster Bootstrap 95% CI (5,000 resamples, seed=37)

| Model | Accuracy | 95% CI | Diff vs Majority | Diff 95% CI | Sig > Baseline? |
|---|---:|---|---:|---|---|
| Majority | 40.79% | [35.36%, 45.85%] | +0.00 pp | [+0.00, +0.00] pp | False |
| DecisionTree | 52.11% | [48.19%, 56.13%] | +11.32 pp | [+4.96, +17.63] pp | True |
| RandomForest | 54.21% | [50.61%, 57.85%] | +13.42 pp | [+7.45, +19.45] pp | True |
| HistGradientBoosting | 53.95% | [50.25%, 57.80%] | +13.16 pp | [+7.43, +18.82] pp | True |
| LogisticRegression | 52.63% | [48.50%, 56.88%] | +11.84 pp | [+5.74, +17.81] pp | True |
