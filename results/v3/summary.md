# Version 3 Experiment: football-data.co.uk Match Statistics

- Merged `matches_clean.csv` + `football-data.co.uk` (`2020-21`..`2024-25`): **1,900 / 1,900** exact match (`home_goals == FTHG`, `away_goals == FTAG`, 0 missing match statistics).

## Test results and uncertainty

| Model | Best Params | Val Acc | Test Acc | Test Macro-F1 | Recall (H / D / A) |
|---|---|---:|---:|---:|---|
| Majority | `most_frequent` | 46.05% | **40.79%** | 0.1931 | 100.0% / 0.0% / 0.0% |
| DecisionTree | `depth=3,leaf=10` | 56.84% | **52.37%** | 0.3943 | 78.1% / 0.0% / 59.1% |
| RandomForest | `depth=3,leaf=15` | 56.84% | **53.95%** | 0.4084 | 74.8% / 0.0% / 67.4% |
| HistGradientBoosting | `depth=2,lr=0.05` | 55.79% | **53.68%** | 0.4069 | 78.1% / 0.0% / 62.9% |
| LogisticRegression | `C=0.05` | 56.05% | **54.21%** | 0.4196 | 78.7% / 2.2% / 62.1% |

| Model | Accuracy | 95% CI | Diff vs Majority | Diff 95% CI | Sig > Baseline? |
|---|---:|---|---:|---|---|
| Majority | 40.79% | [35.36%, 45.85%] | +0.00 pp | [+0.00, +0.00] pp | False |
| DecisionTree | 52.37% | [48.42%, 56.28%] | +11.58 pp | [+5.61, +17.55] pp | True |
| RandomForest | 53.95% | [50.38%, 57.57%] | +13.16 pp | [+7.44, +18.97] pp | True |
| HistGradientBoosting | 53.68% | [49.73%, 57.49%] | +12.89 pp | [+7.55, +18.48] pp | True |
| LogisticRegression | 54.21% | [50.12%, 58.33%] | +13.42 pp | [+8.01, +19.01] pp | True |
