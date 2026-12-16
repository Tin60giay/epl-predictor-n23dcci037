# Version 2 Experiment: football-data.co.uk Match Stats & Opening Pre-Match Odds

- Merged `matches_clean.csv` + `football-data.co.uk` (`2020-21`..`2024-25`): **1,900 / 1,900** exact match (`home_goals == FTHG`, `away_goals == FTAG`, 0 missing stats/odds).
- Branch 2A (`stats_only`): 32 pre-match features (Elo + form + Shots/SOT/Corners/Fouls/Yellows rolling).
- Branch 2B (`with_odds`): 36 pre-match features (Branch 2A + opening `B365` / `Avg` overround-removed implied probabilities).

## Branch 2A: Pure Match Stats (No Betting Odds)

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

## Branch 2B: Match Stats + Opening Pre-Match Odds

| Model | Best Params | Val Acc | Test Acc | Test Macro-F1 | Recall (H / D / A) |
|---|---|---:|---:|---:|---|
| Majority | `most_frequent` | 46.05% | **40.79%** | 0.1931 | 100.0% / 0.0% / 0.0% |
| DecisionTree | `depth=4,leaf=20` | 57.63% | **53.42%** | 0.4175 | 71.6% / 2.2% / 68.2% |
| RandomForest | `depth=3,leaf=10` | 57.89% | **54.47%** | 0.4121 | 77.4% / 0.0% / 65.9% |
| HistGradientBoosting | `depth=2,lr=0.03` | 58.68% | **53.68%** | 0.4059 | 79.4% / 0.0% / 61.4% |
| LogisticRegression | `C=1.0` | 56.84% | **54.47%** | 0.4217 | 83.2% / 2.2% / 57.6% |
| MarketImplied | `argmax(pH,pD,pA)` | — | **53.95%** | 0.4041 | 83.9% / 0.0% / 56.8% |

| Model | Accuracy | 95% CI | Diff vs Majority | Diff 95% CI | Sig > Baseline? |
|---|---:|---|---:|---|---|
| Majority | 40.79% | [35.36%, 45.85%] | +0.00 pp | [+0.00, +0.00] pp | False |
| DecisionTree | 53.42% | [50.54%, 56.41%] | +12.63 pp | [+7.08, +18.00] pp | True |
| RandomForest | 54.47% | [50.75%, 58.16%] | +13.68 pp | [+8.31, +19.00] pp | True |
| HistGradientBoosting | 53.68% | [50.13%, 57.43%] | +12.89 pp | [+7.67, +18.11] pp | True |
| LogisticRegression | 54.47% | [50.00%, 58.99%] | +13.68 pp | [+8.13, +19.09] pp | True |
