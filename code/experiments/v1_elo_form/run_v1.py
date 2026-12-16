"""Version 1 Experiment: Pure match-outcome & goal data (matches_clean.csv) with Elo + multi-window form + venue form + season-to-date proxies.
Strictly zero data leakage; leaves original project.py and data/processed untouched.
"""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EXP_DIR = Path(__file__).resolve().parent
DATA_PATH = EXP_DIR.parents[1] / "data" / "processed" / "matches_clean.csv"
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
LABELS = ["H", "D", "A"]


def weekly_bootstrap(correct: np.ndarray, weeks: np.ndarray, repetitions: int = 5000, seed: int = 37) -> np.ndarray:
    """Resample whole calendar-week clusters (W-SUN) matching evaluate_uncertainty.py."""
    correct = np.asarray(correct, dtype=float)
    weeks = np.asarray(weeks)
    groups = np.unique(weeks)
    totals = np.array([correct[weeks == w].sum(axis=0) for w in groups])
    counts = np.array([(weeks == w).sum() for w in groups])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    return totals[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]


def build_features_v1(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values(["match_date", "season", "home_team", "away_team"]).reset_index(drop=True)

    elo = defaultdict(lambda: 1500.0)
    hist_all = defaultdict(list)
    hist_home = defaultdict(list)
    hist_away = defaultdict(list)
    season_pts = defaultdict(lambda: [0, 0, 0, 0])  # games, pts, gf, ga
    last_date = {}
    prev_season = None

    records = []
    for date, day in df.groupby("match_date", sort=True):
        pending_elo = []
        pending_hist = []

        for r in day.itertuples(index=False):
            if prev_season is not None and r.season != prev_season:
                for t in list(elo.keys()):
                    elo[t] = 0.75 * elo[t] + 0.25 * 1500.0
                season_pts.clear()
            prev_season = r.season

            ht, at = r.home_team, r.away_team
            h_elo, a_elo = elo[ht], elo[at]
            exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 65.0)) / 400.0))

            def roll_stats(lst, k):
                sub = lst[-k:]
                if not sub:
                    return np.nan, np.nan, np.nan
                assert all(x[3] < date for x in sub), "Leakage detected: future/same-day match in history!"
                return (
                    float(np.mean([x[0] for x in sub])),
                    float(np.mean([x[1] for x in sub])),
                    float(np.mean([x[2] for x in sub])),
                )

            hp5, hgf5, hga5 = roll_stats(hist_all[ht], 5)
            ap5, agf5, aga5 = roll_stats(hist_all[at], 5)
            hp15, hgf15, hga15 = roll_stats(hist_all[ht], 15)
            ap15, agf15, aga15 = roll_stats(hist_all[at], 15)
            hh_p5, _, _ = roll_stats(hist_home[ht], 5)
            aa_p5, _, _ = roll_stats(hist_away[at], 5)

            hg, hpts, hsgf, hsga = season_pts[ht]
            ag, apts, asgf, asga = season_pts[at]
            h_sppg = hpts / hg if hg > 0 else np.nan
            a_sppg = apts / ag if ag > 0 else np.nan
            h_sgd = (hsgf - hsga) / hg if hg > 0 else np.nan
            a_sgd = (asgf - asga) / ag if ag > 0 else np.nan

            if ht in last_date:
                assert last_date[ht] < date
                h_rest = (date - last_date[ht]).days
            else:
                h_rest = np.nan
            if at in last_date:
                assert last_date[at] < date
                a_rest = (date - last_date[at]).days
            else:
                a_rest = np.nan

            records.append({
                "season": r.season,
                "match_date": date,
                "home_team": ht,
                "away_team": at,
                "result": r.result,
                "h_elo": h_elo,
                "a_elo": a_elo,
                "elo_diff": h_elo - a_elo,
                "elo_exp_h": exp_h,
                "hp5": hp5,
                "ap5": ap5,
                "hgf5": hgf5,
                "hga5": hga5,
                "agf5": agf5,
                "aga5": aga5,
                "pts5_diff": hp5 - ap5 if not (np.isnan(hp5) or np.isnan(ap5)) else np.nan,
                "gd5_diff": (hgf5 - hga5) - (agf5 - aga5) if not (np.isnan(hgf5) or np.isnan(agf5)) else np.nan,
                "pts15_diff": hp15 - ap15 if not (np.isnan(hp15) or np.isnan(ap15)) else np.nan,
                "gd15_diff": (hgf15 - hga15) - (agf15 - aga15) if not (np.isnan(hgf15) or np.isnan(agf15)) else np.nan,
                "hh_p5": hh_p5,
                "aa_p5": aa_p5,
                "venue_pts5_diff": hh_p5 - aa_p5 if not (np.isnan(hh_p5) or np.isnan(aa_p5)) else np.nan,
                "sppg_diff": h_sppg - a_sppg if not (np.isnan(h_sppg) or np.isnan(a_sppg)) else np.nan,
                "sgd_diff": h_sgd - a_sgd if not (np.isnan(h_sgd) or np.isnan(a_sgd)) else np.nan,
                "rest_diff": (min(h_rest, 14) - min(a_rest, 14)) if not (np.isnan(h_rest) or np.isnan(a_rest)) else np.nan,
            })

            h, a = int(r.home_goals), int(r.away_goals)
            s_h = 1.0 if h > a else (0.5 if h == a else 0.0)
            gd_mult = np.log(abs(h - a) + 1.0) * (2.2 / ((h_elo - a_elo) * 0.001 + 2.2)) if h != a else 1.0
            delta = 24.0 * max(1.0, gd_mult) * (s_h - exp_h)
            pending_elo.append((ht, at, delta))
            pending_hist.append((ht, at, h, a))

        # Apply post-match updates only after all matches on `date` are processed
        for ht, at, delta in pending_elo:
            elo[ht] += delta
            elo[at] -= delta
        for ht, at, h, a in pending_hist:
            hp = 3 if h > a else (1 if h == a else 0)
            ap = 3 if a > h else (1 if h == a else 0)
            hist_all[ht].append((hp, h, a, date))
            hist_all[at].append((ap, a, h, date))
            hist_home[ht].append((hp, h, a, date))
            hist_away[at].append((ap, a, h, date))
            for t, p, gf, ga in [(ht, hp, h, a), (at, ap, a, h)]:
                season_pts[t][0] += 1
                season_pts[t][1] += p
                season_pts[t][2] += gf
                season_pts[t][3] += ga
                last_date[t] = date

    feat = pd.DataFrame(records)
    assert len(feat) == len(df)
    return feat


def evaluate_suite(feat: pd.DataFrame, feature_cols: list[str], out_dir: Path, prefix: str):
    train = feat[feat.season.isin(SEASONS[:3])].copy()
    val = feat[feat.season == SEASONS[3]].copy()
    test = feat[feat.season == SEASONS[4]].copy()

    assert len(train) == 1140 and len(val) == 380 and len(test) == 380
    assert train.match_date.max() < val.match_date.min() < test.match_date.min()

    X_tr, y_tr = train[feature_cols], train["result"]
    X_val, y_val = val[feature_cols], val["result"]
    X_te, y_te = test[feature_cols], test["result"]

    specs = {
        "Majority": [
            ("most_frequent", DummyClassifier(strategy="most_frequent")),
        ],
        "DecisionTree": [
            (f"depth={d},leaf={lf}", DecisionTreeClassifier(max_depth=d, min_samples_leaf=lf, random_state=37))
            for d in [2, 3, 4, 5] for lf in [10, 15, 20]
        ],
        "RandomForest": [
            (f"depth={d},leaf={lf}", RandomForestClassifier(n_estimators=300, max_depth=d, min_samples_leaf=lf, random_state=37, n_jobs=1))
            for d in [3, 4, 5, 6] for lf in [10, 15, 20]
        ],
        "HistGradientBoosting": [
            (f"depth={d},lr={lr}", HistGradientBoostingClassifier(max_depth=d, learning_rate=lr, max_iter=100, min_samples_leaf=20, random_state=37))
            for d in [2, 3, 4] for lr in [0.03, 0.05]
        ],
        "LogisticRegression": [
            (f"C={c}", LogisticRegression(C=c, max_iter=1000))
            for c in [0.05, 0.1, 0.5, 1.0]
        ],
    }

    tuning_rows = []
    chosen_models = {}
    chosen_params = {}
    for name, candidates in specs.items():
        best_key = (-1.0, -1.0)
        best_model = None
        best_param = ""
        for param_str, clf in candidates:
            if name == "LogisticRegression":
                pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)
            else:
                pipe = make_pipeline(SimpleImputer(strategy="median"), clf)
            pipe.fit(X_tr, y_tr)
            tr_pred = pipe.predict(X_tr)
            va_pred = pipe.predict(X_val)
            va_acc = float(accuracy_score(y_val, va_pred))
            va_f1 = float(f1_score(y_val, va_pred, labels=LABELS, average="macro", zero_division=0))
            tr_acc = float(accuracy_score(y_tr, tr_pred))
            tuning_rows.append({
                "model": name,
                "params": param_str,
                "train_accuracy": tr_acc,
                "val_accuracy": va_acc,
                "val_macro_f1": va_f1,
            })
            if (va_acc, va_f1) > best_key:
                best_key = (va_acc, va_f1)
                best_model = pipe
                best_param = param_str
        chosen_models[name] = best_model
        chosen_params[name] = best_param

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(out_dir / f"validation_tuning_{prefix}.csv", index=False)

    preds_df = test[["season", "match_date", "home_team", "away_team", "result"]].copy()
    metrics_rows = []
    for name, model in chosen_models.items():
        pred = model.predict(X_te)
        preds_df[name] = pred
        rec = recall_score(y_te, pred, labels=LABELS, average=None, zero_division=0)
        va_row = tuning_df[(tuning_df.model == name) & (tuning_df.params == chosen_params[name])].iloc[0]
        metrics_rows.append({
            "model": name,
            "chosen_params": chosen_params[name],
            "val_accuracy": float(va_row["val_accuracy"]),
            "val_macro_f1": float(va_row["val_macro_f1"]),
            "test_accuracy": float(accuracy_score(y_te, pred)),
            "test_macro_f1": float(f1_score(y_te, pred, labels=LABELS, average="macro", zero_division=0)),
            "recall_H": float(rec[0]),
            "recall_D": float(rec[1]),
            "recall_A": float(rec[2]),
        })
        cm = pd.DataFrame(confusion_matrix(y_te, pred, labels=LABELS), index=LABELS, columns=LABELS)
        cm.to_csv(out_dir / f"confusion_{prefix}_{name}.csv")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(out_dir / f"test_metrics_{prefix}.csv", index=False)
    preds_df.to_csv(out_dir / f"test_predictions_{prefix}.csv", index=False)

    weeks = preds_df["match_date"].dt.to_period("W-SUN").astype(str).to_numpy()
    names = list(chosen_models.keys())
    correct = np.column_stack([preds_df[n].eq(preds_df["result"]).to_numpy() for n in names])
    boot = weekly_bootstrap(correct, weeks, repetitions=5000, seed=37)

    unc_rows = []
    for j, n in enumerate(names):
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        d_lo, d_hi = np.quantile(boot[:, j] - boot[:, 0], [0.025, 0.975])
        unc_rows.append({
            "model": n,
            "accuracy": float(correct[:, j].mean()),
            "acc_lower_95": float(lo),
            "acc_upper_95": float(hi),
            "diff_vs_majority": float((correct[:, j].astype(float) - correct[:, 0]).mean()),
            "diff_lower_95": float(d_lo),
            "diff_upper_95": float(d_hi),
            "sig_gt_baseline_95": bool(d_lo > 0),
        })
    unc_df = pd.DataFrame(unc_rows)
    unc_df.to_csv(out_dir / f"uncertainty_{prefix}.csv", index=False)
    return metrics_df, unc_df


def main():
    raw_clean = pd.read_csv(DATA_PATH)
    assert len(raw_clean) == 1900
    feat = build_features_v1(raw_clean)
    feat.to_csv(EXP_DIR / "features_v1.csv", index=False)

    feature_cols = [c for c in feat.columns if c not in ("season", "match_date", "home_team", "away_team", "result")]
    metrics_df, unc_df = evaluate_suite(feat, feature_cols, EXP_DIR, "v1")

    lines = [
        "# Version 1 Experiment: Zero-Leakage Elo + Multi-Window & Venue Form",
        "",
        f"- Dataset: `matches_clean.csv` ({len(feat)} matches; Train=1140, Val=380, Test=380)",
        f"- Features ({len(feature_cols)}): {', '.join(feature_cols)}",
        "- Selection rule: best `val_accuracy` (tiebreak `val_macro_f1`) on Validation `2023-24`.",
        "",
        "## Test Results (2024-25, 380 matches)",
        "",
        "| Model | Best Params | Val Acc | Test Acc | Test Macro-F1 | Recall (H / D / A) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in metrics_df.itertuples(index=False):
        lines.append(
            f"| {r.model} | `{r.chosen_params}` | {r.val_accuracy:.2%} | **{r.test_accuracy:.2%}** | {r.test_macro_f1:.4f} | {r.recall_H:.1%} / {r.recall_D:.1%} / {r.recall_A:.1%} |"
        )
    lines += [
        "",
        "## Weekly Cluster Bootstrap 95% CI (5,000 resamples, seed=37)",
        "",
        "| Model | Accuracy | 95% CI | Diff vs Majority | Diff 95% CI | Sig > Baseline? |",
        "|---|---:|---|---:|---|---|",
    ]
    for r in unc_df.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.accuracy:.2%} | [{r.acc_lower_95:.2%}, {r.acc_upper_95:.2%}] | {r.diff_vs_majority*100:+.2f} pp | [{r.diff_lower_95*100:+.2f}, {r.diff_upper_95*100:+.2f}] pp | {r.sig_gt_baseline_95} |"
        )
    (EXP_DIR / "summary_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== V1 METRICS ===")
    print(metrics_df.to_string(index=False))
    print("\n=== V1 BOOTSTRAP 95% CI ===")
    print(unc_df.to_string(index=False))


if __name__ == "__main__":
    main()
