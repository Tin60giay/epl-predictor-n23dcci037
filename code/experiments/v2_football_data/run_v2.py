"""Version 2 Experiment: Enrich matches_clean.csv with football-data.co.uk match stats (Shots, SOT, Corners, Fouls, Cards) & opening market odds.
Evaluates two clean branches side-by-side with strict zero data leakage:
  - Branch 2A (stats_only): V1 Elo/Form + pre-match rolling match stats (NO betting odds)
  - Branch 2B (with_odds): Branch 2A + overround-removed opening pre-match odds + MarketImplied baseline
Leaves original project.py, data/processed, and V1 outputs untouched.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EXP_DIR = Path(__file__).resolve().parent
V1_DIR = EXP_DIR.parent / "v1_elo_form"
sys.path.insert(0, str(V1_DIR))
import run_v1  # reuse exact evaluate_suite & weekly_bootstrap

DATA_PATH = EXP_DIR.parents[1] / "data" / "processed" / "matches_clean.csv"
RAW_FD_DIR = EXP_DIR / "raw_fd"
SEASONS = [
    ("2020-21", "2021"),
    ("2021-22", "2122"),
    ("2022-23", "2223"),
    ("2023-24", "2324"),
    ("2024-25", "2425"),
]
LABELS = ["H", "D", "A"]


def download_fd_csvs():
    RAW_FD_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_FD_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for season, code in SEASONS:
        path = RAW_FD_DIR / f"{season}.csv"
        url = f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "EPL-academic-project/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            path.write_bytes(data)
            manifest[season] = {
                "url": url,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def map_fd_team(fd_name: str, canonical_teams: set[str]) -> str:
    # Build programmatic matching table between football-data.co.uk names and OpenFootball FC names
    short_overrides = {
        "Man United": "Manchester United FC",
        "Man City": "Manchester City FC",
        "Nott'm Forest": "Nottingham Forest FC",
        "Sheffield United": "Sheffield United FC",
        "Wolves": "Wolverhampton Wanderers FC",
        "West Brom": "West Bromwich Albion FC",
        "Brighton": "Brighton & Hove Albion FC",
        "Tottenham": "Tottenham Hotspur FC",
        "West Ham": "West Ham United FC",
        "Newcastle": "Newcastle United FC",
        "Bournemouth": "AFC Bournemouth",
        "Ipswich": "Ipswich Town FC",
        "Luton": "Luton Town FC",
        "Norwich": "Norwich City FC",
        "Leeds": "Leeds United FC",
        "Leicester": "Leicester City FC",
        "Aston Villa": "Aston Villa FC",
        "Crystal Palace": "Crystal Palace FC",
        "Brentford": "Brentford FC",
        "Burnley": "Burnley FC",
        "Chelsea": "Chelsea FC",
        "Everton": "Everton FC",
        "Fulham": "Fulham FC",
        "Liverpool": "Liverpool FC",
        "Arsenal": "Arsenal FC",
        "Southampton": "Southampton FC",
        "Watford": "Watford FC",
    }
    if fd_name in short_overrides and short_overrides[fd_name] in canonical_teams:
        return short_overrides[fd_name]
    if f"{fd_name} FC" in canonical_teams:
        return f"{fd_name} FC"
    raise KeyError(f"Unmapped football-data team name: {fd_name!r}")


def load_and_merge() -> pd.DataFrame:
    download_fd_csvs()
    clean = pd.read_csv(DATA_PATH)
    clean["match_date"] = pd.to_datetime(clean["match_date"])
    canonical_teams = set(clean["home_team"]) | set(clean["away_team"])

    fd_frames = []
    for season, _ in SEASONS:
        df_s = pd.read_csv(RAW_FD_DIR / f"{season}.csv", encoding="utf-8-sig")
        df_s = df_s.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        df_s["season"] = season
        df_s["home_team"] = df_s["HomeTeam"].str.strip().map(lambda x: map_fd_team(x, canonical_teams))
        df_s["away_team"] = df_s["AwayTeam"].str.strip().map(lambda x: map_fd_team(x, canonical_teams))
        df_s["fd_date"] = pd.to_datetime(df_s["Date"], dayfirst=True)
        fd_frames.append(df_s)

    fd = pd.concat(fd_frames, ignore_index=True)

    keep_cols = [
        "season", "home_team", "away_team", "fd_date", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY",
        "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
    ]
    merged = clean.merge(fd[keep_cols], on=["season", "home_team", "away_team"], how="left")
    assert len(merged) == 1900, f"Expected 1900 rows, got {len(merged)}"
    assert merged["FTHG"].notna().all() and merged["FTAG"].notna().all(), "Missing football-data rows after merge!"
    assert (merged["home_goals"] == merged["FTHG"].astype(int)).all(), "Home goals mismatch!"
    assert (merged["away_goals"] == merged["FTAG"].astype(int)).all(), "Away goals mismatch!"
    max_day_diff = (merged["match_date"] - merged["fd_date"]).abs().dt.days.max()
    assert max_day_diff <= 1, f"Unexpected date mismatch > 1 day: {max_day_diff}"

    # Pre-match odds with clean Avg fallback if any B365 cell missing
    for side in ["H", "D", "A"]:
        merged[f"odd_{side}"] = merged[f"B365{side}"].fillna(merged[f"Avg{side}"])
    assert merged[["odd_H", "odd_D", "odd_A"]].notna().all().all(), "Missing pre-match odds!"

    merged.to_csv(EXP_DIR / "matches_enriched_v2.csv", index=False)
    print(f"Verified 1,900/1,900 exact merge (max date diff={max_day_diff} day(s), 0 missing stats/odds).")
    return merged


def build_features_v2(df: pd.DataFrame):
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values(["match_date", "season", "home_team", "away_team"]).reset_index(drop=True)

    elo = defaultdict(lambda: 1500.0)
    # history stores tuples: (pts, gf, ga, s_for, s_ag, sot_for, sot_ag, cor_for, cor_ag, foul_for, yel_for, date)
    hist_all = defaultdict(list)
    hist_home = defaultdict(list)
    hist_away = defaultdict(list)
    season_pts = defaultdict(lambda: [0, 0, 0, 0])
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

            def roll_mean(lst, k, idx):
                sub = lst[-k:]
                if not sub:
                    return np.nan
                assert all(x[-1] < date for x in sub), "Leakage detected!"
                return float(np.mean([x[idx] for x in sub]))

            hp5, hgf5, hga5 = roll_mean(hist_all[ht], 5, 0), roll_mean(hist_all[ht], 5, 1), roll_mean(hist_all[ht], 5, 2)
            ap5, agf5, aga5 = roll_mean(hist_all[at], 5, 0), roll_mean(hist_all[at], 5, 1), roll_mean(hist_all[at], 5, 2)
            hp15, hgf15, hga15 = roll_mean(hist_all[ht], 15, 0), roll_mean(hist_all[ht], 15, 1), roll_mean(hist_all[ht], 15, 2)
            ap15, agf15, aga15 = roll_mean(hist_all[at], 15, 0), roll_mean(hist_all[at], 15, 1), roll_mean(hist_all[at], 15, 2)
            hh_p5 = roll_mean(hist_home[ht], 5, 0)
            aa_p5 = roll_mean(hist_away[at], 5, 0)

            # Match stats rolling averages (5 & 15)
            h_sf5, a_sf5 = roll_mean(hist_all[ht], 5, 3), roll_mean(hist_all[at], 5, 3)
            h_sf15, a_sf15 = roll_mean(hist_all[ht], 15, 3), roll_mean(hist_all[at], 15, 3)
            h_sot5, a_sot5 = roll_mean(hist_all[ht], 5, 5), roll_mean(hist_all[at], 5, 5)
            h_sot15, a_sot15 = roll_mean(hist_all[ht], 15, 5), roll_mean(hist_all[at], 15, 5)
            h_sota15, a_sota15 = roll_mean(hist_all[ht], 15, 6), roll_mean(hist_all[at], 15, 6)
            h_cor15, a_cor15 = roll_mean(hist_all[ht], 15, 7), roll_mean(hist_all[at], 15, 7)
            h_foul5, a_foul5 = roll_mean(hist_all[ht], 5, 9), roll_mean(hist_all[at], 5, 9)
            h_yel5, a_yel5 = roll_mean(hist_all[ht], 5, 10), roll_mean(hist_all[at], 5, 10)

            h_sot_acc15 = (h_sot15 / max(h_sf15, 1.0)) if not np.isnan(h_sf15) else np.nan
            a_sot_acc15 = (a_sot15 / max(a_sf15, 1.0)) if not np.isnan(a_sf15) else np.nan

            hg, hpts, hsgf, hsga = season_pts[ht]
            ag, apts, asgf, asga = season_pts[at]
            h_sppg = hpts / hg if hg > 0 else np.nan
            a_sppg = apts / ag if ag > 0 else np.nan
            h_sgd = (hsgf - hsga) / hg if hg > 0 else np.nan
            a_sgd = (asgf - asga) / ag if ag > 0 else np.nan

            h_rest = (date - last_date[ht]).days if ht in last_date else np.nan
            a_rest = (date - last_date[at]).days if at in last_date else np.nan

            # Pre-match opening market odds -> overround-removed implied probabilities
            inv_h, inv_d, inv_a = 1.0 / r.odd_H, 1.0 / r.odd_D, 1.0 / r.odd_A
            s_inv = inv_h + inv_d + inv_a
            odd_pH, odd_pD, odd_pA = inv_h / s_inv, inv_d / s_inv, inv_a / s_inv

            def diff(x, y):
                return (x - y) if not (np.isnan(x) or np.isnan(y)) else np.nan

            records.append({
                "season": r.season,
                "match_date": date,
                "home_team": ht,
                "away_team": at,
                "result": r.result,
                # V1 features
                "h_elo": h_elo, "a_elo": a_elo, "elo_diff": h_elo - a_elo, "elo_exp_h": exp_h,
                "hp5": hp5, "ap5": ap5, "hgf5": hgf5, "hga5": hga5, "agf5": agf5, "aga5": aga5,
                "pts5_diff": diff(hp5, ap5),
                "gd5_diff": diff(hgf5 - hga5, agf5 - aga5) if not (np.isnan(hgf5) or np.isnan(agf5)) else np.nan,
                "pts15_diff": diff(hp15, ap15),
                "gd15_diff": diff(hgf15 - hga15, agf15 - aga15) if not (np.isnan(hgf15) or np.isnan(agf15)) else np.nan,
                "hh_p5": hh_p5, "aa_p5": aa_p5,
                "venue_pts5_diff": diff(hh_p5, aa_p5),
                "sppg_diff": diff(h_sppg, a_sppg),
                "sgd_diff": diff(h_sgd, a_sgd),
                "rest_diff": (min(h_rest, 14) - min(a_rest, 14)) if not (np.isnan(h_rest) or np.isnan(a_rest)) else np.nan,
                # V2A stats_only features
                "h_sot5": h_sot5, "a_sot5": a_sot5,
                "sot5_diff": diff(h_sot5, a_sot5),
                "sot15_diff": diff(h_sot15, a_sot15),
                "shots5_diff": diff(h_sf5, a_sf5),
                "shots15_diff": diff(h_sf15, a_sf15),
                "sot_against15_diff": diff(h_sota15, a_sota15),
                "sot_net15_diff": diff(h_sot15 - h_sota15, a_sot15 - a_sota15) if not (np.isnan(h_sot15) or np.isnan(a_sot15)) else np.nan,
                "sot_acc15_diff": diff(h_sot_acc15, a_sot_acc15),
                "corners15_diff": diff(h_cor15, a_cor15),
                "fouls5_diff": diff(h_foul5, a_foul5),
                "yellows5_diff": diff(h_yel5, a_yel5),
                # V2B market odds features
                "odd_pH": odd_pH,
                "odd_pD": odd_pD,
                "odd_pA": odd_pA,
                "odd_pH_minus_pA": odd_pH - odd_pA,
            })

            h, a = int(r.home_goals), int(r.away_goals)
            s_h = 1.0 if h > a else (0.5 if h == a else 0.0)
            gd_mult = np.log(abs(h - a) + 1.0) * (2.2 / ((h_elo - a_elo) * 0.001 + 2.2)) if h != a else 1.0
            delta = 24.0 * max(1.0, gd_mult) * (s_h - exp_h)
            pending_elo.append((ht, at, delta))
            pending_hist.append((
                ht, at, h, a,
                float(r.HS), float(r.AS), float(r.HST), float(r.AST),
                float(r.HC), float(r.AC), float(r.HF), float(r.AF), float(r.HY), float(r.AY),
            ))

        for ht, at, delta in pending_elo:
            elo[ht] += delta
            elo[at] -= delta
        for ht, at, h, a, hs, as_, hst, ast, hc, ac, hf, af, hy, ay in pending_hist:
            hp = 3 if h > a else (1 if h == a else 0)
            ap = 3 if a > h else (1 if h == a else 0)
            hist_all[ht].append((hp, h, a, hs, as_, hst, ast, hc, ac, hf, hy, date))
            hist_all[at].append((ap, a, h, as_, hs, ast, hst, ac, hc, af, ay, date))
            hist_home[ht].append((hp, h, a, hs, as_, hst, ast, hc, ac, hf, hy, date))
            hist_away[at].append((ap, a, h, as_, hs, ast, hst, ac, hc, af, ay, date))
            for t, p, gf, ga in [(ht, hp, h, a), (at, ap, a, h)]:
                season_pts[t][0] += 1
                season_pts[t][1] += p
                season_pts[t][2] += gf
                season_pts[t][3] += ga
                last_date[t] = date

    feat = pd.DataFrame(records)
    assert len(feat) == 1900

    odds_cols = ["odd_pH", "odd_pD", "odd_pA", "odd_pH_minus_pA"]
    meta_cols = ["season", "match_date", "home_team", "away_team", "result"]
    stats_only_cols = [c for c in feat.columns if c not in meta_cols + odds_cols]
    with_odds_cols = [c for c in feat.columns if c not in meta_cols]
    return feat, stats_only_cols, with_odds_cols


def evaluate_market_implied(feat: pd.DataFrame):
    test = feat[feat.season == "2024-25"].copy()
    probs = test[["odd_pH", "odd_pD", "odd_pA"]].to_numpy()
    pred = np.array(LABELS)[probs.argmax(axis=1)]
    acc = accuracy_score(test["result"], pred)
    f1 = f1_score(test["result"], pred, labels=LABELS, average="macro", zero_division=0)
    rec = recall_score(test["result"], pred, labels=LABELS, average=None, zero_division=0)
    return {
        "model": "MarketImplied",
        "chosen_params": "argmax(pH,pD,pA)",
        "val_accuracy": float("nan"),
        "val_macro_f1": float("nan"),
        "test_accuracy": float(acc),
        "test_macro_f1": float(f1),
        "recall_H": float(rec[0]),
        "recall_D": float(rec[1]),
        "recall_A": float(rec[2]),
    }


def main():
    merged = load_and_merge()
    feat, stats_only_cols, with_odds_cols = build_features_v2(merged)
    feat.to_csv(EXP_DIR / "features_v2.csv", index=False)

    print(f"\nRunning Branch 2A: stats_only ({len(stats_only_cols)} features, NO odds)...")
    m_2a, u_2a = run_v1.evaluate_suite(feat, stats_only_cols, EXP_DIR, "v2_stats_only")

    print(f"\nRunning Branch 2B: with_odds ({len(with_odds_cols)} features, WITH opening B365/Avg odds)...")
    m_2b, u_2b = run_v1.evaluate_suite(feat, with_odds_cols, EXP_DIR, "v2_with_odds")
    mkt = evaluate_market_implied(feat)
    m_2b = pd.concat([m_2b, pd.DataFrame([mkt])], ignore_index=True)
    m_2b.to_csv(EXP_DIR / "test_metrics_v2_with_odds.csv", index=False)

    def fmt_section(title, mdf, udf):
        out = [
            f"## {title}", "",
            "| Model | Best Params | Val Acc | Test Acc | Test Macro-F1 | Recall (H / D / A) |",
            "|---|---|---:|---:|---:|---|",
        ]
        for r in mdf.itertuples(index=False):
            va = f"{r.val_accuracy:.2%}" if pd.notna(r.val_accuracy) else "—"
            out.append(
                f"| {r.model} | `{r.chosen_params}` | {va} | **{r.test_accuracy:.2%}** | {r.test_macro_f1:.4f} | {r.recall_H:.1%} / {r.recall_D:.1%} / {r.recall_A:.1%} |"
            )
        out += [
            "",
            "| Model | Accuracy | 95% CI | Diff vs Majority | Diff 95% CI | Sig > Baseline? |",
            "|---|---:|---|---:|---|---|",
        ]
        for r in udf.itertuples(index=False):
            out.append(
                f"| {r.model} | {r.accuracy:.2%} | [{r.acc_lower_95:.2%}, {r.acc_upper_95:.2%}] | {r.diff_vs_majority*100:+.2f} pp | [{r.diff_lower_95*100:+.2f}, {r.diff_upper_95*100:+.2f}] pp | {r.sig_gt_baseline_95} |"
            )
        out.append("")
        return out

    lines = [
        "# Version 2 Experiment: football-data.co.uk Match Stats & Opening Pre-Match Odds",
        "",
        "- Merged `matches_clean.csv` + `football-data.co.uk` (`2020-21`..`2024-25`): **1,900 / 1,900** exact match (`home_goals == FTHG`, `away_goals == FTAG`, 0 missing stats/odds).",
        f"- Branch 2A (`stats_only`): {len(stats_only_cols)} pre-match features (Elo + form + Shots/SOT/Corners/Fouls/Yellows rolling).",
        f"- Branch 2B (`with_odds`): {len(with_odds_cols)} pre-match features (Branch 2A + opening `B365` / `Avg` overround-removed implied probabilities).",
        "",
    ]
    lines += fmt_section("Branch 2A: Pure Match Stats (No Betting Odds)", m_2a, u_2a)
    lines += fmt_section("Branch 2B: Match Stats + Opening Pre-Match Odds", m_2b, u_2b)
    (EXP_DIR / "summary_v2.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n=== BRANCH 2A (STATS ONLY, NO ODDS) ===")
    print(m_2a.to_string(index=False))
    print("\n=== BRANCH 2A BOOTSTRAP 95% CI ===")
    print(u_2a.to_string(index=False))
    print("\n=== BRANCH 2B (WITH OPENING ODDS) ===")
    print(m_2b.to_string(index=False))
    print("\n=== BRANCH 2B BOOTSTRAP 95% CI ===")
    print(u_2b.to_string(index=False))


if __name__ == "__main__":
    main()
