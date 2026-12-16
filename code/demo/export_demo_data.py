"""Export real 2024-25 Holdout Test, live 2026-27 played matches, and upcoming MW 16 predictions.
Models are trained STRICTLY on 2020-23 (1,140 matches) and NEVER retrained on 2025-26 or 2026-27.
"""
from collections import defaultdict
from pathlib import Path
import json
import sys
import urllib.request

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEMO_DIR = Path(__file__).resolve().parent
CODE_DIR = DEMO_DIR.parent
LIVE_DIR = DEMO_DIR / "live_data"
OUT_JS = DEMO_DIR / "demo_data.js"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "experiments" / "v2_football_data"))
import project as v1_proj
import run_v2

CLASSES = ["H", "D", "A"]
SEASONS_TRAIN = ["2020-21", "2021-22", "2022-23"]
ODDS_FREE_KEYS = ["baseline", "v1", "v2", "v3a"]
LIVE_URLS = {
    "2025-26": "https://www.football-data.co.uk/mmz4281/2526/E0.csv",
    "2026-27": "https://www.football-data.co.uk/mmz4281/2627/E0.csv",
}
SCHEDULE_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/2026-27/en.1.json"

NEW_TEAM_MAP = {
    "Sunderland": "Sunderland AFC",
    "Coventry": "Coventry City FC",
    "Hull": "Hull City AFC",
}


def ensure_live_files():
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    for season, url in LIVE_URLS.items():
        path = LIVE_DIR / f"{season}.csv"
        if not path.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=15).read()
            path.write_bytes(data)
            print(f"Downloaded {season} -> {path} ({len(data)} bytes)")

    sched_path = LIVE_DIR / "2026-27_schedule.json"
    if not sched_path.exists():
        req = urllib.request.Request(SCHEDULE_URL, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(req, timeout=15).read()
        sched_path.write_bytes(data)
        print(f"Downloaded schedule -> {sched_path} ({len(data)} bytes)")


def map_team_extended(name: str, canonical_teams: set[str]) -> str:
    name = name.strip()
    if name in NEW_TEAM_MAP:
        return NEW_TEAM_MAP[name]
    return run_v2.map_fd_team(name, canonical_teams)


def load_live_enriched(season: str, canonical_teams: set[str]) -> pd.DataFrame:
    df_s = pd.read_csv(LIVE_DIR / f"{season}.csv", encoding="utf-8-sig")
    df_s = df_s.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
    df_s["season"] = season
    df_s["match_date"] = pd.to_datetime(df_s["Date"], dayfirst=True)
    df_s["fd_date"] = df_s["match_date"]
    df_s["home_team"] = df_s["HomeTeam"].map(lambda x: map_team_extended(x, canonical_teams))
    df_s["away_team"] = df_s["AwayTeam"].map(lambda x: map_team_extended(x, canonical_teams))
    df_s["home_goals"] = df_s["FTHG"].astype(int)
    df_s["away_goals"] = df_s["FTAG"].astype(int)
    df_s["result"] = df_s["FTR"].astype(str).str.strip()
    df_s["source_url"] = LIVE_URLS[season]
    for side in ["H", "D", "A"]:
        df_s[f"odd_{side}"] = df_s[f"B365{side}"].fillna(df_s[f"Avg{side}"])

    cols = [
        "season", "match_date", "home_team", "away_team", "home_goals", "away_goals",
        "source_url", "result", "fd_date", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY",
        "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
        "odd_H", "odd_D", "odd_A",
    ]
    return df_s[cols]


def probs_to_dict(model, X):
    raw_p = model.predict_proba(X)
    cls_list = list(model.classes_)
    out = []
    for row in raw_p:
        d = {c: 0.0 for c in CLASSES}
        for c, val in zip(cls_list, row):
            d[c] = round(float(val), 4)
        out.append(d)
    return out


def safe_num(v, nd=2):
    return None if pd.isna(v) else round(float(v), nd)


def roll_mean(lst, k, idx, date):
    sub = lst[-k:]
    if not sub:
        return np.nan
    assert all(x[-1] < date for x in sub), "Leakage detected!"
    return float(np.mean([x[idx] for x in sub]))


def diff_val(x, y):
    return (x - y) if not (np.isnan(x) or np.isnan(y)) else np.nan


def compute_match_record(ht, at, date, season, result, odd_h, odd_d, odd_a, state):
    elo, hist_all, hist_home, hist_away, season_pts, last_date = state
    h_elo, a_elo = elo[ht], elo[at]
    exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 65.0)) / 400.0))

    hp5, hgf5, hga5 = roll_mean(hist_all[ht], 5, 0, date), roll_mean(hist_all[ht], 5, 1, date), roll_mean(hist_all[ht], 5, 2, date)
    ap5, agf5, aga5 = roll_mean(hist_all[at], 5, 0, date), roll_mean(hist_all[at], 5, 1, date), roll_mean(hist_all[at], 5, 2, date)
    hp15, hgf15, hga15 = roll_mean(hist_all[ht], 15, 0, date), roll_mean(hist_all[ht], 15, 1, date), roll_mean(hist_all[ht], 15, 2, date)
    ap15, agf15, aga15 = roll_mean(hist_all[at], 15, 0, date), roll_mean(hist_all[at], 15, 1, date), roll_mean(hist_all[at], 15, 2, date)
    hh_p5 = roll_mean(hist_home[ht], 5, 0, date)
    aa_p5 = roll_mean(hist_away[at], 5, 0, date)

    h_sf5, a_sf5 = roll_mean(hist_all[ht], 5, 3, date), roll_mean(hist_all[at], 5, 3, date)
    h_sf15, a_sf15 = roll_mean(hist_all[ht], 15, 3, date), roll_mean(hist_all[at], 15, 3, date)
    h_sot5, a_sot5 = roll_mean(hist_all[ht], 5, 5, date), roll_mean(hist_all[at], 5, 5, date)
    h_sot15, a_sot15 = roll_mean(hist_all[ht], 15, 5, date), roll_mean(hist_all[at], 15, 5, date)
    h_sota15, a_sota15 = roll_mean(hist_all[ht], 15, 6, date), roll_mean(hist_all[at], 15, 6, date)
    h_cor15, a_cor15 = roll_mean(hist_all[ht], 15, 7, date), roll_mean(hist_all[at], 15, 7, date)
    h_foul5, a_foul5 = roll_mean(hist_all[ht], 5, 9, date), roll_mean(hist_all[at], 5, 9, date)
    h_yel5, a_yel5 = roll_mean(hist_all[ht], 5, 10, date), roll_mean(hist_all[at], 5, 10, date)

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

    if odd_h is not None and odd_d is not None and odd_a is not None:
        inv_h, inv_d, inv_a = 1.0 / odd_h, 1.0 / odd_d, 1.0 / odd_a
        s_inv = inv_h + inv_d + inv_a
        odd_pH, odd_pD, odd_pA = inv_h / s_inv, inv_d / s_inv, inv_a / s_inv
        odd_diff = odd_pH - odd_pA
    else:
        odd_pH = odd_pD = odd_pA = odd_diff = np.nan

    rec = {
        "season": season,
        "match_date": date,
        "home_team": ht,
        "away_team": at,
        "result": result,
        "h_elo": h_elo, "a_elo": a_elo, "elo_diff": h_elo - a_elo, "elo_exp_h": exp_h,
        "hp5": hp5, "ap5": ap5, "hgf5": hgf5, "hga5": hga5, "agf5": agf5, "aga5": aga5,
        "pts5_diff": diff_val(hp5, ap5),
        "gd5_diff": diff_val(hgf5 - hga5, agf5 - aga5) if not (np.isnan(hgf5) or np.isnan(agf5)) else np.nan,
        "pts15_diff": diff_val(hp15, ap15),
        "gd15_diff": diff_val(hgf15 - hga15, agf15 - aga15) if not (np.isnan(hgf15) or np.isnan(agf15)) else np.nan,
        "hh_p5": hh_p5, "aa_p5": aa_p5,
        "venue_pts5_diff": diff_val(hh_p5, aa_p5),
        "sppg_diff": diff_val(h_sppg, a_sppg),
        "sgd_diff": diff_val(h_sgd, a_sgd),
        "rest_diff": (min(h_rest, 14) - min(a_rest, 14)) if not (np.isnan(h_rest) or np.isnan(a_rest)) else np.nan,
        "h_sot5": h_sot5, "a_sot5": a_sot5,
        "sot5_diff": diff_val(h_sot5, a_sot5),
        "sot15_diff": diff_val(h_sot15, a_sot15),
        "shots5_diff": diff_val(h_sf5, a_sf5),
        "shots15_diff": diff_val(h_sf15, a_sf15),
        "sot_against15_diff": diff_val(h_sota15, a_sota15),
        "sot_net15_diff": diff_val(h_sot15 - h_sota15, a_sot15 - a_sota15) if not (np.isnan(h_sot15) or np.isnan(a_sot15)) else np.nan,
        "sot_acc15_diff": diff_val(h_sot_acc15, a_sot_acc15),
        "corners15_diff": diff_val(h_cor15, a_cor15),
        "fouls5_diff": diff_val(h_foul5, a_foul5),
        "yellows5_diff": diff_val(h_yel5, a_yel5),
        "odd_pH": odd_pH,
        "odd_pD": odd_pD,
        "odd_pA": odd_pA,
        "odd_pH_minus_pA": odd_diff,
    }
    return rec, h_elo, a_elo, exp_h


def build_features_multi_season(df: pd.DataFrame):
    df = df.copy()
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = df.sort_values(["match_date", "season", "home_team", "away_team"]).reset_index(drop=True)

    state = (
        defaultdict(lambda: 1500.0),
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
        defaultdict(lambda: [0, 0, 0, 0]),
        {},
    )
    elo, hist_all, hist_home, hist_away, season_pts, last_date = state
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
            rec, h_elo, a_elo, exp_h = compute_match_record(
                ht, at, date, r.season, r.result, r.odd_H, r.odd_D, r.odd_A, state
            )
            records.append(rec)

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
    assert len(feat) == len(df)

    odds_cols = ["odd_pH", "odd_pD", "odd_pA", "odd_pH_minus_pA"]
    meta_cols = ["season", "match_date", "home_team", "away_team", "result"]
    stats_only_cols = [c for c in feat.columns if c not in meta_cols + odds_cols]
    with_odds_cols = [c for c in feat.columns if c not in meta_cols]
    return feat, stats_only_cols, with_odds_cols, state


def match_payload(idx, mw, date_str, ht, at, hg, ag, actual, r, pred_dict, prob_dict):
    return {
        "id": idx + 1,
        "mw": mw,
        "date": date_str,
        "home": str(ht).replace(" FC", "").replace(" AFC", ""),
        "away": str(at).replace(" FC", "").replace(" AFC", ""),
        "hg": hg,
        "ag": ag,
        "actual": actual,
        "ctx": {
            "h_elo": safe_num(r["h_elo"], 1),
            "a_elo": safe_num(r["a_elo"], 1),
            "elo_diff": safe_num(r["elo_diff"], 1),
            "hp5": safe_num(r["hp5"], 2),
            "ap5": safe_num(r["ap5"], 2),
            "gd15_diff": safe_num(r["gd15_diff"], 2),
            "sot_net15_diff": safe_num(r["sot_net15_diff"], 2),
            "rest_diff": safe_num(r["rest_diff"], 0),
            "odd_pH": safe_num(r["odd_pH"], 3),
            "odd_pD": safe_num(r["odd_pD"], 3),
            "odd_pA": safe_num(r["odd_pA"], 3),
        },
        "pred": pred_dict,
        "prob": prob_dict,
    }


def evaluate_season(season_name: str, f_v1_all: pd.DataFrame, f_v3_all: pd.DataFrame, enriched_all: pd.DataFrame, fitted_models: dict, v1_cols, v2_cols, v3a_cols, v3b_cols):
    te1 = f_v1_all[f_v1_all["season"] == season_name].reset_index(drop=True)
    te3 = f_v3_all[f_v3_all["season"] == season_name].reset_index(drop=True)
    enr = enriched_all[enriched_all["season"] == season_name].sort_values(
        ["match_date", "season", "home_team", "away_team"]
    ).reset_index(drop=True)

    assert len(te1) == len(te3) == len(enr)
    assert (enr["home_team"].values == te3["home_team"].values).all()
    assert (enr["away_team"].values == te3["away_team"].values).all()

    X_map = {
        "baseline": te1[v1_cols],
        "v1": te1[v1_cols],
        "v2": te3[v2_cols],
        "v3a": te3[v3a_cols],
        "v3b": te3[v3b_cols],
        "v3b_lr": te3[v3b_cols],
    }
    y_true = te3["result"].values

    preds, probs, summary = {}, {}, {}
    print(f"\n=== Season {season_name} ({len(te3)} matches) ===")
    for key, (label, subtitle, pipe) in fitted_models.items():
        Xte = X_map[key]
        p_lbl = list(pipe.predict(Xte))
        p_prb = probs_to_dict(pipe, Xte)
        acc = float(np.mean(np.array(p_lbl) == y_true))
        preds[key] = p_lbl
        probs[key] = p_prb
        summary[key] = {
            "label": label,
            "subtitle": subtitle,
            "accuracy": round(acc * 100, 2),
            "correct": int(np.sum(np.array(p_lbl) == y_true)),
            "total": int(len(y_true)),
        }
        print(f"  {key:10s}: {acc*100:.2f}% ({summary[key]['correct']}/{summary[key]['total']})")

    mkt_lbl, mkt_prb = [], []
    for _, r in te3.iterrows():
        d = {"H": round(float(r["odd_pH"]), 4), "D": round(float(r["odd_pD"]), 4), "A": round(float(r["odd_pA"]), 4)}
        mkt_prb.append(d)
        mkt_lbl.append(max(CLASSES, key=lambda c: d[c]))
    mkt_acc = float(np.mean(np.array(mkt_lbl) == y_true))
    preds["market"] = mkt_lbl
    probs["market"] = mkt_prb
    summary["market"] = {
        "label": "Bet365 Market",
        "subtitle": "Opening implied odds argmax",
        "accuracy": round(mkt_acc * 100, 2),
        "correct": int(np.sum(np.array(mkt_lbl) == y_true)),
        "total": int(len(y_true)),
    }
    print(f"  {'market':10s}: {mkt_acc*100:.2f}% ({summary['market']['correct']}/{summary['market']['total']})")

    matches = []
    for i in range(len(te3)):
        r = te3.iloc[i]
        c = enr.iloc[i]
        mw = (i // 10) + 1
        matches.append(match_payload(
            i, mw, str(r["match_date"])[:10], r["home_team"], r["away_team"],
            int(c["home_goals"]), int(c["away_goals"]), str(r["result"]), r,
            {k: preds[k][i] for k in preds},
            {k: probs[k][i] for k in probs},
        ))

    return {
        "season": season_name,
        "isUpcoming": False,
        "total": len(matches),
        "minMw": 1,
        "maxMw": max(m["mw"] for m in matches),
        "lastDate": max(m["date"] for m in matches),
        "summary": summary,
        "matches": matches,
    }


def evaluate_upcoming_mw16(all_enriched, state, fitted_models, v1_cols, v2_cols, v3a_cols):
    sched = json.loads((LIVE_DIR / "2026-27_schedule.json").read_text(encoding="utf-8"))
    mw16 = [
        m for m in sched["matches"]
        if m.get("round") == "Matchday 16" and m.get("date", "") > "2026-12-14"
    ]
    mw16.sort(key=lambda m: (m["date"], m["team1"]))
    assert len(mw16) == 10, f"Expected 10 MW16 fixtures, got {len(mw16)}"

    known_teams = set(all_enriched["home_team"]) | set(all_enriched["away_team"])
    for m in mw16:
        assert m["team1"] in known_teams, f"Unknown home team: {m['team1']}"
        assert m["team2"] in known_teams, f"Unknown away team: {m['team2']}"

    # V1 features computed strictly before 2026-12-19
    v1_hist = all_enriched[["season", "match_date", "home_team", "away_team", "home_goals", "away_goals", "result"]].copy()
    up_rows = pd.DataFrame([
        {
            "season": "2026-27-next",
            "match_date": pd.to_datetime(m["date"]),
            "home_team": m["team1"],
            "away_team": m["team2"],
            "home_goals": 0,
            "away_goals": 0,
            "result": "H",
        }
        for m in mw16
    ])
    v1_combined = v1_proj.features(pd.concat([v1_hist, up_rows], ignore_index=True))
    te1_up = v1_combined[v1_combined["season"] == "2026-27-next"].sort_values(["match_date", "home_team"]).reset_index(drop=True)

    # V2 / V3A features from frozen end-of-history state
    up_records = []
    for m in mw16:
        dt = pd.to_datetime(m["date"])
        rec, _, _, _ = compute_match_record(
            m["team1"], m["team2"], dt, "2026-27-next", None, None, None, None, state
        )
        up_records.append(rec)
    te3_up = pd.DataFrame(up_records)

    assert (te1_up["home_team"].values == te3_up["home_team"].values).all()

    X_map = {
        "baseline": te1_up[v1_cols],
        "v1": te1_up[v1_cols],
        "v2": te3_up[v2_cols],
        "v3a": te3_up[v3a_cols],
    }

    preds, probs, summary = {}, {}, {}
    print("\n=== Upcoming Matchweek 16 (2026-12-19, 10 fixtures, odds-free models) ===")
    for key in ODDS_FREE_KEYS:
        label, subtitle, pipe = fitted_models[key]
        Xte = X_map[key]
        p_lbl = list(pipe.predict(Xte))
        p_prb = probs_to_dict(pipe, Xte)
        preds[key] = p_lbl
        probs[key] = p_prb
        summary[key] = {
            "label": label,
            "subtitle": subtitle,
            "accuracy": None,
            "predH": int(sum(1 for x in p_lbl if x == "H")),
            "predD": int(sum(1 for x in p_lbl if x == "D")),
            "predA": int(sum(1 for x in p_lbl if x == "A")),
            "total": len(p_lbl),
        }
        print(f"  {key:10s}: H={summary[key]['predH']} D={summary[key]['predD']} A={summary[key]['predA']}")

    for key in ["v3b", "v3b_lr", "market"]:
        summary[key] = {
            "label": fitted_models[key][0] if key in fitted_models else "Bet365 Market",
            "subtitle": "Unavailable (no pre-match odds yet)",
            "accuracy": None,
            "total": len(mw16),
            "unavailable": True,
        }

    matches = []
    for i, m in enumerate(mw16):
        r = te3_up.iloc[i]
        pred_d = {k: preds[k][i] for k in ODDS_FREE_KEYS}
        prob_d = {k: probs[k][i] for k in ODDS_FREE_KEYS}
        for k in ["v3b", "v3b_lr", "market"]:
            pred_d[k] = None
            prob_d[k] = None
        matches.append(match_payload(
            i, 16, str(m["date"]), m["team1"], m["team2"], None, None, None, r, pred_d, prob_d
        ))
        print(f"  MW16 {matches[-1]['home']} vs {matches[-1]['away']}: V2={pred_d['v2']} ({prob_d['v2'][pred_d['v2']]*100:.0f}%) | V3A={pred_d['v3a']} ({prob_d['v3a'][pred_d['v3a']]*100:.0f}%)")

    return {
        "season": "2026-27 · MW 16",
        "isUpcoming": True,
        "total": len(matches),
        "minMw": 16,
        "maxMw": 16,
        "lastDate": max(m["date"] for m in matches),
        "summary": summary,
        "matches": matches,
    }


def main():
    ensure_live_files()

    base_enriched = pd.read_csv(CODE_DIR / "experiments" / "v2_football_data" / "matches_enriched_v2.csv")
    base_enriched["match_date"] = pd.to_datetime(base_enriched["match_date"])
    canonical_teams = set(base_enriched["home_team"]) | set(base_enriched["away_team"])

    df_2526 = load_live_enriched("2025-26", canonical_teams)
    df_2627 = load_live_enriched("2026-27", canonical_teams)

    all_enriched = pd.concat([base_enriched, df_2526, df_2627], ignore_index=True)
    all_enriched = all_enriched.sort_values(["match_date", "season", "home_team", "away_team"]).reset_index(drop=True)
    print(f"Combined sequence: {len(all_enriched)} matches (2020-21 .. 2026-27 up to {df_2627['match_date'].max().date()})")

    v1_input = all_enriched[["season", "match_date", "home_team", "away_team", "home_goals", "away_goals", "result"]].copy()
    f_v1_all = v1_proj.features(v1_input)
    v1_cols = [c for c in f_v1_all.columns if c.startswith(("home_", "away_")) and c not in ("home_team", "away_team")]

    f_v3_all, v3a_cols, v3b_cols, end_state = build_features_multi_season(all_enriched)
    f_v2_ref = pd.read_csv(CODE_DIR / "experiments" / "v1_elo_form" / "features_v1.csv")
    meta_cols = ["season", "match_date", "home_team", "away_team", "result"]
    v2_cols = [c for c in f_v2_ref.columns if c not in meta_cols]

    # Train STRICTLY on 2020-23 (1,140 rows)
    tr1 = f_v1_all[f_v1_all["season"].isin(SEASONS_TRAIN)].reset_index(drop=True)
    tr3 = f_v3_all[f_v3_all["season"].isin(SEASONS_TRAIN)].reset_index(drop=True)
    assert len(tr1) == len(tr3) == 1140

    specs = {
        "baseline": (
            "Majority Baseline",
            "DummyClassifier (always H)",
            make_pipeline(SimpleImputer(strategy="median"), DummyClassifier(strategy="most_frequent")),
            tr1[v1_cols], tr1["result"],
        ),
        "v1": (
            "V1 · Random Forest",
            "8 features (5-match form)",
            make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=10, random_state=37, n_jobs=1)),
            tr1[v1_cols], tr1["result"],
        ),
        "v2": (
            "V2 · Random Forest",
            "20 features (Elo + 15-match form)",
            make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=20, random_state=37, n_jobs=1)),
            tr3[v2_cols], tr3["result"],
        ),
        "v3a": (
            "V3A · Logistic Reg",
            "32 features (+ match stats, no odds)",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, random_state=37)),
            tr3[v3a_cols], tr3["result"],
        ),
        "v3b": (
            "V3B · Random Forest",
            "36 features (+ Bet365 opening odds)",
            make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=10, random_state=37, n_jobs=1)),
            tr3[v3b_cols], tr3["result"],
        ),
        "v3b_lr": (
            "V3B · Logistic Reg",
            "36 features (+ Bet365 opening odds)",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=37)),
            tr3[v3b_cols], tr3["result"],
        ),
    }

    fitted_models = {}
    for key, (label, subtitle, pipe, Xtr, ytr) in specs.items():
        pipe.fit(Xtr, ytr)
        fitted_models[key] = (label, subtitle, pipe)

    s_2425 = evaluate_season("2024-25", f_v1_all, f_v3_all, all_enriched, fitted_models, v1_cols, v2_cols, v3a_cols, v3b_cols)
    s_2627 = evaluate_season("2026-27", f_v1_all, f_v3_all, all_enriched, fitted_models, v1_cols, v2_cols, v3a_cols, v3b_cols)
    s_mw16 = evaluate_upcoming_mw16(all_enriched, end_state, fitted_models, v1_cols, v2_cols, v3a_cols)

    # Assert exact 2024-25 benchmark accuracies unchanged
    assert s_2425["summary"]["baseline"]["accuracy"] == 40.79
    assert s_2425["summary"]["v1"]["accuracy"] == 47.37
    assert s_2425["summary"]["v2"]["accuracy"] == 54.21
    assert s_2425["summary"]["v3a"]["accuracy"] == 54.21
    assert s_2425["summary"]["v3b"]["accuracy"] == 54.47
    assert s_2425["summary"]["v3b_lr"]["accuracy"] == 54.47
    assert s_2425["summary"]["market"]["accuracy"] == 53.95

    payload = {
        "defaultSeason": "2024-25",
        "seasons": {
            "2024-25": s_2425,
            "2026-27": s_2627,
            "2026-27-next": s_mw16,
        },
    }
    OUT_JS.write_text("window.DEMO_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"\nWrote {OUT_JS} ({OUT_JS.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
