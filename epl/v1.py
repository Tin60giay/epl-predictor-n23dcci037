import hashlib, json, urllib.request
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from .paths import AUDIT, FEATURES, PROCESSED, RESULTS, RAW as RAW_DATA, prepare_outputs

RAW = RAW_DATA / "openfootball"
OUT = RESULTS / "v1"
COMMIT = 'e0819dc1af0f2e38c95e7c402529725d16316b71'
SEASONS = [f'{y}-{str(y+1)[-2:]}' for y in range(2020, 2025)]
LABELS = ['H', 'D', 'A']
BASE = f'https://raw.githubusercontent.com/openfootball/football.json/{COMMIT}'

def acquire(download=False):
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    for season in SEASONS:
        path = RAW / f'{season}.json'
        url = f'{BASE}/{season}/en.1.json'
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'{path} missing. Run python -m epl.v1 --download to permit download.')
            request = urllib.request.Request(url, headers={'User-Agent': 'EPL-academic-project/1.0'})
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
            json.loads(data)
            path.write_bytes(data)
            manifest[season] = {'url': url, 'retrieved_at_utc': datetime.now(timezone.utc).isoformat(), 'sha256': hashlib.sha256(data).hexdigest()}
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if season not in manifest or manifest[season]['sha256'] != digest or manifest[season]['url'] != url:
            raise ValueError(f'Missing or mismatched provenance for {path}; do not overwrite raw files.')
    return manifest

def clean():
    manifest = acquire()
    rows = []
    for season in SEASONS:
        obj = json.loads((RAW / f'{season}.json').read_text(encoding='utf-8'))
        for m in obj['matches']:
            ft = (m.get('score') or {}).get('ft')
            if ft is None:
                ft = [None, None]
            if not isinstance(ft, list) or len(ft) != 2:
                raise ValueError(f'Invalid full-time score schema in {season}: {ft!r}')
            rows.append({'season': season, 'match_date': m.get('date'), 'home_team': m.get('team1'), 'away_team': m.get('team2'), 'home_goals': ft[0], 'away_goals': ft[1], 'source_url': manifest[season]['url']})
    raw = pd.DataFrame(rows)
    df, quarantine, quality = clean_frame(raw)
    prepare_outputs()
    df.to_csv(PROCESSED / 'matches_clean.csv', index=False)
    quarantine.to_csv(AUDIT / 'quarantine.csv', index=False)
    (AUDIT / 'quality_report.json').write_text(json.dumps(quality, indent=2), encoding='utf-8')
    return raw, df, quality


def clean_frame(raw):
    """Validate extracted records; keep raw unchanged and quarantine rejected rows."""
    df = raw.copy()
    for col in ['home_team', 'away_team']:
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
    df['match_date'] = pd.to_datetime(df['match_date'], format='%Y-%m-%d', errors='coerce')
    for col in ['home_goals', 'away_goals']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    required = ['match_date', 'home_team', 'away_team', 'home_goals', 'away_goals']
    missing = df[required].isna().any(axis=1)
    invalid = (~missing) & ((df.home_team == df.away_team) | (df.home_goals < 0) | (df.away_goals < 0) | (df.home_goals % 1 != 0) | (df.away_goals % 1 != 0))
    keys = ['season', 'match_date', 'home_team', 'away_team']
    duplicates = df.duplicated(keys, keep=False)
    # Ambiguous duplicate keys are quarantined, never silently resolved.
    rejected = missing | invalid | duplicates
    quarantine = df[rejected].copy()
    quarantine['reason'] = np.where(missing[rejected], 'missing required value', np.where(invalid[rejected], 'invalid value', 'duplicate key'))
    df = df[~rejected].copy().sort_values(keys).reset_index(drop=True)
    df['result'] = np.where(df.home_goals > df.away_goals, 'H', np.where(df.home_goals < df.away_goals, 'A', 'D'))
    for col in ['home_goals', 'away_goals']:
        df[col] = df[col].astype(int)
    quality = {'raw_rows': len(raw), 'clean_rows': len(df), 'rejected_rows': int(rejected.sum()), 'missing_required_rows': int(missing.sum()), 'invalid_rows': int(invalid.sum()), 'duplicate_key_rows': int(duplicates.sum()), 'missing_by_raw_column': raw.isna().sum().to_dict(), 'clean_missing_by_column': df.isna().sum().to_dict(), 'teams_per_season': {s: len(set(g.home_team) | set(g.away_team)) for s, g in df.groupby('season')}, 'rows_per_season': df.groupby('season').size().to_dict(), 'team_name_mapping': 'Whitespace stripped; no manual mapping.'}
    return df, quarantine, quality

def features(df):
    history = defaultdict(list)
    records = []
    df = df.sort_values(['match_date', 'season', 'home_team', 'away_team'])
    for date, day in df.groupby('match_date', sort=True):
        pending = []
        for r in day.itertuples(index=False):
            rec = {'season': r.season, 'match_date': date, 'home_team': r.home_team, 'away_team': r.away_team, 'result': r.result}
            for side, team in [('home', r.home_team), ('away', r.away_team)]:
                previous = history[team][-5:]
                assert all(p[0] < date for p in previous)
                rec[f'{side}_history_count'] = len(previous)
                for j, name in enumerate(['points', 'goals_for', 'goals_against'], start=1):
                    rec[f'{side}_{name}'] = float(np.mean([p[j] for p in previous])) if previous else np.nan
            records.append(rec)
            h, a = r.home_goals, r.away_goals
            pending.extend([(r.home_team, (date, 3 if h > a else 1 if h == a else 0, h, a)), (r.away_team, (date, 3 if a > h else 1 if a == h else 0, a, h))])
        for team, value in pending:
            history[team].append(value)
    return pd.DataFrame(records)

def split(f):
    parts = [f[f.season.isin(SEASONS[:3])].copy(), f[f.season == SEASONS[3]].copy(), f[f.season == SEASONS[4]].copy()]
    assert all(len(x) for x in parts)
    assert parts[0].match_date.max() < parts[1].match_date.min() and parts[1].match_date.max() < parts[2].match_date.min()
    return parts

def run():
    raw, df, quality = clean()
    f = features(df)
    f.to_csv(FEATURES / 'v1.csv', index=False)
    train, val, test = split(f)
    cols = [c for c in f if c.startswith(('home_', 'away_')) and c not in ['home_team', 'away_team']]
    X, y = train[cols], train.result
    specs = {'Majority': [DummyClassifier(strategy='most_frequent')], 'DecisionTree': [DecisionTreeClassifier(max_depth=d, min_samples_leaf=10, random_state=37) for d in [2, 3, 5]], 'RandomForest': [RandomForestClassifier(n_estimators=100, max_depth=d, min_samples_leaf=10, random_state=37, n_jobs=1) for d in [3, 5, 8]]}
    models, tuning = {}, []
    for name, candidates in specs.items():
        choices = []
        for candidate in candidates:
            model = make_pipeline(SimpleImputer(strategy='median'), candidate)
            model.fit(X, y)
            vpred = model.predict(val[cols])
            score = f1_score(val.result, vpred, labels=LABELS, average='macro', zero_division=0)
            tuning.append({'model': name, 'max_depth': getattr(candidate, 'max_depth', None), 'train_macro_f1': f1_score(y, model.predict(X), labels=LABELS, average='macro', zero_division=0), 'validation_macro_f1': score, 'validation_accuracy': accuracy_score(val.result, vpred)})
            choices.append((score, model))
        models[name] = max(choices, key=lambda x: x[0])[1]
    tuning = pd.DataFrame(tuning)
    metrics, matrices, errors = [], {}, {}
    for name, model in models.items():
        pred = model.predict(test[cols])
        recalls = recall_score(test.result, pred, labels=LABELS, average=None, zero_division=0)
        metrics.append({'model': name, 'accuracy': accuracy_score(test.result, pred), 'macro_f1': f1_score(test.result, pred, labels=LABELS, average='macro', zero_division=0), **dict(zip(['recall_H', 'recall_D', 'recall_A'], recalls))})
        matrices[name] = confusion_matrix(test.result, pred, labels=LABELS)
        errors[name] = test.loc[pred != test.result, ['match_date', 'home_team', 'away_team', 'result']].assign(prediction=pred[pred != test.result])
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT / 'test_metrics.csv', index=False)
    tuning.to_csv(OUT / 'validation_tuning.csv', index=False)
    for name in models:
        pd.DataFrame(matrices[name], index=LABELS, columns=LABELS).to_csv(OUT / f'confusion_{name}.csv')
        errors[name].to_csv(OUT / f'errors_{name}.csv', index=False)
    return raw, df, quality, f, (train, val, test), tuning, metrics, matrices, errors, models, cols

if __name__ == '__main__':
    import sys
    acquire(download='--download' in sys.argv)
    result = run()
    print(result[6].to_string(index=False))
