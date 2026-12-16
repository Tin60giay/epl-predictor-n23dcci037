"""Offline audit of acquisition snapshot, cleaning, league schedule and feature lineage."""
import json
from pathlib import Path
import pandas as pd
from .paths import AUDIT as OUT
from .v1 import RAW, SEASONS, acquire, clean, features, split, clean_frame


def audit():
    manifest = acquire()
    raw, df, quality = clean()
    f = features(df)
    train, val, test = split(f)
    schedule = []
    for season, group in df.groupby('season'):
        appearances = pd.concat([group.home_team, group.away_team]).value_counts()
        pair_counts = group.groupby(['home_team', 'away_team']).size()
        assert len(group) == 380 and len(appearances) == 20
        assert appearances.eq(38).all() and len(pair_counts) == 380 and pair_counts.eq(1).all()
        schedule.append({'season': season, 'rows': len(group), 'teams': len(appearances), 'first_date': str(group.match_date.min().date()), 'last_date': str(group.match_date.max().date()), 'matches_per_team': 38, 'unique_ordered_pairs': len(pair_counts)})
    lineage = []
    target = df[(df.season == '2024-25')].iloc[0]
    for side in ['home', 'away']:
        team = target[f'{side}_team']
        history = df[(df.match_date < target.match_date) & ((df.home_team == team) | (df.away_team == team))].sort_values(['match_date','season','home_team','away_team']).tail(5)
        points, gf, ga = [], [], []
        for row in history.itertuples(index=False):
            home = row.home_team == team
            goals_for, goals_against = (row.home_goals, row.away_goals) if home else (row.away_goals, row.home_goals)
            point = 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0
            points.append(point); gf.append(goals_for); ga.append(goals_against)
            lineage.append({'target_date': str(target.match_date.date()), 'target_home': target.home_team, 'target_away': target.away_team, 'side': side, 'team': team, 'history_date': str(row.match_date.date()), 'opponent': row.away_team if home else row.home_team, 'points': point, 'goals_for': goals_for, 'goals_against': goals_against})
        selected = f[(f.match_date == target.match_date) & (f.home_team == target.home_team) & (f.away_team == target.away_team)].iloc[0]
        assert selected[f'{side}_history_count'] == len(history)
        for name, values in [('points',points),('goals_for',gf),('goals_against',ga)]:
            assert abs(selected[f'{side}_{name}'] - sum(values)/len(values)) < 1e-12
    # Synthetic dirty rows only; never mix these into the real dataset.
    base = raw.iloc[[0]].copy()
    examples = []
    for label, edits in [('valid_trim', {'home_team':'  Team X  '}), ('missing_team', {'home_team':None}), ('invalid_date', {'match_date':'not-a-date'}), ('negative_score', {'home_goals':-1}), ('fractional_score', {'home_goals':1.5}), ('same_team', {'away_team':base.iloc[0].home_team})]:
        sample = base.copy()
        for key,value in edits.items(): sample[key] = value
        good, rejected, report = clean_frame(sample)
        assert len(good) == (1 if label == 'valid_trim' else 0)
        if label == 'valid_trim': assert good.iloc[0].home_team == 'Team X'
        examples.append({'case':label, 'accepted':len(good), 'quarantined':len(rejected), 'reason': '' if rejected.empty else rejected.iloc[0].reason})
    good, rejected, _ = clean_frame(pd.concat([base,base],ignore_index=True))
    assert good.empty and len(rejected) == 2
    examples.append({'case':'duplicate_pair', 'accepted':0, 'quarantined':2, 'reason':'duplicate key'})
    result = {'schedule':schedule, 'raw_quality':quality, 'feature_missing':f.isna().sum().to_dict(), 'split_rows':{'train':len(train),'validation':len(val),'test':len(test)}, 'training_feature_medians':train.select_dtypes('number').median().to_dict(), 'synthetic_cleaning_checks':examples, 'source_hashes_verified':len(manifest), 'limitations':['Primary match data come from structured OpenFootball JSON; cross-source HTML checks are run separately in epl.standings (dates and kickoff times remain unverified by a second source)', 'Synthetic dirty examples are unit tests, not observed source data errors']}
    (OUT/'audit_report.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(lineage).to_csv(OUT/'feature_lineage_example.csv',index=False)
    pd.DataFrame(examples).to_csv(OUT/'synthetic_cleaning_checks.csv',index=False)
    print('PASS: 5 hashes; 380 fixtures/20 teams/38 fixtures per team per season; cleaning dirty cases; manually reconstructed pre-match features')
    print(pd.DataFrame(lineage).to_string(index=False))
    print('Train-only feature medians:',result['training_feature_medians'])


if __name__ == '__main__':
    audit()
