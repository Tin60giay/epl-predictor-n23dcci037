import unittest
import pandas as pd
import numpy as np
from epl.v1 import clean, features, split, SEASONS


class FeatureTests(unittest.TestCase):
    def test_cleaning_and_temporal_isolation(self):
        _, df, q = clean()
        assert q['raw_rows'] == q['clean_rows'] + q['rejected_rows']
        assert not df[['match_date','home_team','away_team','home_goals','away_goals','result']].isna().any().any()
        assert (df.home_team != df.away_team).all()
        assert ((df.home_goals >= 0) & (df.away_goals >= 0)).all()
        assert not df.duplicated(['season','match_date','home_team','away_team']).any()
        assert (df.result == np.where(df.home_goals > df.away_goals, 'H', np.where(df.home_goals < df.away_goals, 'A', 'D'))).all()
        f = features(df)
        a, b, c = split(f)
        assert set(a.season) == set(SEASONS[:3]) and set(b.season) == {SEASONS[3]} and set(c.season) == {SEASONS[4]}
        cutoff = sorted(df.match_date.unique())[len(df.match_date.unique()) // 2]
        modified = df.copy()
        mask = modified.match_date >= cutoff
        modified.loc[mask, 'home_goals'] += 100
        modified.loc[mask, 'result'] = 'H'
        f2 = features(modified)
        cols = [c for c in f if c.startswith(('home_', 'away_')) and c not in ['home_team','away_team']]
        pd.testing.assert_frame_equal(f.loc[f.match_date <= cutoff, cols].reset_index(drop=True), f2.loc[f2.match_date <= cutoff, cols].reset_index(drop=True))
        # Synthetic repeated team on the same day verifies exclusion independent of dataset scheduling.
        s = pd.DataFrame([['2020-21','2020-01-01','X','Y',1,0,'H'],['2020-21','2020-01-02','X','Z',2,0,'H'],['2020-21','2020-01-02','X','W',0,2,'A'],['2020-21','2020-01-03','X','Q',0,0,'D']], columns=['season','match_date','home_team','away_team','home_goals','away_goals','result'])
        s.match_date = pd.to_datetime(s.match_date)
        z = features(s)
        assert (z.loc[z.match_date == pd.Timestamp('2020-01-02'), 'home_history_count'] == 1).all()
        assert z.loc[z.match_date == pd.Timestamp('2020-01-03'), 'home_history_count'].iloc[0] == 3


if __name__ == "__main__":
    unittest.main()
