"""Collect permitted Wikipedia HTML; independently compare season standings aggregates.
No model training uses this CC BY-SA source. Attribution retained with extracted tables.
"""
import argparse
import hashlib
import json
import re
import time
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from project import ROOT, SEASONS, clean

STORE = ROOT / 'data/reference_html'
OUT = ROOT / 'data/processed'
AGENT = 'EPLAcademicProject/1.0 (student research; automated data collection)'
LICENSE = 'https://creativecommons.org/licenses/by-sa/4.0/'
# Explicit identity mapping: no fuzzy matching or silent unmatched rows.
ALIASES = {'Bournemouth':'AFC Bournemouth', 'Brighton & Hove Albion':'Brighton & Hove Albion FC', 'Leeds United':'Leeds United FC', 'Leicester City':'Leicester City FC', 'Luton Town':'Luton Town FC', 'Manchester United':'Manchester United FC', 'Manchester City':'Manchester City FC', 'Newcastle United':'Newcastle United FC', 'Nottingham Forest':'Nottingham Forest FC', 'Sheffield United':'Sheffield United FC', 'Tottenham Hotspur':'Tottenham Hotspur FC', 'West Bromwich Albion':'West Bromwich Albion FC', 'West Ham United':'West Ham United FC', 'Wolverhampton Wanderers':'Wolverhampton Wanderers FC', 'Aston Villa':'Aston Villa FC', 'Crystal Palace':'Crystal Palace FC', 'Ipswich Town':'Ipswich Town FC', 'AFC Bournemouth':'AFC Bournemouth'}


def get(url):
    start = datetime.now(timezone.utc).isoformat()
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':AGENT}), timeout=60) as r:
        data = r.read()
        meta = {'url':url,'final_url':r.url,'status':r.status,'content_type':r.headers.get('Content-Type'),'etag':r.headers.get('ETag'),'last_modified':r.headers.get('Last-Modified'),'started_at_utc':start,'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'sha256':hashlib.sha256(data).hexdigest()}
    return data,meta


def collect(download=False):
    STORE.mkdir(parents=True,exist_ok=True)
    path = STORE/'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    needs_network = any(not (STORE/f'{s}.html').exists() for s in SEASONS)
    if needs_network:
        if not download: raise FileNotFoundError('Missing reference HTML: run python scrape_standings.py --download explicitly.')
        robots, meta = get('https://en.wikipedia.org/robots.txt')
        (STORE/'robots.txt').write_bytes(robots)
        manifest['robots'] = meta
        policy = urllib.robotparser.RobotFileParser()
        policy.parse(robots.decode('utf-8-sig').splitlines())
    tables = []
    for season in SEASONS:
        url = f'https://en.wikipedia.org/wiki/{season[:4]}%E2%80%93{season[-2:]}_Premier_League'
        file = STORE/f'{season}.html'
        if not file.exists():
            if not all(policy.can_fetch(a,url) for a in [AGENT,'ChatGPT-User']): raise PermissionError(f'Robots disallow {url}')
            data,meta = get(url)
            soup = BeautifulSoup(data,'html.parser')
            if not soup.select_one('table'): raise ValueError('No HTML tables')
            license_links = [a.get('href','') for a in soup.select('a[href]') if 'Creative Commons' in a.get_text()]
            if not any('Attribution-ShareAlike_4.0' in x or 'by-sa/4.0' in x for x in license_links): raise ValueError('Expected CC BY-SA attribution not found')
            meta.update({'license':LICENSE,'attribution':f'Wikipedia contributors, {season} Premier League; extracted standings; column normalization and team-name mapping applied','license_links':license_links})
            file.write_bytes(data)
            manifest[season] = meta
            path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            time.sleep(1)  # Respectful fixed delay between five page requests; not job polling.
        if season not in manifest or hashlib.sha256(file.read_bytes()).hexdigest()!=manifest[season]['sha256']: raise ValueError(f'HTML provenance mismatch {season}')
        soup = BeautifulSoup(file.read_bytes(),'html.parser')
        candidates = []
        expected = ['Pos','Team','Pld','W','D','L','GF','GA','GD','Pts']
        for table in soup.select('table'):
            rows = table.select('tr')
            if rows and [c.get_text(' ',strip=True) for c in rows[0].find_all(['th','td'],recursive=False)][:10] == expected:
                candidates.append(table)
        if len(candidates)!=1: raise ValueError(f'Expected exactly one league table: {season}, found {len(candidates)}')
        records = []
        for tr in candidates[0].select('tr')[1:]:
            cells = tr.find_all(['th','td'],recursive=False)
            if len(cells)<10: continue
            link = cells[1].find('a')
            if link is None: raise ValueError('Missing team link')
            name = link.get_text(' ',strip=True)
            values = []
            for cell in cells[2:10]:
                for sup in cell.select('sup'): sup.decompose()
                text = cell.get_text(' ',strip=True).replace('−','-').replace('–','-')
                values.append(int(''.join(text.split())))
            records.append(dict(zip(['played','wins','draws','losses','gf','ga','gd','points'],values),season=season,team=name,source_url=url,license=LICENSE))
        if len(records)!=20: raise ValueError(f'{season}: expected 20 teams, got {len(records)}')
        tables.extend(records)
    result = pd.DataFrame(tables)
    assert not result.duplicated(['season', 'team']).any()
    assert (result.played == result.wins + result.draws + result.losses).all()
    assert (result.gd == result.gf - result.ga).all()
    assert result[['played', 'wins', 'draws', 'losses', 'gf', 'ga', 'points']].ge(0).all().all()
    return result


def compare_fixtures(matches):
    """Compare full-time scores by ordered team pair; matrix contains no dates."""
    records = []
    for season in SEASONS:
        soup = BeautifulSoup((STORE/f'{season}.html').read_bytes(), 'html.parser')
        tables = [t for t in soup.select('table') if t.select('tr') and t.select('tr')[0].get_text(' ', strip=True).startswith('Home \\ Away')]
        if len(tables) != 1: raise ValueError(f'{season}: ambiguous results matrix')
        rows = tables[0].select('tr')
        headers = rows[0].find_all(['th','td'], recursive=False)[1:]
        if len(headers) != 20: raise ValueError('Expected 20 away columns')
        identity = {}
        body = []
        for tr in rows[1:]:
            cells = tr.find_all(['th','td'], recursive=False)
            if len(cells) != 21: continue
            link = cells[0].find('a', href=True)
            if link is None: raise ValueError('Missing matrix row identity')
            name = link.get_text(' ', strip=True)
            team = ALIASES.get(name, name+' FC')
            identity[link['href'].split('/wiki/')[-1]] = team
            body.append((team, cells[1:]))
        if len(body) != 20 or len(identity) != 20: raise ValueError('Expected 20 unique home teams')
        away_teams = []
        for header in headers:
            link = header.find('a', href=True)
            if link is None: raise ValueError('Missing away identity')
            away_teams.append(identity[link['href'].split('/wiki/')[-1]])
        for home, cells in body:
            for away, cell in zip(away_teams, cells):
                for sup in cell.select('sup'): sup.decompose()
                text = cell.get_text(' ', strip=True)
                if home == away:
                    if re.search(r'\d', text): raise ValueError('Score on matrix diagonal')
                    continue
                score = re.fullmatch(r'\s*(\d+)\s*[–−-]\s*(\d+)\s*', text)
                if score is None: raise ValueError(f'Invalid score {season} {home} {away}: {text!r}')
                records.append({'season':season, 'home_team':home, 'away_team':away, 'reference_home_goals':int(score[1]), 'reference_away_goals':int(score[2])})
    ref = pd.DataFrame(records)
    keys = ['season','home_team','away_team']
    compared = matches.merge(ref, on=keys, how='outer', validate='one_to_one', indicator=True)
    compared['scores_agree'] = ((compared['_merge']=='both') & (compared.home_goals==compared.reference_home_goals) & (compared.away_goals==compared.reference_away_goals))
    compared.to_csv(OUT/'fixture_source_comparison.csv', index=False)
    result = {'rows':len(compared), 'matched_scores':int(compared.scores_agree.sum()), 'unmatched_keys':int((compared['_merge']!='both').sum()), 'scope':'Full-time scores by season and ordered home-away pair; dates and kickoff times NOT verified; reference never used in ML'}
    (OUT/'fixture_source_comparison_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    if not compared.scores_agree.all() or len(compared)!=1900: raise ValueError('Fixture comparison failed; inspect CSV')


def run(download=False):
    reference = collect(download)
    _,matches,_ = clean()
    records=[]
    known=set(matches.home_team)|set(matches.away_team)
    for r in reference.itertuples(index=False):
        team=ALIASES.get(r.team,r.team+' FC')
        if team not in known: raise ValueError(f'Unmapped team {r.team!r} => {team!r}')
        games=matches[(matches.season==r.season)&((matches.home_team==team)|(matches.away_team==team))]
        gf=ga=w=d=l=0
        for g in games.itertuples(index=False):
            a,b=(g.home_goals,g.away_goals) if g.home_team==team else (g.away_goals,g.home_goals)
            gf+=a; ga+=b; w+=int(a>b); d+=int(a==b); l+=int(a<b)
        calculated={'played':len(games),'wins':w,'draws':d,'losses':l,'gf':gf,'ga':ga,'gd':gf-ga,'points':3*w+d}
        row={'season':r.season,'reference_team':r.team,'team':team}
        for field,value in calculated.items():
            row[f'calculated_{field}']=value; row[f'reference_{field}']=getattr(r,field); row[f'delta_{field}']=value-getattr(r,field)
        row['match_stats_agree']=all(row[f'delta_{x}']==0 for x in calculated if x!='points')
        deductions = {('2023-24', 'Everton FC'): 8, ('2023-24', 'Nottingham Forest FC'): 4}
        expected_deduction = deductions.get((r.season, team), 0)
        row['expected_deduction'] = expected_deduction
        row['points_reconciled'] = row['delta_points'] == expected_deduction
        row['points_note'] = f'Administrative deduction of {expected_deduction} points; verified in 2023-24 article notes' if expected_deduction else ''
        records.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    reference.to_csv(OUT/'reference_standings.csv',index=False)
    compared=pd.DataFrame(records)
    compared.to_csv(OUT/'source_comparison.csv',index=False)
    summary={'reference':'Wikipedia contributors; CC BY-SA 4.0; see source URLs and HTML manifest','scope':'100 team-season aggregate standings, not match-by-match validation; no reference data used for model fitting or features','rows':len(compared),'matching_match_stat_rows':int(compared.match_stats_agree.sum()),'point_discrepancies':compared.loc[compared.delta_points!=0,['season','team','calculated_points','reference_points','delta_points']].to_dict('records'),'unresolved_match_stat_discrepancies':int((~compared.match_stats_agree).sum()), 'points_reconciled_rows':int(compared.points_reconciled.sum()), 'deduction_evidence':'2023-24 article narrative and league-table notes explicitly state Everton eight points, Nottingham Forest four points; archived HTML retained'}
    (OUT/'source_comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (STORE/'ATTRIBUTION.md').write_text('# Attribution and changes\n\nWikipedia contributors, season Premier League articles. Source URLs, retrieval times, hashes and page license evidence: manifest.json. Text/table extraction under CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/. Changes: selected league tables, normalized columns and explicit team mapping; derived comparisons stored separately. OpenFootball primary snapshot remains CC0. Reference content is not used to train ML models. No endorsement implied. Full HTML kept as retrieval evidence, including its own attribution links.\n',encoding='utf-8')
    compare_fixtures(matches)
    print(json.dumps(summary,indent=2))
    if not compared.match_stats_agree.all() or not compared.points_reconciled.all(): raise ValueError('Unresolved cross-source discrepancies: inspect source_comparison.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--download',action='store_true'); run(p.parse_args().download)
