"""Reconstruct arrival-time evidence for the historical transfer study."""
from collections import Counter
from datetime import timedelta
from functools import lru_cache
import numpy as np
import pandas as pd
import run_five_match_transfer as old
from gap_features import measure, SIGNALS, ACTIONS, OUT as GAP
from run_new_database_models import rollup, coach_style, average

from pipeline_paths import TRANSFER_RUN as OUT
TARGETS = dict(T1=(5,180), T2=(3,90), T3=(3,180), T4=(5,90))
WINDOWS = ('d365','d180','d90','m10','m5','m3')


def save(frame, name):
    path = OUT / (name + '.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def player_block(rows):
    mins = [p['minutes'] for p in rows if p['minutes'] is not None]
    ratings = [p['rating'] for p in rows if p['rating'] is not None]
    roles = Counter(p['role'] for p in rows if p['starter'] and p['role'])
    role = min(roles, key=lambda k: (-roles[k], k), default='unknown')
    info = dict(apps=len(rows), minutes=sum(mins) if mins else None,
                starts=sum(p['starter'] for p in rows), role=role,
                rating=average(ratings), spread=np.std(ratings) if ratings else None,
                avg_minutes=average(mins), start_share=average([int(p['starter']) for p in rows]))
    for key in ACTIONS:
        known = [(p['actions'][key],p['minutes']) for p in rows if p['minutes'] and key in p['actions']]
        info[key] = (90*sum(v for v,m in known)/sum(m for v,m in known)
                     if known and len(known)>=.7*len(rows) else None)
    return info


def main(documented_return=None):
    expanded = documented_return is not None
    prefix = 'iteration_2/' if expanded else ''
    data = old.read_gzip('match_observations.json.gz')
    careers = old.read_gzip('career_spells.json.gz')
    raw = pd.read_csv(GAP/'actions.csv.gz')
    actions = {(r.match,r.player): {k:v for k,v in zip(ACTIONS,r[4:]) if pd.notna(v)}
               for r in raw.itertuples(index=False)}
    for match in data['matches']:
        for team in match['sides']:
            for p in team['players']:
                p['actions'] = actions.get((match['id'],p['id']),{})
    catalogue = old.catalogued_matches(data)
    schedule, standings, details, playing = catalogue
    teams, _, leagues, positions = rollup(data['matches'])
    del _
    start = min(g['day'] for g in details.values())
    for seq in list(teams.values())+list(playing.values()):
        seq.sort(key=lambda g:g['day'])

    @lru_cache(None)
    def reference(day, league, role):
        for source in (leagues[league,role], positions[role]):
            ref = sorted(v for d,v in source if day-timedelta(days=730)<=d<day)
            if len(ref)>=20:
                return ref
        return []

    @lru_cache(None)
    def context(club, day, league, role, days):
        lower = day-timedelta(days=days)
        games = [g for g in teams[club] if lower<=g['day']<day and len(g['xi'])==11]
        results = [(p,g) for d,p,g in standings[club] if lower<=d<day]
        out = dict(T_games=len(games), T_points=average(p for p,g in results),
                   T_gd=average(g for p,g in results), T_league=league,
                   T_rating=average(p['rating'] for g in games for p in g['players'] if p['starter']))
        out.update({'C_'+k:v for k,v in coach_style(games,day).items()})
        ref = reference(day,league,role)
        if expanded:
            out['reference_n'] = len(ref)
        if ref:
            m = measure(games,role,ref)
            for key in ('rated','rating','W2','W3','main_share','options','role_usage','spread',*SIGNALS.get(role,())):
                out['R_'+key] = m.get(key)
        return out

    frames, audits = [], []
    for label,(k,h) in TARGETS.items():
        if expanded and label != 'T1':
            continue
        x, rejected, counts = old.build_cases(data,careers,count=k,horizon=timedelta(days=h),
                                              catalogue=catalogue,documented_return=documented_return)
        if label=='T1':
            previous = pd.read_csv(old.OUT/'cases_return_gap_5.csv').set_index('event_id')
            check = x[x.return_away_apps.fillna(5)>=5].set_index('event_id')
            assert set(previous.index)==set(check.index)
            np.testing.assert_allclose(previous.rating,check.loc[previous.index,'rating'])
        reported = pd.to_numeric(rejected.reported_apps,errors='coerce')
        rejected.loc[rejected.verified_away.notna(),'spell_evidence']='unknown'
        rejected.loc[reported.between(0,2),'spell_evidence']='low reported participation'
        rejected.loc[reported.ge(3),'spell_evidence']='reported 3+ but unverified in archive'
        save(rejected,prefix+'data_audit/rejected_'+label)
        audits.append(dict(target=label,retained=len(x),**counts))
        x['target']=label
        x['starts']=x['starts_out_of_five' if k==5 else 'starts_out_of_three']
        frames.append(x)
    save(pd.DataFrame(audits),prefix+'data_audit/attrition')
    all_cases = pd.concat(frames,ignore_index=True)
    base, windows = [], []
    for r in all_cases.drop_duplicates('event_id').itertuples():
        day, club, league = r.arrival,r.destination_club,r.destination_league
        prior = [p for p in playing[r.player_id] if day-timedelta(days=365)<=p['day']<day]
        origin_seen = any(day-timedelta(days=365)<=d<day for d,*_ in schedule[r.origin_club])
        base.append(dict(event_id=r.event_id,archive_days=(day-start).days,origin_seen=origin_seen,
                         season=day.year-int(day.month<7),month=day.month,
                         period='summer' if day.month in (6,7,8,9) else 'winter' if day.month in (1,2) else 'other'))
        for code in (('d365','d180') if expanded else WINDOWS):
            n=int(code[1:])
            hist = ([p for p in prior if p['day']>=day-timedelta(days=n)] if code[0]=='d'
                    else [p for p in prior if p['rating'] is not None][-n:])
            block = player_block(hist)
            block['age']=r.age
            block['last_days']=(day-hist[-1]['day']).days if hist else None
            block['span_days']=(day-hist[0]['day']).days if hist else None
            ref=reference(day,league,block['role'])
            for duration in ([180,90] if code=='d90' else [180]):
                features=context(club,day,league,block['role'],duration)
                windows.append(dict(event_id=r.event_id,window=code if duration==180 else 'all90',
                                    benchmark=average(ref),**{'P_'+k:v for k,v in block.items()},**features))
    outcomes=[]
    for r in all_cases.itertuples():
        ids=set(map(int,r.match_ids.split(',')))
        selected=[p for p in playing[r.player_id] if p['fixture'] in ids and p['club']==r.destination_club]
        assert len(selected)==TARGETS[r.target][0] and all(r.arrival<=p['day']<r.maturity for p in selected)
        mins=[p['minutes'] for p in selected]
        total=sum(mins) if None not in mins else None
        outcomes.append((total,np.average([p['rating'] for p in selected],weights=mins) if total else None))
    all_cases[['minutes','weighted']]=outcomes
    keep='event_id player_id player origin_club destination_club arrival maturity target match_ids starts minutes weighted rating return_away_apps'.split()
    cases=all_cases[keep].merge(pd.DataFrame(base),validate='many_to_one')
    cases.rating=cases.rating.round(12)
    save(cases,prefix+'data_audit/outcomes')
    save(pd.DataFrame(windows),prefix+'feature_engineering/windows')
    print(pd.DataFrame(audits).to_string(index=False))


if __name__=='__main__':
    main()
