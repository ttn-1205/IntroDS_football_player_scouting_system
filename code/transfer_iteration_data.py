"""Prepare strict and expanded cohorts without overwriting the original study."""
import pandas as pd
import numpy as np
from transfer_history import main as reconstruct, save, OUT, old

ROOT=OUT/'iteration_2'


def prepare():
    audit=[]
    def documented(pid,club,day,origin,away):
        team,spell=origin
        start=old.parse_day(spell.get('startDate'))
        end=old.parse_day(spell.get('endDate'))
        count=pd.to_numeric(spell.get('appearances'),errors='coerce')
        # The caller rejects uncertain and ambiguous spell starts before this check.
        if pd.isna(count):
            reason='unknown count'
        elif count<3:
            reason='reported below three'
        elif not (start and end and start<=end<day):
            reason='completion before arrival unconfirmed'
        elif team==club or spell.get('hasUncertainData') or str(spell.get('participantId'))!=str(pid):
            reason='identity or uncertainty'
        else:
            reason='documented'
        audit.append(dict(event_id=f'{pid}/{club}/{day}',origin=team,start=start,end=end,
                          verified=away,reported=count,reason=reason))
        return reason=='documented'

    reconstruct(documented)
    a=pd.DataFrame(audit)
    y=pd.read_csv(ROOT/'data_audit/outcomes.csv')
    previous=pd.read_csv(OUT/'data_audit/outcomes.csv').query("target=='T1'").set_index('event_id')
    y['extra']=~y.event_id.isin(previous.index)
    strict=y[~y.extra].set_index('event_id')
    assert strict.index.is_unique and set(strict.index)==set(previous.index)
    np.testing.assert_allclose(strict.loc[previous.index,'rating'],previous.rating)
    a['retained']=a.event_id.isin(y.event_id)
    assert set(a.loc[a.retained,'event_id'])==set(y.loc[y.extra,'event_id'])
    assert a.loc[a.retained,'reason'].eq('documented').all()
    save(a,'iteration_2/data_audit/returns')
    print(a.groupby(['reason','retained']).size())

    w=pd.read_csv(ROOT/'feature_engineering/windows.csv')
    short=w.query("window=='d180'").set_index('event_id')
    long=w.query("window=='d365'").set_index('event_id').loc[short.index]
    fallback=short.copy()
    use=short.P_role.eq('unknown') & long.P_role.ne('unknown')
    cols=['P_role','benchmark','reference_n']+[k for k in w if k.startswith('R_')]
    fallback.loc[use,cols]=long.loc[use,cols]
    fallback['P_fallback']=use.astype(int)
    short['P_fallback']=0
    for code,frame in [('short',short),('fallback',fallback)]:
        cases=y.merge(frame.reset_index(),on='event_id',validate='one_to_one')
        # Limit historical medians to earlier eligible events from the same cohort.
        cases=cases[cases.archive_days>=180].copy()
        for cohort in ('R1','R2'):
            sub=cases if cohort=='R2' else cases[~cases.extra]
            dated=sub.sort_values('maturity')
            ref=dated.rating.expanding().median().to_numpy()
            n=dated.maturity.searchsorted(cases.arrival,side='right')
            cases[cohort+'_n']=n
            cases[cohort+'_median']=np.where(n,ref[n-1],np.nan)
        print(code,cases.groupby(['season','extra']).agg(n=('rating','size'),
              role=('P_role',lambda s:s.ne('unknown').sum()),context=('R_rated','count')))
        save(cases,'iteration_2/'+code)


if __name__=='__main__':
    prepare()
