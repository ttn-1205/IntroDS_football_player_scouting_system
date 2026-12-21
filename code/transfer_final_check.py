"""Check the frozen candidate lists and scores directly from saved event predictions."""
import numpy as np
import pandas as pd
from transfer_final_f2 import ROOT, OUT


def read(name):
    return pd.read_csv(OUT/(name+'.csv'))


def main():
    val,test,p=map(read,['validation','test','predictions'])
    raw=pd.read_csv(ROOT/'fallback.csv').query('not extra').set_index('event_id')
    for table in (val,test):
        matched=table[table.scheme!='reference']
        assert matched.groupby('id').scheme.apply(lambda x:sorted(x)==['I1','I2']).all()
        assert matched.groupby('id').parameters.nunique().eq(1).all()
        assert not matched.family.isin(['KNN','Prior','Mean']).any()
    assert set(val.loc[val.refit,'id'])==set(test.id)
    for scheme in ['I1','I2']:
        a=val[val.scheme==scheme]
        assert a.groupby('family').size().to_dict()==dict(OLS=1,Ridge=6,Tree=7,SVR=6,Forest=6,Boost=7)
        for _,b in [('all',a),*a.groupby('family')]:
            prefix='leader' if len(b)==len(a) else 'family'
            assert b.loc[b[prefix+'_mae'],'mae'].item()==b.mae.min()
            assert b.loc[b[prefix+'_f1'],'macro_f1'].item()==b.macro_f1.max()
    old=pd.read_csv(ROOT/'paired_predictions.csv')
    scores=pd.concat([val,test]).set_index(['stage','id','scheme'])
    roles=read('roles').set_index(['stage','id','scheme'])
    for (design,stage,key,scheme),part in p.groupby(['design','stage','id','scheme']):
        cut=2024 if stage=='validation' else 2025
        expected=raw[(raw.season==cut)&(raw.maturity<=f'{cut+1}-07-01')]
        assert part.event_id.is_unique and set(part.event_id)==set(expected.index)
        np.testing.assert_allclose(part.rating,expected.loc[part.event_id,'rating'])
        if key in ('Ridge-5','Boost-1') and scheme=='I1':
            prior=old[(old.stage==stage)&(old.variant==design)&(old.id==key)].set_index('event_id')
            np.testing.assert_allclose(part.prediction,prior.loc[part.event_id,'prediction'],atol=1e-9)
        actual,flag=part.rating>6.5,part.prediction>6.5
        tn,fp,fn,tp=[int(x.sum()) for x in (~actual&~flag,~actual&flag,actual&~flag,actual&flag)]
        metrics=dict(tn=tn,fn=fn,mae=(part.rating-part.prediction).abs().mean(),
                     macro_f1=tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn))
        if design=='F2':
            row=scores.loc[stage,key,scheme]
            assert row.tp==tp and row.fp==fp and len(part)==row.n
            assert row.train==len(raw[(raw.season>=2022)&(raw.maturity<=f'{cut}-07-01')])
        else:
            row=roles.loc[stage,key,scheme]
        for k,v in metrics.items():
            assert np.isclose(row[k if design=='F2' else k+'_F3'],v)
    print('Verified equal grids, leaders, split membership, previous anchors and metrics for',len(p),'predictions.')


if __name__=='__main__':
    main()
