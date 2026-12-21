"""Check evidence boundaries and exported scores. Plot matched test decisions."""
from xml.etree import ElementTree
import numpy as np
import pandas as pd
from transfer_iteration_data import ROOT
from transfer_regression import split


def read(name):
    return pd.read_csv(ROOT/(name+'.csv'))


def verify(data,row,cut=6.5):
    a=data.rating.to_numpy()>cut
    b=data.prediction.to_numpy()>cut
    tn,fp,fn,tp=[int(v.sum()) for v in (~a&~b,~a&b,a&~b,a&b)]
    assert [row.tn,row.fp,row.fn,row.tp]==[tn,fp,fn,tp]
    assert row.n==len(data) and data.event_id.is_unique
    assert np.isclose(row.mae,(data.rating-data.prediction).abs().mean())
    f1=sum(n/max(1,2*n+fp+fn) for n in (tp,tn))
    assert np.isclose(row.macro_f1,f1)


def plot(test):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="445" font-family="Arial" fill="#173449">',
         '<rect width="940" height="445" fill="white"/>',
         '<text x="24" y="36" font-size="23" font-weight="bold">Which signings did the 6.5 filter reject?</text>',
         '<text x="24" y="65">Same 584 arrivals and model settings · 2025/26 · each mark represents a count of players</text>',
         '<text x="290" y="108" fill="#006b64">Correctly rejected (of 177)</text>',
         '<text x="600" y="108" fill="#ac4526">Incorrectly rejected (of 407)</text>']
    for j,(key,label) in enumerate([('Forest-5','Random forest'),('Boost-1','Histogram boosting'),('Ridge-5','Ridge')]):
        for i,method in enumerate(['I1','I2']):
            row=test[(test.id==key)&(test.scheme==method)].iloc[0]
            y=145+88*j+i*33
            if not i:
                svg.append(f'<text x="24" y="{y}" font-weight="bold">{label}</text>')
            svg.append(f'<text x="190" y="{y}">{"Weighted" if i else "Standard"}</text>')
            for x,val,color in [(290,row.tn,'#006b64'),(600,row.fn,'#ac4526')]:
                svg.append(f'<rect x="{x}" y="{y-14}" width="{val*2.7}" height="17" fill="{color}"/><text x="{x+val*2.7+6}" y="{y}">{val}</text>')
    svg.append('<text x="24" y="412">Both columns use the same count scale. Weighting changes training influence, not the cutoff.</text></svg>')
    path=ROOT/'filter.svg'
    path.write_text(''.join(svg),encoding='utf8')
    ElementTree.parse(path)


def coverage(x,s):
    rows=[]
    for name,frame in [('short',s),('fallback',x)]:
        for cohort,a in [('R1',frame[~frame.extra]),('R2',frame)]:
            fit,val=split(a.reset_index(),3,'validation')
            refit,test=split(a.reset_index(),3,'test')
            for stage,b in [('fit',fit),('validation',val),('refit',refit),('test',test)]:
                grouped=b.groupby('P_role').agg(n=('rating','size'),role_context=('R_rated','count'),
                    prior_rating=('P_rating','count'),reference=('benchmark','count'),
                    positive=('rating',lambda z:(z>6.5).sum()))
                rows.append(grouped.reset_index().assign(cohort=cohort,history=name,split=stage))
    pd.concat(rows).to_csv(ROOT/'role_coverage.csv',index=False)


def main():
    x=read('fallback').set_index('event_id')
    s=read('short').set_index('event_id')
    assert x.index.is_unique and x.archive_days.ge(180).all()
    invariant=[k for k in x if not k.startswith('R_') and k not in ('P_role','P_fallback','benchmark','reference_n')]
    pd.testing.assert_frame_equal(x[invariant],s[invariant])
    assert (x.P_fallback.eq(1)==(s.P_role.eq('unknown') & x.P_role.ne('unknown'))).all()
    for tag,base in [('R1',x[~x.extra]),('R2',x)]:
        for day,part in x.groupby('arrival'):
            prior=base.loc[base.maturity<=day,'rating']
            assert (part[tag+'_n']==len(prior)).all()
            np.testing.assert_allclose(part[tag+'_median'],prior.median() if len(prior) else np.nan,equal_nan=True)
    p=read('predictions')
    c=read('paired_predictions')
    for frame in [p,c]:
        np.testing.assert_allclose(frame.rating,x.loc[frame.event_id,'rating'])
    test=read('models').query("stage=='test'")
    groups=p.groupby(['id','scheme'])
    assert len(groups)==len(test)
    for row in test.itertuples():
        d=groups.get_group((row.id,row.scheme))
        assert set(d.event_id)==set(x.index[(x.season==2025)&~x.extra])
        verify(d,row)
    for row in read('thresholds').itertuples():
        d=groups.get_group((row.id,row.scheme)).dropna(subset=[row.reference])
        verify(d,row,6.5 if row.rule=='paired fixed' else d[row.reference].to_numpy())
    for row in read('comparisons').itertuples():
        d=c[(c.stage==row.stage)&(c.id==row.id)&(c.variant==row.variant)]
        if row.sample!='all':
            d=d[d.extra==(row.sample=='additional')]
        year=2024 if row.stage=='validation' else 2025
        expected=x[(x.season==year)&(x.maturity<=f'{year+1}-07-01')]
        if row.variant!='R2' or row.sample=='shared':
            expected=expected[~expected.extra]
        elif row.sample=='additional':
            expected=expected[expected.extra]
        assert set(d.event_id)==set(expected.index)
        verify(d,row)
    coverage(x,s)
    plot(test)
    print('Checked',len(p),'main predictions and',len(c),'paired predictions')


if __name__=='__main__':
    main()
