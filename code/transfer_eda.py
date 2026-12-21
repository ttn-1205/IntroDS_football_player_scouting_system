"""Historical EDA. Use the initial development fit for design diagnostics."""
import numpy as np
import pandas as pd
from transfer_history import OUT, save

def read():
    outcomes=pd.read_csv(OUT/'data_audit/outcomes.csv')
    features=pd.read_csv(OUT/'feature_engineering/windows.csv')
    assert not features.duplicated(['event_id','window']).any()
    assert not outcomes.duplicated(['event_id','target']).any()
    return outcomes,features

def numeric_audit(x,tag):
    z=x.fillna(x.median()).dropna(axis=1,how='all')
    z=z.loc[:,z.nunique()>1]
    z=(z-z.mean())/z.std()
    values=z.to_numpy()
    vif=[]
    for i,name in enumerate(z):
        a=np.delete(values,i,axis=1)
        b=values[:,i]
        residual=b-a@np.linalg.lstsq(a,b,rcond=None)[0]
        vif.append(dict(feature=name,vif=b@b/(residual@residual) if residual@residual>1e-12 else np.inf))
    v=pd.DataFrame(vif).sort_values('vif',ascending=False)
    save(v,'eda/vif_'+tag)
    return dict(design=tag,columns=len(z.columns),rank=np.linalg.matrix_rank(values),
                condition=np.linalg.cond(values),largest_vif=v.vif.max())

def main():
    y,w=read()
    t=y.query("target=='T1'").merge(w,on='event_id')
    summary=t.groupby(['window','period']).agg(n=('rating','size'),missing=('P_rating',lambda a:a.isna().mean()),
        apps=('P_apps','median'),span=('P_span_days','median'),known_role=('P_role',lambda a:(a!='unknown').mean()))
    save(summary.reset_index(),'eda/history')
    u=t.query("window=='d365'")
    for key in ['season','period','P_role','T_league','starts','origin_seen','month']:
        tab=u.groupby(key).agg(n=('rating','size'),mean=('rating','mean'),sd=('rating','std'),
            positive=('rating',lambda a:(a>6.5).mean()),missing=('P_rating',lambda a:a.isna().mean()),
            prior=('P_rating','mean'),age=('P_age','mean'))
        save(tab.reset_index(),'eda/by_'+key)
    save(u.groupby('player_id').size().value_counts().rename_axis('moves').reset_index(name='players'),'eda/repeats')
    fit=u[(u.archive_days>=365)&(u.maturity<='2024-07-01')]
    x=fit.filter(regex='^[PTRC]_')
    save(pd.DataFrame(dict(feature=x.columns,missing=x.isna().mean(),unique=x.nunique(),
         mode_share=x.apply(lambda a:a.value_counts(dropna=False,normalize=True).max()),
         zeros=x.eq(0).sum())),'eda/predictors')
    x=x.select_dtypes('number')
    save(x.corrwith(fit.rating).rename('correlation').rename_axis('feature').reset_index(),'eda/association')
    for method in ['pearson','spearman']:
        corr=x.corr(method,min_periods=30)
        save(corr.reset_index(),'eda/'+method)
        size=230+len(corr)*20
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" font-family="Arial" font-size="12">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="10" y="20">{method.title()} · blue positive · red negative · grey insufficient or constant · hover for values</text>']
        for i,key in enumerate(corr):
            at=214+i*20
            svg.extend([f'<text x="196" y="{at}" text-anchor="end">{key}</text>',
                        f'<text transform="translate({at} 196) rotate(-90)">{key}</text>'])
            for j,v in enumerate(corr[key]):
                color='grey' if pd.isna(v) else ('#005991' if v>=0 else '#b02b20')
                alpha=0.23 if pd.isna(v) else abs(v)
                svg.append(f'<rect x="{200+i*20}" y="{200+j*20}" width="19" height="19" fill="{color}" opacity="{alpha}"><title>{key} / {corr.index[j]} {v:.3f}</title></rect>')
        (OUT/f'eda/{method}.svg').write_text(''.join(svg)+'</svg>',encoding='utf-8')
    diag=pd.DataFrame([numeric_audit(x,'full'),numeric_audit(x.drop(columns=['P_starts','P_avg_minutes','P_minutes']),'reduced')])
    save(diag,'eda/condition')
    compare=y.pivot(index='event_id',columns='target',values='rating')
    stats=[]
    for label,g in y.groupby('target'):
        both=compare[['T1',label]].dropna()
        stats.append(dict(target=label,n=len(g),mean=g.rating.mean(),sd=g.rating.std(),pass_rate=(g.rating>6.5).mean(),
            paired=len(both),flips=((both.iloc[:,0]>6.5)!=(both.iloc[:,1]>6.5)).sum(),
            below90=(g.minutes<90).sum(),below180=(g.minutes<180).sum(),unknown_minutes=g.minutes.isna().sum(),
            weighted_flip=((g.weighted.round(12)>6.5)!=(g.rating>6.5))[g.weighted.notna()].mean()))
    save(pd.DataFrame(stats),'eda/targets')
    print(diag.to_string(index=False),pd.DataFrame(stats).to_string(index=False),sep='\n')
    print(u.groupby(['season','period']).size().unstack())
    print(pd.read_csv(OUT/'data_audit/rejected_T1.csv').spell_evidence.value_counts())
    print(pd.read_csv(OUT/'eda/vif_full.csv').head(9))
    print(x.isna().mean().sort_values().tail(10))

if __name__=='__main__':
    main()
