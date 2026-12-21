"""Second historical study. Freeze validation choices before scoring 2025/26."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from transfer_iteration_data import ROOT
from transfer_regression import GRIDS, MODELS, REMOVE, split, design, score

DROP=['T_rating','T_points','R_W3']


def write(rows,name):
    pd.DataFrame(rows).to_csv(ROOT/(name+'.csv'),index=False)


def features(a,b,setting):
    drop=[] if setting=='original' else DROP.copy()
    if setting=='control':
        drop+=['P_role','P_fallback']
    if setting=='F2':
        drop+=['R_W2']
    groups='PTC' if setting in ('F1','control') else 'PTRC'
    train,test,cols=design(a.drop(columns=drop),b.drop(columns=drop),groups)
    assert all(c[:2] in ('P_','T_','R_','C_') for c in cols)
    if setting=='control':
        assert not any(c.startswith(('R_','P_role','P_fallback')) for c in cols)
    return train,test,cols


def diagnostic(frame):
    rows=[]
    tr,_=split(frame,3,'validation')
    for label,remove in [('original',REMOVE),('F3',REMOVE+DROP)]:
        x=tr.filter(regex='^[PTRC]_').select_dtypes('number').drop(columns=remove)
        z=x.fillna(x.median())
        z=z.loc[:,z.nunique()>1]
        z=(z-z.mean())/z.std()
        for name,value in zip(z,np.diag(np.linalg.inv(z.corr()))):
            rows.append(dict(setting=label,feature=name,n=len(z),vif=value,
                             missing=x[name].isna().mean(),condition=np.linalg.cond(z)))
    write(rows,'vif')


def predict(name,params,tr,te,mat,weighted=False):
    if name=='Mean':
        return np.full(len(te),tr.rating.mean())
    if name=='Prior':
        return te.P_rating.fillna(tr.rating.mean()).to_numpy()
    seed={'random_state':42} if name in ('Tree','Forest','Boost') else {}
    model=MODELS[name](**seed,**params)
    kwargs={}
    if weighted:
        labels=tr.rating.gt(6.5)
        kwargs['sample_weight']=(.5/labels.map(labels.value_counts(normalize=True))).to_numpy()
    model.fit(mat[0],tr.rating.to_numpy(),**kwargs)
    return model.predict(mat[1])


def run():
    expanded=pd.read_csv(ROOT/'fallback.csv')
    main=expanded[~expanded.extra]
    short=pd.read_csv(ROOT/'short.csv').query('not extra')
    assert main.event_id.equals(short.event_id)
    diagnostic(main)
    tr,va=split(main,3,'validation')
    mat=features(tr,va,'F3')
    choices={}
    grid=[]
    for name in ['Mean','Prior',*MODELS]:
        for i,params in enumerate([{}]+[v for v in GRIDS.get(name,[]) if v]):
            key=f'{name}-{i}'
            choices[key]=(name,params)
            pred=predict(name,params,tr,va,mat)
            grid.append(dict(id=key,family=name,parameters=json.dumps(params),default=i==0,
                             **score(va.rating,pred)))
    g=pd.DataFrame(grid)
    g['frontier']=[not ((g.mae<=r.mae)&(g.macro_f1>=r.macro_f1)&
                        ((g.mae<r.mae)|(g.macro_f1>r.macro_f1))).any() for r in g.itertuples()]
    g['family_mae']=g.groupby('family').mae.transform('min').eq(g.mae)
    g['family_f1']=g.groupby('family').macro_f1.transform('max').eq(g.macro_f1)
    g['leader_mae']=g.mae.eq(g.mae.min())
    g['leader_f1']=g.macro_f1.eq(g.macro_f1.max())
    frozen=g[g.default|g.frontier|g.family_mae|g.family_f1]
    write(g,'validation')
    print(g[g.frontier][['id','mae','macro_f1']].round(4).to_string(index=False),flush=True)
    # Paired weighting uses exactly the same parameters as I1.
    results,decisions,subgroups,predictions,experiments=[],[],[],[],[]
    for stage in ['validation','test']:
        tr,te=split(main,3,stage)
        mat=features(tr,te,'F3')
        for key in frozen.id:
            name,params=choices[key]
            for scheme in (['I1'] if name in ['KNN','Mean','Prior'] else ['I1','I2']):
                if stage=='validation' and scheme=='I1':
                    continue
                pred=predict(name,params,tr,te,mat,scheme=='I2')
                tag=dict(id=key,scheme=scheme,stage=stage,train=len(tr))
                results.append(dict(**tag,**score(te.rating,pred)))
                if stage=='validation':
                    continue
                data=te[['event_id','player','period','rating','benchmark','reference_n','R1_n','R1_median',
                         'P_role','P_fallback','P_apps','R_rated']].assign(prediction=pred,**tag)
                predictions.append(data)
                for field in ['R1_median','benchmark']:
                    sub=data.dropna(subset=[field])
                    for kind,threshold in [('paired fixed',6.5),('relative',sub[field].to_numpy())]:
                        decisions.append(dict(**tag,reference=field,rule=kind,coverage=len(sub)/len(te),
                                              **score(sub.rating,sub.prediction,threshold)))
                for k,values in [('period',data.period),('prior_apps',data.P_apps.gt(0)),
                                 ('role',np.where(data.P_fallback.eq(1),'fallback',
                                  np.where(data.P_role.eq('unknown'),'unknown','recent')))]:
                    for value,s in data.groupby(values):
                        subgroups.append(dict(**tag,group=k,value=value,**score(s.rating,s.prediction)))
    write(results,'models')
    write(pd.concat(predictions),'predictions')
    write(decisions,'thresholds')
    write(subgroups,'subgroups')
    # Validation MAE selects a fixed configuration per family for paired comparisons.
    paired=[]
    for stage in ('validation','test'):
        for variant in ['control','F1','F2','F3','original','short','R2']:
            frame={'short':short,'R2':expanded}.get(variant,main)
            tr,te=split(frame,3,stage)
            mat=features(tr,te,variant)
            for name in ('Ridge','Boost'):
                key=g.loc[(g.family==name)&g.family_mae,'id'].iloc[0]
                pred=predict(name,choices[key][1],tr,te,mat)
                data=te[['event_id','rating','extra']].assign(prediction=pred,id=key,variant=variant,stage=stage)
                paired.append(data)
                subsets={'all':data}
                if variant=='R2':
                    subsets.update(shared=data[~data.extra],additional=data[data.extra])
                for sample,sub in subsets.items():
                    if len(sub):
                        experiments.append(dict(stage=stage,id=key,variant=variant,sample=sample,
                                                train=len(tr),features=len(mat[2]),**score(sub.rating,sub.prediction)))
    write(pd.concat(paired),'paired_predictions')
    write(experiments,'comparisons')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
