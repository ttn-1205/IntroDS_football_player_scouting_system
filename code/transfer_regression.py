"""Historical transfer regressions. Run after transfer_history.py and transfer_eda.py."""
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score
from threadpoolctl import threadpool_limits
from transfer_eda import read
from transfer_history import save, WINDOWS, TARGETS

MODELS=dict(OLS=LinearRegression,Ridge=Ridge,Tree=DecisionTreeRegressor,
            KNN=KNeighborsRegressor,SVR=SVR,Forest=RandomForestRegressor,
            Boost=HistGradientBoostingRegressor)
GRIDS=dict(OLS=[{}], Ridge=[dict(alpha=a) for a in [.1,1,10,100,1000,10000]],
    Tree=[dict(max_depth=d,min_samples_leaf=m) for d,m in product([3,6,12],[10,40])],
    KNN=[dict(n_neighbors=k,weights=w) for k,w in product([10,40,100],['uniform','distance'])],
    SVR=[dict(C=c,epsilon=e) for c,e in product([.05,.25,1],[.1,.25])],
    Forest=[dict(min_samples_leaf=m,max_features=f) for m,f in product([1,5,20],[.5,1.])],
    Boost=[dict(max_leaf_nodes=l,l2_regularization=a) for l,a in product([5,15,31],[1,10])])
REMOVE=['P_starts','P_avg_minutes','P_minutes']


def split(frame,years,stage):
    year=2024 if stage=='validation' else 2025
    train=frame[(frame.season>=2025-years)&(frame.maturity<=f'{year}-07-01')]
    test=frame[(frame.season==year)&(frame.maturity<=f'{year+1}-07-01')]
    assert train.maturity.max()<=test.arrival.min() and set(train.event_id).isdisjoint(test.event_id)
    return train,test


def design(train,test,groups='PTRC',reduced=True):
    columns=[k for k in train if k[:2] in [g+'_' for g in groups] and not (reduced and k in REMOVE)]
    cat=[k for k in columns if k in ('P_role','T_league','C_coach_formation')]
    num=[k for k in columns if k not in cat and train[k].notna().any()]
    med=train[num].median()
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    encoder.fit(train[cat].fillna('unknown'))
    # One reference level per factor. Preserve an unseen-category fallback.
    mask=np.concatenate([np.arange(len(c))>0 for c in encoder.categories_])
    def matrix(f):
        onehot=encoder.transform(f[cat].fillna('unknown'))[:,mask]
        blocks=[f[num].fillna(med),f[num].isna().astype(float).add_suffix('_missing'),
                pd.DataFrame(onehot,index=f.index,columns=encoder.get_feature_names_out(cat)[mask])]
        return pd.concat(blocks,axis=1).astype(float)
    a,b=matrix(train),matrix(test)
    a=a.loc[:,a.nunique()>1]
    a=a.T.drop_duplicates().T
    scaler=StandardScaler().fit(a)
    return scaler.transform(a),scaler.transform(b[a.columns]),a.columns


def score(y,p,threshold=6.5):
    y,p=np.asarray(y),np.asarray(p)
    actual,flag=y>threshold,p>threshold
    tn,fp,fn,tp=confusion_matrix(actual,flag,labels=[False,True]).ravel()
    err=p-y
    recall=tp/(tp+fn) if tp+fn else np.nan
    specificity=tn/(tn+fp) if tn+fp else np.nan
    return dict(n=len(y),mae=np.abs(err).mean(),rmse=np.mean(err**2)**.5,bias=err.mean(),
        r2=1-np.mean(err**2)/y.var() if y.var()>0 else np.nan,
        rho=spearmanr(p,y).statistic if np.ptp(p)>1e-10 and np.ptp(y)>0 else np.nan,
        actual_sd=y.std(),pred_sd=p.std(),minimum=p.min(),maximum=p.max(),
        positive=actual.mean(),rejected=1-flag.mean(),tn=tn,fp=fp,fn=fn,tp=tp,
        macro_f1=f1_score(actual,flag,labels=[False,True],average='macro',zero_division=0),
        precision=tp/(tp+fp) if tp+fp else np.nan,recall=recall,specificity=specificity,
        balanced=(recall+specificity)/2,auc=roc_auc_score(actual,p) if len(set(actual))==2 else np.nan)


def fit(name,params,train,test,mat):
    a,b,cols=mat
    y=train.rating.to_numpy()
    if name=='Mean':
        return np.full(len(test),y.mean()),None
    if name=='Prior':
        return test.P_rating.fillna(y.mean()).to_numpy(),None
    seed=dict(random_state=42) if name in ('Tree','Boost','Forest') else {}
    model=MODELS[name](**seed,**params).fit(a,y)
    return model.predict(b),pd.Series(model.coef_,index=cols) if hasattr(model,'coef_') else None


def main():
    y,w=read()
    def cohort(label='T1',window='d365',history='H2'):
        f=y[y.target==label].merge(w[w.window==window],on='event_id',validate='one_to_one')
        days={'d90':90,'all90':90,'d180':180}.get(window,365)
        if history!='H1':
            f=f[f.archive_days>=days]
        if history=='H3':
            f=f[f.P_apps>0]
        return f
    mainset=cohort()
    grid,results,params,preds,coefs=[],[],{},[],[]
    tr,va=split(mainset,3,'validation')
    mat=design(tr,va)
    for name,options in GRIDS.items():
        rows=[]
        for option in options:
            p,_=fit(name,option,tr,va,mat)
            rows.append(dict(model=name,parameters=json.dumps(option),**score(va.rating,p)))
        best=min(rows,key=lambda r:r['mae'])
        params[name]=json.loads(best['parameters'])
        for row in rows:
            row['selected']=row is best
        grid.extend(rows)
    save(pd.DataFrame(grid),'model_grid_search/validation')
    for stage in ('validation','test'):
        tr,te=split(mainset,3,stage)
        mat=design(tr,te)
        for name in ['Mean','Prior',*MODELS]:
            for variant in (['fixed'] if name in ('Mean','Prior','OLS') else ['default','tuned']):
                p,coef=fit(name,params[name] if variant=='tuned' else {},tr,te,mat)
                results.append(dict(stage=stage,model=name,variant=variant,train=len(tr),**score(te.rating,p)))
                if variant!='default' and coef is not None:
                    coefs.append(coef.rename(name+'_'+stage))
                if stage=='test':
                    key=name+' default' if variant=='default' else name
                    preds.append(te.assign(model=key,prediction=p))
    summary=pd.DataFrame(results)
    save(summary,'chronological_evaluation/models')
    save(pd.concat(coefs,axis=1).rename_axis('feature').reset_index(),'eda/coefficients')
    chosen=summary[summary.stage=='validation']
    for metric,idx in [('MAE',chosen.mae.idxmin()),('macro F1',chosen.macro_f1.idxmax())]:
        print(metric,chosen.loc[idx,'model'],chosen.loc[idx,'variant'])
    predictions=pd.concat(preds,ignore_index=True)
    save(predictions[['model','event_id','player','arrival','period','P_role','P_apps','rating','prediction','benchmark']],
         'threshold_evaluation/predictions')
    groups=[]
    for name,g in predictions.groupby('model'):
        g=g.assign(history=np.where(g.P_apps>0,'observed','unobserved'),
                   exposure=pd.cut(g.minutes,[0,90,180,np.inf],right=False).astype(str))
        for key in ['history','period','T_league','P_role','exposure']:
            for value,part in g.groupby(key):
                groups.append(dict(model=name,group=key,value=value,**score(part.rating,part.prediction)))
        for limit in [90,180]:
            part=g[g.minutes>=limit]
            groups.append(dict(model=name,group='minimum minutes',value=limit,**score(part.rating,part.prediction)))
        part=g.dropna(subset=['benchmark'])
        ref=part.benchmark.to_numpy()
        for label,s in [('A paired',score(part.rating,part.prediction)),
                        ('B relative',score(part.rating,part.prediction,ref)),
                        ('C residual',score(part.rating-ref,part.prediction-ref,0))]:
            groups.append(dict(model=name,group='benchmark',value=label,**s))
    save(pd.DataFrame(groups),'threshold_evaluation/subgroups')
    # Freeze two contrasting families and their main-study settings for every sensitivity.
    checks=[]
    def evaluate(kind,setting,frame,years=3,groups='PTRC',reduced=True):
        for stage in ('validation','test'):
            tr,te=split(frame,years,stage)
            mat=design(tr,te,groups,reduced)
            for name in ['Ridge','Boost']:
                p,_=fit(name,params[name],tr,te,mat)
                row=dict(study=kind,setting=setting,stage=stage,model=name,train=len(tr))
                checks.append(dict(**row,**score(te.rating,p)))
                if kind=='target':
                    for period,mask in te.groupby('period').indices.items():
                        checks.append(dict(**{**row,'study':'target_'+period},**score(te.rating.iloc[mask],p[mask])))
                if kind=='history' and setting=='H2':
                    known=te.P_apps.to_numpy()>0
                    checks.append(dict(**{**row,'setting':'H2 on H3'},**score(te.rating.to_numpy()[known],p[known])))
    for g in ['P','TRC','PT','PR','PC','PTR','PTC','PRC','PTRC']:
        evaluate('ablation',g,mainset,groups=g)
    evaluate('redundancy','full',mainset,reduced=False)
    for years in [2,3,4]:
        evaluate('seasons',str(years),mainset,years)
    for history in ['H1','H2','H3']:
        evaluate('history',history,cohort(history=history),4)
    for window in [*WINDOWS,'all90']:
        frame=cohort(window=window)
        evaluate('lookback',window,frame)
        if window in ('d90','d180','all90'):
            evaluate('paired_lookback',window,frame[frame.archive_days>=365])
    for label in TARGETS:
        evaluate('target',label,cohort(label))
    evaluate('joint','T2 all90',cohort('T2','all90'))
    evaluate('weight','minutes',mainset.dropna(subset=['weighted']).assign(rating=lambda a:a.weighted.round(12)))
    save(pd.DataFrame(checks),'chronological_evaluation/sensitivity')
    print(summary.query("stage=='test'")[['model','variant','train','n','mae','macro_f1','rejected','pred_sd']].round(4).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
