"""Final predeclared F2 comparison, with matched F3 checks. No test-set selection."""
import json
import pandas as pd
from threadpoolctl import threadpool_limits
from transfer_iteration_models import ROOT, features, predict, split, score, MODELS, GRIDS

OUT = ROOT.parent / 'final_f2'
ANCHORS = {'Ridge-5', 'Boost-1'}  # fixed earlier paired study settings
REFERENCE = {'Mean', 'Prior', 'KNN'}


def grid():
    configs = {}
    for family in ['Mean','Prior',*MODELS]:
        seen = []
        for i,params in enumerate([{}]+[p for p in GRIDS.get(family,[]) if p]):
            actual = MODELS[family](**params).get_params() if family in MODELS else {}
            if actual in seen:
                continue
            seen.append(actual)
            configs[f'{family}-{i}'] = (family,params)
    return configs


def schemes(family):
    return ['reference'] if family in REFERENCE else ['I1','I2']


def select(g):
    # Ties: better other metric, then original grid order.
    for flag in ['family_mae','family_f1','leader_mae','leader_f1','frontier']:
        g[flag] = False
    for scheme,block in g.groupby('scheme'):
        for metric,order in [('mae',['mae','macro_f1','id']),('f1',['macro_f1','mae','id'])]:
            ranked = block.sort_values(order,ascending=[metric=='mae',metric=='f1',True])
            g.loc[ranked.drop_duplicates('family').index,'family_'+metric] = True
            if scheme!='reference':
                g.loc[ranked.index[0],'leader_'+metric] = True
        if scheme!='reference':
            for idx,r in block.iterrows():
                dominates = ((block.mae<=r.mae)&(block.macro_f1>=r.macro_f1)&
                             ((block.mae<r.mae)|(block.macro_f1>r.macro_f1)))
                g.loc[idx,'frontier']=not dominates.any()
    eligible = g.default | g.family_mae | g.family_f1 | g.frontier | g.id.isin(ANCHORS)
    # Evaluate exactly the same settings under both schemes, including the other's choices.
    g['refit'] = g.id.isin(g.loc[eligible,'id'])
    return g


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT/'fallback.csv').query('not extra')
    assert data.event_id.is_unique and data.archive_days.ge(180).all()
    configs = grid()
    plan = dict(input='iteration_2/fallback.csv',cohort='R1 H2',features='F2',cutoff=6.5,
                anchors=sorted(ANCHORS),seed=42,years=3,validation=2024,test=2025,
                selection='Separate best MAE and macro F1 per scheme and family. Break ties by other metric then ID. Refit union of family winners, global Pareto sets, defaults and anchors.',
                configs=configs)
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf8')
    forecast=[]
    def evaluate(tr,te,stage,feature_set,keys):
        mat=features(tr,te,feature_set)
        assert ('R_W2' in mat[2])==(feature_set=='F3')
        rows=[]
        for key in keys:
            family,params=configs[key]
            for scheme in schemes(family):
                p=predict(family,params,tr,te,mat,scheme=='I2')
                tag=dict(stage=stage,design=feature_set,id=key,scheme=scheme)
                rows.append(dict(**tag,family=family,parameters=json.dumps(params),default=key.endswith('-0'),
                                 train=len(tr),columns=len(mat[2]),**score(te.rating,p)))
                forecast.append(te[['event_id','arrival','period','rating']].assign(**tag,prediction=p))
        return pd.DataFrame(rows)

    tr,va=split(data,3,'validation')
    val=select(evaluate(tr,va,'validation','F2',configs))
    val.to_csv(OUT/'validation.csv',index=False)
    keys=val.loc[val.refit,'id'].unique()
    contrasts=[k for k in keys if k.startswith(('Ridge-','Boost-'))]
    print(val[val.leader_mae|val.leader_f1][['scheme','id','mae','macro_f1']],flush=True)
    roles=[evaluate(tr,va,'validation','F3',contrasts)]
    tr,te=split(data,3,'test')
    test=evaluate(tr,te,'test','F2',keys)
    roles.append(evaluate(tr,te,'test','F3',contrasts))
    roles=pd.concat(roles)
    test.to_csv(OUT/'test.csv',index=False)
    predictions=pd.concat(forecast,ignore_index=True)
    predictions.to_csv(OUT/'predictions.csv',index=False)
    flags=['leader_mae','leader_f1','family_mae','family_f1','frontier']
    selected=val[val.refit].merge(test,on=['id','scheme','family','parameters'],suffixes=('_val','_test'),validate='one_to_one')
    selected.to_csv(OUT/'selection.csv',index=False)
    combined=pd.concat([val.drop(columns=flags+['refit']),test,roles],ignore_index=True)
    combined=combined[combined.scheme!='reference']
    metrics=['mae','macro_f1','tn','fn','bias','auc','rejected','balanced','pred_sd']
    def contrast(frame,by,left,right,index,name):
        a,b=[frame.loc[frame[by]==v,index+metrics] for v in (left,right)]
        pairs=a.merge(b,on=index,suffixes=('_'+left,'_'+right),validate='one_to_one')
        assert len(pairs)==len(a)==len(b)
        for m in metrics:
            pairs['delta_'+m]=pairs[m+'_'+right]-pairs[m+'_'+left]
        pairs.to_csv(OUT/(name+'.csv'),index=False)
    contrast(combined[combined.design=='F2'],'scheme','I1','I2',['stage','id'],'matched')
    contrast(combined[combined.id.isin(contrasts)],'design','F2','F3',['stage','id','scheme'],'roles')
    periods=[]
    for (key,scheme,period),block in predictions.query("stage=='test' and design=='F2'").groupby(['id','scheme','period']):
        periods.append(dict(id=key,scheme=scheme,period=period,**score(block.rating,block.prediction.to_numpy())))
    pd.DataFrame(periods).to_csv(OUT/'periods.csv',index=False)
    print('Validation entries, test entries, prediction rows:',len(val),len(test),len(predictions))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
