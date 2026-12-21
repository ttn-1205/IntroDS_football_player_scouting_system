"""Chronological validation, paired controls and classifier search for the December audit."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from gap_sources import OUT, ACTIONS
from train_article_squad_gap import select_cutoff
from xgboost import XGBClassifier

RESULT = OUT.parent / "models"
SEEDS = (21,42,84)
CONTEXT = ["position","league"]
COACH = ["bench_use","coach_formation","coach_matches","coach_possession","coach_xg","coach_opp_half_pass_share","coach_set_play_xg_share"]
LINEUP = ["xi_formation","xi_role_count","xi_role_start_share","xi_mean_rating"]
CORE = ["rating_pct","W2","signal0","signal1"]
DEPTH = ["main_share","second_share","role_usage","spread"]
FEATURES = CONTEXT + LINEUP + COACH + ["half_"+v for v in CORE+DEPTH]
WINDOWS = [(length,year) for length in (3,4,5) for year in range(2021+length,2027)]


def grid():
    strengths = [.01,.1,.3,1,3,10]
    rng = np.random.default_rng(1812)
    def sample(options):
        return [options[i] for i in rng.choice(len(options),24,replace=False)]
    return {
        "none":[()], "weakness":[()], "prior":[(k,) for k in (1,5,10,20,50)],
        "shared":[(x,) for x in strengths],
        "pooled":list(itertools.product(strengths,[.25,.5,.75,1])),
        "gam":list(itertools.product([.1,.3,1,3],[3,4,5],[2,3])),
        "hist":sample(list(itertools.product([2,3],[60,120,200],[5,10,20,30],[1,3]))),
        "xgb":sample(list(itertools.product([2,3],[60,120,200],[.03,.05,.1],[1,3,5]))),
    }


def design(train, test, columns):
    parts = {}
    for col in columns:
        vals = pd.concat([train[col],test[col]],ignore_index=True)
        observed = vals.iloc[:len(train)]
        if observed.nunique(dropna=False)<2:
            continue
        if not pd.api.types.is_numeric_dtype(vals):
            levels = sorted(observed.fillna("missing").unique())
            parts[col] = np.column_stack([vals.fillna("missing").eq(v) for v in levels]).astype(float)
        else:
            data = vals.fillna(observed.median()).to_numpy(float)
            sd = data[:len(train)].std()
            if sd>1e-10:
                parts[col] = ((data-data[:len(train)].mean())/sd)[:,None]
            if observed.isna().any():
                parts[col+"_missing"] = vals.isna().to_numpy(float)[:,None]
    return parts


def matrix(parts, family, params, n):
    blocks = parts.copy()
    if family=="pooled":
        roles = blocks.pop("position")
        blocks["role"] = roles*params[1]
        for col in ("half_W2","half_rating_pct"):
            blocks["role_"+col] = roles*blocks[col]*params[1]
    if family=="gam":
        for col in ("half_W2","half_rating_pct","xi_role_start_share"):
            x = parts[col]
            spline = SplineTransformer(n_knots=params[1],degree=params[2],include_bias=False)
            curved = spline.fit(x[:n]).transform(x)
            blocks[col] = (curved-curved[:n].mean(0))/np.maximum(curved[:n].std(0),1e-9)
    x = np.column_stack(list(blocks.values()))
    return x[:,np.ptp(x[:n],axis=0)>1e-10]


def score(train, test, parts, family, params, details=None):
    y = train.target.to_numpy(int)
    n = len(y)
    if family=="none":
        return np.full(len(test),y.mean())
    if family=="weakness":
        return test.half_W2.fillna(y.mean()).to_numpy()
    if family=="prior":
        counts = train.groupby("position").target.agg(["sum","size"])
        prior = (counts["sum"]+params[0]*y.mean())/(counts["size"]+params[0])
        return test.position.map(prior).fillna(y.mean()).to_numpy()
    x = matrix(parts,family,params,n)
    if family=="hist":
        depth,iterations,leaf,l2 = params
        fits = [HistGradientBoostingClassifier(max_iter=iterations,max_depth=depth,max_leaf_nodes=2**depth,
            min_samples_leaf=leaf,l2_regularization=l2,learning_rate=.05,early_stopping=False,random_state=42)]
    elif family=="xgb":
        depth,trees,rate,weight = params
        fits = [XGBClassifier(max_depth=depth,n_estimators=trees,learning_rate=rate,min_child_weight=weight,
                 reg_lambda=3,subsample=.85,colsample_bytree=.85,n_jobs=1,tree_method="hist",random_state=seed)
                for seed in SEEDS]
    else:
        fits = [LogisticRegression(C=params[0],max_iter=1500)]
    scores = np.array([model.fit(x[:n],y).predict_proba(x)[:,1] for model in fits])
    if details is not None:
        details["train_AP"] = average_precision_score(y,scores.mean(0)[:n])
        details["seed_score_sd"] = scores[:,n:].std(0).mean()
        details["columns"] = x.shape[1]
    return scores.mean(0)[n:]


def classification(y, pred):
    tn,fp,fn,tp = np.bincount(2*y+pred.astype(int),minlength=4)
    def ratio(a,b):
        return a/b if b else 0.
    pos = ratio(2*tp,2*tp+fp+fn)
    neg = ratio(2*tn,2*tn+fp+fn)
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                neg_precision=ratio(tn,tn+fn),neg_recall=ratio(tn,tn+fp),pos_f1=pos,neg_f1=neg,
                macro=(pos+neg)/2)


def metrics(test, scores, cutoff):
    y = test.target.to_numpy(int)
    result = classification(y,scores>=cutoff)
    if len(np.unique(y))==2:
        result.update(AP=average_precision_score(y,scores),AUC=roc_auc_score(y,scores))
    # Expected credit under random tie breaking, including ties across third place.
    hits = 0
    ndcg = []
    for ix in test.groupby("event_id").indices.values():
        relevance = y[ix]
        if not relevance.sum():
            continue
        values = scores[ix]
        weights = 1/np.log2(np.arange(min(3,len(ix)))+2)
        top = np.sort(values)[::-1][:3]
        credit = np.array([relevance[values==v].mean() for v in top])
        hits += credit.sum()
        ndcg.append(credit @ weights / weights[:relevance.sum()].sum())
    result.update(rows=len(y), positives=y.sum(), top3=hits/max(1,y.sum()), ndcg=np.mean(ndcg),
                  brier=np.mean((scores-y)**2))
    return result


def split(frame, start, year):
    train = frame[(frame.year>=start)&(frame.year<year)]
    future = frame[frame.year==year]
    assert train.label_end.max()<=future.decision_date.min()
    return train, future


def search(frame, families):
    trials = []
    # Cache each distinct expanding validation fold once.
    for start in range(2021,2024):
        for year in range(start+2,2026):
            train,val = split(frame,start,year)
            parts = design(train,val,FEATURES)
            y = val.target.to_numpy(int)
            for family, options in families.items():
                for config, params in enumerate(options):
                    detail = {}
                    scores = score(train,val,parts,family,params,detail)
                    cutoff = 1.01 if family=="none" else select_cutoff(y,scores)
                    trials.append(dict(start=start,validation=year,family=family,config=config,
                        params=str(params),cutoff=cutoff,**detail,**metrics(val,scores,cutoff)))
            print("Validation",start,year,flush=True)
    return pd.DataFrame(trials)



def evaluate_models(frame, families, trials, universe):
    rows, predictions, all_predictions = [], [], []
    for length,year in WINDOWS:
        start = year-length
        train,test = split(frame,start,year)
        pool = universe[universe.year==year]
        parts = design(train,pool,FEATURES)
        subset = pool.index.get_indexer(test.index)
        assert (subset>=0).all()
        for family, options in families.items():
            history = trials[(trials.start==start)&(trials.validation<year)&(trials.family==family)]
            last = history[history.validation==year-1].set_index("config")
            scores = {}
            for method, objective in [("last",last.macro),("nested",history.groupby("config").macro.mean())]:
                config = int(objective.idxmax())
                cutoff = last.loc[config,"cutoff"]
                if config not in scores:
                    detail = {}
                    values = score(train,pool,parts,family,options[config],detail)
                    scores[config] = (values,detail)
                values,detail = scores[config]
                meta = dict(year=year,length=length,family=family,method=method)
                all_predictions.append(pool[["event_id","position"]].assign(**meta,score=values,flag=values>=cutoff))
                values = values[subset]
                rows.append(dict(**meta,params=str(options[config]),cutoff=cutoff,validation=objective.max(),
                                 train_rows=len(train),**detail,**metrics(test,values,cutoff)))
                predictions.append(test[["event_id","position","target"]].assign(**meta,score=values,
                                    flag=values>=cutoff))
    pd.concat(all_predictions).to_csv(RESULT/"all_eligible.csv.gz",index=False)
    pd.concat(predictions).to_csv(RESULT/"predictions.csv",index=False)
    return pd.DataFrame(rows)


def compare(all_cases):
    variants = {"context":CONTEXT, "coach":CONTEXT+COACH,
                "lineup":[c for c in FEATURES if c not in COACH],
                "combined":FEATURES, "unmasked":FEATURES, "no_june":FEATURES,
                "no_depth":[c for c in FEATURES if c not in ["half_"+v for v in DEPTH]],
                "compact":[c for c in FEATURES if c!="half_rating_pct"],
                "expanded":CONTEXT+LINEUP+COACH+["half_rating_pct","half_W2"]+["half_"+v for v in ACTIONS+DEPTH],
                "basic":CONTEXT+LINEUP+COACH+["half_rating_pct","half_W2","half_chances_created","half_interceptions"]+["half_"+v for v in DEPTH],
                "volume":FEATURES+["coach_shots","coach_box_touches"]}
    for name in ["W1","W3"]:
        variants[name] = [c.replace("half_W2","half_"+name) for c in FEATURES]
    for prefix in ["ten","half","full","change"]:
        history = "full" if prefix=="change" else prefix
        columns = [history+c[4:] if c.startswith("half_") else c for c in FEATURES]
        variants["matched_"+prefix] = columns+(["change","weak_change"] if prefix=="change" else [])
    variants["ten"] = variants["matched_ten"]
    rows = []
    for name, columns in variants.items():
        label = name if name in ("unmasked","no_june") else "main"
        frame = all_cases.dropna(subset=[label]).assign(target=lambda x:x[label])
        if name.startswith("matched_"):
            frame = frame.dropna(subset=["full_rating"])
        for length,year in WINDOWS:
            if name.startswith("matched_") and year-length==2021:
                continue
            train,test = split(frame,year-length,year)
            warm,val = split(frame,year-length,year-1)
            # Unit regularization is a fixed comparison probe, independent of the search.
            val_scores = score(warm,val,design(warm,val,columns),"shared",(1.,))
            cutoff = select_cutoff(val.target.to_numpy(int),val_scores)
            scores = score(train,test,design(train,test,columns),"shared",(1.,))
            rows.append(dict(variant=name,year=year,length=length,train_rows=len(train),
                             cutoff=cutoff,**metrics(test,scores,cutoff)))
    return pd.DataFrame(rows)


def main():
    RESULT.mkdir(exist_ok=True)
    frame = pd.read_csv(OUT/"features.csv.gz").copy()
    families = grid()
    (RESULT/"search_space.json").write_text(json.dumps(families,indent=2))
    cohort = frame.dropna(subset=["main"]).assign(target=lambda x:x.main)
    compare(frame).to_csv(RESULT/"controls.csv",index=False)
    trials = search(cohort,families)
    trials.to_csv(RESULT/"validation.csv",index=False)
    results = evaluate_models(cohort,families,trials,frame)
    results.to_csv(RESULT/"results.csv",index=False)
    print(results[results.method=="last"].pivot(index=["year","length"],columns="family",values="macro"))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
