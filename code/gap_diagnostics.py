"""Independent score checks and cluster resampling on held-out cases."""
from gap_models import RESULT, OUT, FEATURES, classification, split, design, score
from gap_features import AUDIT
import ast
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

KEY = ["year","length","method","family"]
KEYS = ["event_id","position"]


def bootstrap(group, rng):
    counts = []
    for _, block in group.groupby("event_id"):
        y = block.target.to_numpy(int)
        counts.append([np.bincount(2*y + block[col].to_numpy(int), minlength=4)
                       for col in ["flag","baseline"]])
    n = len(counts)
    samples = rng.integers(0,n,size=(2000,n))
    tn,fp,fn,tp = np.moveaxis(np.array(counts)[samples].sum(axis=1),2,0)
    macro = tp/np.maximum(1,2*tp+fp+fn)+tn/np.maximum(1,2*tn+fp+fn)
    return np.quantile(macro[:,0]-macro[:,1],[.025,.975])


def main():
    cases = pd.read_csv(OUT/"features.csv.gz")
    hist = cases[cases.main.notna() & (cases.year<2026)]
    cols = hist[FEATURES].select_dtypes(include="number")
    for method in ["pearson","spearman"]:
        cols.corr(method=method).to_csv(OUT/f"final_{method}.csv")
    raw = cols.fillna(cols.median())
    z = (raw-raw.mean())/raw.std()
    vif = {}
    for name in z:
        other = z.drop(columns=name)
        resid = z[name] - other @ np.linalg.lstsq(other,z[name],rcond=None)[0]
        vif[name] = 1/resid.var()
    pd.Series(vif,name="vif").to_csv(OUT/"final_vif.csv")
    hist.groupby(["position","main"])[cols.columns].mean().to_csv(OUT/"role_means.csv")
    cases[cases.ambiguous][KEYS+["season"]].to_csv(OUT/"masked.csv",index=False)
    results = pd.read_csv(RESULT/"results.csv").set_index(KEY)
    pred = pd.read_csv(RESULT/"predictions.csv")
    universe = pd.read_csv(RESULT/"all_eligible.csv.gz")
    assert len(results)==96 and not pred.duplicated(KEY+KEYS).any()
    assert len(universe.merge(pred,on=KEY+KEYS+["score","flag"]))==len(pred)
    roles,ci = [],[]
    rng = np.random.default_rng(2026)
    for key,g in pred.groupby(KEY):
        row = results.loc[key]
        observed = f1_score(g.target,g.flag,average="macro")
        assert np.isclose(row.macro,observed) and len(g)==row.rows
        assert len(g)==cases[cases.year.eq(key[0])].main.count()
        for role,part in g.groupby("position"):
            y = part.target.to_numpy(int)
            roles.append(dict(zip(KEY,key),position=role,rows=len(y),positive=y.sum(),
                              **classification(y,part.flag.to_numpy())))
        ref = pred[(pred.year==key[0])&(pred.length==key[1])&(pred.method==key[2])&(pred.family=="prior")]
        pair = g.merge(ref[KEYS+["flag"]].rename(columns={"flag":"baseline"}),on=KEYS,validate="1:1")
        assert len(pair)==len(g)
        low,high = bootstrap(pair,rng)
        ci.append(dict(zip(KEY,key),delta=row.macro-results.loc[(*key[:3],"prior"),"macro"],low=low,high=high))
    pd.DataFrame(roles).to_csv(RESULT/"roles.csv",index=False)
    pd.DataFrame(ci).to_csv(RESULT/"paired_intervals.csv",index=False)
    pred["bin"] = pd.cut(pred.score, np.linspace(0,1,6),include_lowest=True)
    pred.groupby(KEY+["bin"],observed=True).agg(rows=("target","size"),observed=("target","mean"),
        mean_score=("score","mean")).to_csv(RESULT/"calibration.csv")
    reports = pd.read_csv(AUDIT/"report_audit.csv")
    names = reports.dropna(subset=["club_id"]).drop_duplicates("club_id").set_index("club_id").club
    evidence = reports[reports.status=="matched"].sort_values("date").drop_duplicates(["club_id","season","position"])
    details = pred.merge(cases[KEYS+["club_id","season","half_rating","half_W2","half_main_share","half_options"]],
                         on=KEYS,validate="m:1")
    details["club"] = details.club_id.map(names)
    details.merge(evidence[["club_id","season","position","reason","url","date"]],
                  on=["club_id","season","position"],how="left",validate="m:1").to_csv(RESULT/"errors_and_hits.csv",index=False)
    # A compact diagnostic for whether the fourfold penalty hurts on held-out cases.
    trials = pd.read_csv(RESULT/"validation.csv")
    trials = trials[trials.family=="pooled"].copy()
    trials["scale"] = trials.params.str.extract(r", ([0-9.]+)\)").astype(float)
    study = []
    for (start,val,scale), group in trials.groupby(["start","validation","scale"]):
        best = group.loc[group.macro.idxmax()]
        train,test = split(cases.dropna(subset=["main"]).rename(columns={"main":"target"}),start,val+1)
        values = score(train,test,design(train,test,FEATURES),"pooled",ast.literal_eval(best.params))
        study.append(dict(start=start,year=val+1,scale=scale,validation=best.macro,
                     macro=f1_score(test.target,values>=best.cutoff,average="macro")))
    print(pd.DataFrame(study).groupby("scale").mean())
    pd.DataFrame(study).to_csv(RESULT/"shrinkage.csv",index=False)
    print("Verified",len(results),"results and",len(pred),"predictions")
    print(pd.Series(vif).nlargest(5))


if __name__ == "__main__":
    main()
