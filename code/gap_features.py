"""Construct pre-decision measurements separately from the media outcomes."""
from collections import Counter
from datetime import date, timedelta
import gzip
import json
import numpy as np
import pandas as pd

from pipeline_paths import FIVE_MATCH_RUN, FOTMOB_REFRESHED, RUNS
from gap_sources import ACTIONS, OUT
from run_new_database_models import build_squad, rollup, prior_games

AUDIT = RUNS / "article_18_12/eda/predecision"
BROAD = {"W": ["LW", "RW"], "FW": ["LW", "RW", "ST"], "FB": ["LB", "RB", "WB"],
         "DF": ["LB", "RB", "CB", "WB"], "MF": ["DM", "CM", "AM", "LW", "RW"]}
SIGNALS = {
    "GK": ("saves", "accurate_passes"),
    "CB": ("clearances", "interceptions"),
    "LB": ("interceptions", "passes_into_final_third"),
    "RB": ("interceptions", "passes_into_final_third"),
    "WB": ("passes_into_final_third", "chances_created"),
    "DM": ("interceptions", "recoveries"),
    "CM": ("passes_into_final_third", "recoveries"),
    "AM": ("chances_created", "expected_assists"),
    "RW": ("chances_created", "touches_opp_box"),
    "LW": ("chances_created", "touches_opp_box"),
    "ST": ("total_shots", "touches_opp_box"),
}


def measure(games, role, reference):
    ratings = np.array([g["roles"][role] for g in games if role in g["roles"]])
    starters = [p for g in games for p in g["players"] if p["starter"] and p["role"] == role]
    if not len(ratings):
        return {}
    counts = Counter(p["id"] for p in starters)
    ordered = counts.most_common()
    median = np.median(reference)
    pct = np.searchsorted(reference, ratings, side="right") / len(reference)
    result = dict(fixtures=len(games), rated=len(ratings), rating=ratings.mean(),
                  W1=(ratings < np.quantile(reference, .25)).mean(), W2=(ratings < median).mean(),
                  W3=1-pct.mean(), main_share=ordered[0][1]/len(starters),
                  second_share=ordered[1][1]/len(starters) if len(ordered)>1 else 0,
                  options=len(counts), role_usage=len(starters)/len(games),
                  spread=ratings.std(), median_reference=median)
    for action in ACTIONS:
        values = [(p["actions"][action], p["minutes"]) for p in starters
                  if p["minutes"] and action in p["actions"]]
        result[action] = (90 * sum(x for x, _ in values) / sum(m for _, m in values)
                          if len(values) >= .7 * len(starters) else np.nan)
    return result


def build():
    with gzip.open(FIVE_MATCH_RUN / "match_observations.json.gz") as stream:
        archive = json.load(stream)["matches"]
    raw = pd.read_csv(OUT / "actions.csv.gz")
    sheets = pd.read_csv(OUT / "team_sheets.csv").set_index(["match","club"])
    usage = (1 - sheets.unused/sheets.bench).to_dict()
    actions = {(r.match,r.player): {k:v for k,v in zip(ACTIONS,r[4:]) if pd.notna(v)}
               for r in raw.itertuples(index=False)}
    expected = Counter()
    for path in FOTMOB_REFRESHED.rglob("match_ids*.json"):
        for m in json.loads(path.read_bytes())["matches"]:
            for side in ("home","away"):
                expected[m["season"],int(m[side+"_team_id"])] += 1
    for match in archive:
        for side in match["sides"]:
            for p in side["players"]:
                p["actions"] = actions.get((match["id"],p["id"]), {})
    records = []
    for year in range(2021,2027):
        cutoff = date(year,11 if year == 2021 else 7,1)
        season = f"{year}/{year+1}"
        previous = f"{year-1}/{year}"
        teams, _, leagues, roles = rollup([m for m in archive if m["kickoff"][:10] < str(cutoff)])
        club_leagues = {cid:g[-1]["league"] for cid,g in teams.items() if g}
        cases, _ = build_squad(teams, leagues, roles, forecast_clubs=club_leagues, forecast_season=season)
        references = {}
        for case in cases:
            club, pos = case["club_id"], case["position"]
            key = (case["league"],pos)
            if key not in references:
                for source in (leagues[key], roles[pos]):
                    ref = sorted(r for day,r in source if cutoff-timedelta(days=730) <= day < cutoff)
                    if len(ref)>=20:
                        break
                references[key] = ref
            games = teams[club]
            half = [g for g in prior_games(games,cutoff) if len(g["xi"])==11]
            full = [g for g in games if g["season"]==previous and len(g["xi"])==11]
            case["year"] = year
            case["bench_use"] = np.mean([usage[g["id"],club] for g in half])
            case["complete"] = len(full)>=3 and len(full)==expected[previous,club]
            for prefix, group in [("ten",half[-10:]),("half",half),("full",full if case["complete"] else [])]:
                stats = measure(group,pos,references[key])
                case.update({prefix+"_"+k:v for k,v in stats.items()})
            records.append(case)
    frame = pd.DataFrame(records).drop(columns=["label","outcome_rated_matches"])
    assert np.allclose(frame.ten_W1,frame.recent_role_weak_rate, equal_nan=True)
    for history in ["ten","half","full"]:
        # Cross-sectional references include all eligible clubs at the forecast date.
        group = frame.groupby(["year","position"])
        for stat in ["rating", *ACTIONS]:
            name = history+"_"+stat
            frame[name+"_pct"] = group[name].rank(pct=True)
        for i in [0,1]:
            for pos, pair in SIGNALS.items():
                mask = frame.position.eq(pos)
                frame.loc[mask,history+f"_signal{i}"] = frame.loc[mask,history+"_"+pair[i]+"_pct"]
    frame["change"] = frame.ten_rating - frame.full_rating
    frame["weak_change"] = frame.ten_W2 - frame.full_W2
    frame.to_csv(OUT/"forecast_universe.csv",index=False)
    return frame


def label(frame):
    reports = pd.read_csv(AUDIT/"report_audit.csv")
    keys = ["club_id","season","position"]
    matched = reports[reports.status.eq("matched")]
    broad = reports[reports.status.eq("unresolved position") & reports.club_id.notna()].copy()
    broad["position"] = broad.role.map(BROAD)
    broad = broad.explode("position").merge(frame[keys+["decision_date","label_end"]],on=keys,suffixes=("_old",""))
    broad = broad[(broad.date >= broad.decision_date.astype(str)) & (broad.date < broad.label_end.astype(str))]
    result = frame.copy()
    for name, source, ambiguous in [("main",matched,broad),("no_june",matched[matched.date.str[5:7]!="06"],
                                                         broad[broad.date.str[5:7]!="06"])]:
        index = pd.MultiIndex.from_frame(frame[keys])
        hit = pd.Series(index.isin(pd.MultiIndex.from_frame(source[keys])),index=frame.index)
        covered = hit.groupby(frame.event_id).transform("any")
        mask = index.isin(pd.MultiIndex.from_frame(ambiguous[keys])) & ~hit
        result[name] = hit.astype(float).where(covered & ~mask)
        if name=="main":
            result["unmasked"] = hit.astype(float).where(covered)
            result["ambiguous"] = covered & mask
    assert result.main.sum()==344 and result.unmasked.count()==1588
    return result


if __name__ == "__main__":
    df = label(build())
    df.to_csv(OUT/"features.csv.gz",index=False)
    cases = df.dropna(subset=["main"])
    hist = cases[cases.year<2026]
    for key in ["year","position","league"]:
        source = cases if key=="year" else hist
        summary = source.groupby(key).agg(rows=("main","size"), positives=("main","sum"),
                  clubs=("event_id","nunique"), prevalence=("main","mean"), full=("full_rating","count"),
                  half_matches=("half_fixtures","mean"), weakness=("half_W2","mean"))
        summary.to_csv(OUT/f"support_{key}.csv")
        print(summary.to_string())
    for col in ["main","no_june","unmasked"]:
        print(col, df.groupby("year")[col].agg(["count","sum"]))
    print(hist.groupby("main")[["half_W2","half_rating","half_main_share","half_options"]].mean())
    print(hist.groupby("position")[["half_signal0","half_signal1"]].count())
