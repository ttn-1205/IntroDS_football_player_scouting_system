"""Audit dated reports. Use --legacy for the historical eligibility comparison."""
import argparse
import gzip
import json
import re
import unicodedata
from collections import defaultdict
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from pipeline_paths import FIVE_MATCH_RUN, FOTMOB_REFRESHED, LABEL_DATA, REFRESHED_RUN, RUNS
from run_new_database_models import POSITIONS, SQUAD_FEATURES, STYLE_NUMERIC, build_squad, rollup


def key(name):
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(re.findall("[a-z]+", normalized.lower()))


clubs = defaultdict(set)
for path in FOTMOB_REFRESHED.rglob("match_ids*.json"):
    for match in json.loads(path.read_bytes())["matches"]:
        for side in ("home", "away"):
            clubs[key(match[side])].add(match[side + "_team_id"])

raw = pd.read_csv(LABEL_DATA / "squadgap_newlabel_18-12.csv", dtype=str)
raw.columns = ["club", "role", "date", "reason", "url"]
old = pd.read_csv(LABEL_DATA / "squadgap_ground_truth_role_reviewed.csv", dtype=str)
identity = ["club", "role", "date", "reason", "url"]
previous = old.rename(columns=dict(zip(["position", "time", "reason_vi", "source_url"], identity[1:])))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--legacy", action="store_true")
legacy = parser.parse_args().legacy
out = RUNS / "article_18_12" / "eda"
if not legacy:
    out = out / "predecision"
aliases = {"AC Milan": "Milan", "Alavés": "Deportivo Alavés", "Bayern Munich": "Bayern München",
           "Bournemouth": "AFC Bournemouth", "Inter Milan": "Inter", "VfL Bochum": "Bochum",
           "Ajaccio": "AC Ajaccio"}
assert not raw.isna().any().any() and raw.url.map(lambda url: bool(urlsplit(url).hostname)).all()
raw["source_line"] = raw.index + 2
reports = raw.merge(previous[identity + ["model_position"]], how="left", indicator=True, validate="1:1")
reports["added"] = reports.pop("_merge").eq("left_only")
assert (~reports.added).sum() == len(old)
reports["position"] = reports.role.replace({"RWB": "WB", "LWB": "WB"})
reports["position"] = reports.position.where(reports.position.isin(POSITIONS), reports.model_position)
dates = pd.to_datetime(reports.date, format="%Y-%m-%d")
year = dates.dt.year - (dates.dt.month < 7).astype(int)
reports["season"] = year.astype(str) + "/" + (year + 1).astype(str)
ids = {name: next(iter(values)) for name, values in clubs.items() if len(values) == 1}
reports["club_id"] = reports.club.replace(aliases).map(key).map(ids).astype("Int64")
historical = pd.read_csv(REFRESHED_RUN / "squad_gap_features_and_splits.csv")
active = "2026/2027"
with gzip.open(FIVE_MATCH_RUN / "match_observations.json.gz", "rt", encoding="utf8") as stream:
    matches = json.load(stream)["matches"]
# Build each risk set before looking at reports. The archive starts in August 2021.
keys = ["club_id", "season", "position"]
feature_sets = [historical] if legacy else []
seasons = [active] if legacy else sorted(set(historical.season) | {active})
for season in seasons:
    start = int(season[:4])
    cutoff = "2021-11-01" if start == 2021 else f"{start}-07-01"
    teams, _, league_roles, roles = rollup([m for m in matches if m["kickoff"][:10] < cutoff])
    club_leagues = {cid: games[-1]["league"] for cid, games in teams.items() if games}
    rows, _ = build_squad(teams, league_roles, roles, forecast_clubs=club_leagues, forecast_season=season)
    feature_sets.append(pd.DataFrame(rows))
features = pd.concat(feature_sets, ignore_index=True)
assert not features.duplicated(keys).any()
features["decision_date"] = features.decision_date.astype(str)
features["label_end"] = features.label_end.astype(str)
reports = reports.merge(features[keys + ["decision_date", "label_end"]], how="left", validate="m:1")
reports["status"] = np.select([
    ~year.between(2021, 2026), reports.position.isna(), reports.club_id.isna(),
    reports.decision_date.isna(), (reports.date < reports.decision_date) | (reports.date >= reports.label_end)
], ["outside study", "unresolved position", "unlinked club", "no eligible feature row", "outside decision window"],
    default="matched")
matched = reports[reports.status == "matched"]
positives = matched.groupby(keys, as_index=False).agg(reports=("url", "size"), urls=("url", "nunique"),
                                                     first_report=("date", "min"), new_case=("added", "all"))
cases = features.merge(positives, how="left", validate="1:1", on=keys)
cases["reported"] = cases.reports.notna()
cases = cases[cases.groupby("event_id").reported.transform("any")].copy()
cases["proxy_negative"] = ~cases.reported
assert cases.reported.sum() == len(positives)
out.mkdir(parents=True, exist_ok=True)
legacy_keys = historical[keys].assign(previously_eligible=True)
comparison = cases.merge(legacy_keys, on=keys, how="left", validate="1:1")
comparison = comparison[comparison.season != active]
new_rows = comparison[comparison.previously_eligible.isna()]
print("Newly eligible", len(new_rows), new_rows.reported.sum())
print(new_rows[new_rows.reported][keys].to_string(index=False))
if not legacy:
    new_rows.to_csv(out / "newly_eligible.csv", index=False)
print("Removed historical keys", len(historical.merge(features[keys], how="left", indicator=True).query("_merge=='left_only'")))
print("Eligibility", features.groupby("season").size())
reports.to_csv(out / "report_audit.csv", index=False)
cases.drop(columns=["label", "split", "outcome_rated_matches"], errors="ignore").to_csv(out / "cases.csv", index=False)
positives.to_csv(out / "matched_positives.csv", index=False)
print(pd.crosstab(reports.season, reports.status).to_string())
print(pd.crosstab(reports.added, reports.status).to_string())
print(matched.groupby("season").agg(rows=("url","size"), urls=("url","nunique")))
print(positives.groupby("season").new_case.sum())
print(reports[reports.club_id.isna()].club.value_counts())

def support(frame, column):
    return frame.groupby(column).agg(rows=("reported","size"), events=("event_id","nunique"),
                                     positives=("reported","sum"), proxies=("proxy_negative","sum"),
                                     rate=("reported","mean"))

history = cases[cases.season != active]
print(support(cases, "season"))
print(support(history, "league"))
print(support(history, "position"))
print(support(cases[cases.season == active], "position"))
print(history.groupby("event_id").reported.sum().value_counts())
print("Unique clubs", history.club_id.nunique(), "matched historical URLs", matched[matched.season != active].url.nunique())
print("Active resolved", reports[(reports.season == active) & reports.position.notna()].drop_duplicates(["club","position"]).status.value_counts())

# Repeated team features get one observation per club-season.
def diagnostics(frame, columns, name):
    data = frame[list(columns)]
    data.describe().T.assign(missing_pct=100*data.isna().mean()).to_csv(out / (name + "_summary.csv"))
    for method in ("spearman", "pearson"):
        corr = data.corr(method=method)
        corr.to_csv(out / f"{name}_{method}.csv")
        if method == "spearman":
            upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
            print(name, upper.abs().nlargest(4).to_dict())
    filled = data.fillna(data.median())
    variable = filled.loc[:, filled.nunique() > 1]
    scaled = (variable - variable.mean()) / variable.std()
    vif = {}
    for col in scaled:
        others = scaled.drop(columns=col)
        residual = scaled[col] - others @ np.linalg.lstsq(others, scaled[col], rcond=None)[0]
        vif[col] = 1 / residual.var() if residual.var() > 1e-12 else np.inf
    pd.Series(vif, name="vif").to_csv(out / (name + "_vif.csv"))
    print(sorted(vif.items(), key=lambda item: -item[1])[:4])

diagnostics(history, SQUAD_FEATURES, "combined")
diagnostics(history.drop_duplicates("event_id"), STYLE_NUMERIC, "coach")
for group in ["season", "position", "league"]:
    support(history, group).to_csv(out / f"by_{group}.csv")
    history[list(SQUAD_FEATURES)].isna().groupby(history[group]).mean().to_csv(out / f"missing_by_{group}.csv")
history.groupby("position")[list(SQUAD_FEATURES)].corr(method="spearman").to_csv(out / "within_position.csv")
variation = history.groupby("event_id")[list(SQUAD_FEATURES)].nunique()
variation.to_csv(out / "within_club_distinct.csv")
print(variation.gt(1).sum())
print(history.groupby("reported")[["recent_role_weak_rate","xi_role_mean_rating"]].mean())
print(history[list(SQUAD_FEATURES)].isna().sum())
