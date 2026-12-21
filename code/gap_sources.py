"""Audit the local packets against the frozen match index. No remote requests."""
from collections import Counter
import gzip
import json
import pandas as pd
try:
    import orjson as reader
except ImportError:
    reader = json

from pipeline_paths import FIVE_MATCH_RUN, FOTMOB_REFRESHED, RUNS

OUT = RUNS / "gap_study" / "eda"
ACTIONS = "goals_prevented saves total_shots goals expected_goals_non_penalty expected_assists chances_created interceptions clearances passes_into_final_third dribbles_succeeded recoveries accurate_passes touches_opp_box aerials_won".split()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(FIVE_MATCH_RUN / "match_observations.json.gz") as f:
        matches = {int(m["id"]): m for m in reader.loads(f.read())["matches"]}
    coverage = []
    players = []
    found = set()
    for path in sorted(FOTMOB_REFRESHED.glob("*/*/matches/*.json")):
        packet = reader.loads(path.read_bytes())
        data = packet.get("payload") or {}
        mid = int(data.get("general", {}).get("matchId") or packet.get("returned_match_id") or 0)
        if mid not in matches or mid in found or not data:
            continue
        content = data["content"]
        lineups = content.get("lineup") or {}
        teams = [lineups.get(side) or {} for side in ("homeTeam", "awayTeam")]
        match = matches[mid]
        if [t.get("id") for t in teams] != [s["club"] for s in match["sides"]]:
            continue
        found.add(mid)
        for team, side in zip(teams, match["sides"]):
            starters = {str(p["id"]): p["role"] for p in side["players"] if p["starter"]}
            absent = team.get("unavailable") or []
            bench = team.get("subs") or []
            reasons = Counter((p.get("unavailability") or {}).get("type") for p in absent)
            appeared = {p["id"] for p in side["players"]}
            coverage.append(dict(match=mid, club=team["id"], season=match["season"], league=match["league"],
                                 bench=len(bench), unused=sum(p.get("id") not in appeared for p in bench),
                                 field="unavailable" in team, unavailable=len(absent), injury=reasons["injury"]))
            for pid, role in starters.items():
                detail = (content.get("playerStats") or {}).get(pid) or {}
                stats = {item.get("key"): (item.get("stat") or {}).get("value")
                         for group in detail.get("stats") or [] for item in group["stats"].values()}
                players.append([mid, int(pid), match["season"], role, *[stats.get(k) for k in ACTIONS]])
    teams = pd.DataFrame(coverage)
    teams.to_csv(OUT / "team_sheets.csv", index=False)
    teams.assign(listed=teams.unavailable.gt(0), has_bench=teams.bench.gt(0)).groupby(
        ["season","league"]).agg(sheets=("club","size"), bench=("has_bench","sum"),
                                 field=("field","sum"), listed=("listed","sum"), injuries=("injury","sum")
                                 ).to_csv(OUT / "availability.csv")
    frame = pd.DataFrame(players, columns=["match","player","season","position",*ACTIONS])
    assert not frame.duplicated(["match","player"]).any()
    frame.to_csv(OUT / "actions.csv.gz", index=False)
    grouped = frame.groupby(["season","position"])[ACTIONS]
    counts = grouped.count().stack().rename("observed").to_frame()
    counts["zeros"] = grouped.agg(lambda x: x.eq(0).sum()).stack()
    counts["starts"] = grouped.size().reindex(counts.index.droplevel(-1)).values
    counts["missing"] = counts.starts - counts.observed
    counts.to_csv(OUT / "action_support.csv")
    print("Matched packets", len(found), "of", len(matches), "starts", len(frame))
    print(teams.groupby("season").agg({"bench":"mean","field":"mean","unavailable":"mean","injury":"sum"}))
    print(frame.groupby(frame.position.eq("GK"))[ACTIONS].count().div(frame.groupby(frame.position.eq("GK")).size(),axis=0).T)


if __name__ == "__main__":
    main()
