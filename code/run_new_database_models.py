"""Audit the new FotMob collection, then fit the agreed scouting models."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import mean

from build_database import LEAGUES, player_records, stat_value, write_json
from derive_fotmob_arrivals import infer_arrivals

from pipeline_paths import FOTMOB_REFRESHED, RUNS, use_local_dependencies

SOURCE = FOTMOB_REFRESHED
OUT = RUNS / "refreshed_standalone"
use_local_dependencies()
SEEDS = (21, 42, 84)
POSITIONS = ("GK", "RB", "CB", "LB", "WB", "DM", "CM", "AM", "RW", "LW", "ST")
STYLE_KEYS = {
    "BallPossesion": "possession",
    "expected_goals": "xg",
    "total_shots": "shots",
    "touches_opp_box": "box_touches",
    "own_half_passes": "own_half_passes",
    "opposition_half_passes": "opposition_half_passes",
    "expected_goals_open_play": "open_play_xg",
    "expected_goals_set_play": "set_play_xg",
}
PROCESS_KEYS = {
    "expected_goals_non_penalty": "npxg",
    "expected_assists": "xa",
    "chances_created": "chances",
    "interceptions": "interceptions",
    "clearances": "clearances",
    "passes_into_final_third": "final_third_passes",
}
STYLE_NUMERIC = ("coach_matches", "coach_possession", "coach_xg", "coach_shots",
                 "coach_box_touches", "coach_opp_half_pass_share", "coach_set_play_xg_share")


def load(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def utc(value):
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise ValueError(f"Missing UTC offset: {value}")
    return moment.astimezone(timezone.utc)


def numeric(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if abs(result) < float("inf") else None


def average(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def role_for(position, backs):
    """Reuse the project's established FotMob position-grid interpretation."""
    if not isinstance(position, int):
        return None
    if position == 11:
        return "GK"
    line, side = divmod(position, 10)
    flank = side in (1, 2, 8, 9)
    right = side < 5
    if line == 3:
        if not flank:
            return "CB"
        return ("WB" if backs == 5 else ("RB" if right else "LB")) if backs else None
    if line in (5, 6, 7):
        if flank:
            return ("WB" if backs in (3, 5) else ("RW" if right else "LW")) if backs else None
        return "DM" if line in (5, 6) else "CM"
    if line in (8, 9, 10, 11):
        if side in (1, 2, 3, 7, 8, 9):
            return "RW" if right else "LW"
        return "AM" if line in (8, 9) else "ST"
    return None


def team_statistics(content):
    groups = (((content.get("stats") or {}).get("Periods") or {}).get("All") or {}).get("stats") or []
    sides = [{}, {}]
    for group in groups:
        for metric in group.get("stats") or []:
            feature = STYLE_KEYS.get(metric.get("key"))
            values = metric.get("stats")
            if not feature or not isinstance(values, list) or len(values) != 2:
                continue
            for side, value in zip(sides, values):
                value = numeric(value)
                if value is not None:
                    side.setdefault(feature, value)
    return sides


def fixture_index(source):
    fixtures = {}
    for path in sorted(source.rglob("match_ids*.json")):
        for row in load(path).get("matches", []):
            if row["league"] not in LEAGUES or row["season"] not in {f"{y}/{y+1}" for y in range(2021, 2026)}:
                continue
            if row.get("finished") is not True:
                continue
            match_id = int(row["match_id"])
            if match_id in fixtures:
                if fingerprint(fixtures[match_id]) != fingerprint(row):
                    raise ValueError(f"Conflicting catalogue entries for match {match_id}")
            fixtures[match_id] = row
    if not fixtures:
        raise ValueError("No eligible fixture lists under new_database")
    return fixtures


def fingerprint(row):
    return (
        utc(row["utc_time"]), int(row["league_id"]),
        int(row["home_team_id"]), int(row["away_team_id"]),
    )


def score_pair(value):
    match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", str(value).strip())
    return tuple(map(int, match.groups())) if match else None


def verify_score(actual, expected):
    left, right = score_pair(actual), score_pair(expected)
    if left is not None and right is not None and left != right:
        raise ValueError("score_differs_from_catalogue")


def snapshot(path, fixture, rich):
    packet = load(path)
    record = normalize_snapshot(packet, fixture, rich or "payload" in packet)
    if not rich:
        record["source"] = "matched"
    return record


def normalize_snapshot(packet, fixture, rich):
    mid = int(fixture["match_id"])
    expected = fingerprint(fixture)
    clubs = expected[2:]
    sides = []
    if rich:
        page = packet["payload"]
        general = page["general"]
        content = page.get("content") or {}
        returned = (utc(general["matchTimeUTCDate"]), int(general["leagueId"]),
                    int(general["homeTeam"]["id"]), int(general["awayTeam"]["id"]))
        if int(general["matchId"]) != mid or int(packet["returned_match_id"]) != mid:
            raise ValueError("returned_id_differs")
        if not general.get("finished") or returned != expected:
            raise ValueError("returned_fixture_differs_from_catalogue")
        status = (page.get("header") or {}).get("status") or {}
        verify_score(status.get("scoreStr"), fixture.get("score"))
        lineup = content.get("lineup") or {}
        if lineup.get("lineupType") == "predicted":
            content = {**content, "lineup": {}}
            lineup = {}
        people = player_records(content)
        for team_id, tag, stats in zip(clubs, ("homeTeam", "awayTeam"), team_statistics(content)):
            team = lineup.get(tag) or {}
            if team.get("id") not in (None, team_id, str(team_id)):
                raise ValueError("lineup_team_differs")
            coach_id = (team.get("coach") or {}).get("id")
            sides.append({"coach": str(coach_id) if coach_id else None, "formation": team.get("formation"),
                          "stats": stats})
    else:
        if (packet.get("id_matches") is not True or packet.get("finished") is not True
                or int(packet["returned_match_id"]) != mid or int(packet["match_id"]) != mid
                or fingerprint(packet) != expected):
            raise ValueError("compact_fixture_differs_from_catalogue")
        verify_score(packet.get("score"), fixture.get("score"))
        people = packet["players"]
        sides = [{"coach": None, "formation": None, "stats": {}} for _ in clubs]
    for team_id, side in zip(clubs, sides):
        team_players = [p for p in people if str(p.get("team_id")) == str(team_id)]
        starters = [p for p in team_players if p.get("starter") is True]
        side["club"] = team_id
        # Derive grid width for role mapping only. It is not a coach-formation observation.
        formation = str(side["formation"] or "")
        backs = int(formation[0]) if re.fullmatch(r"[3-5](?:-[0-9]+)+", formation) else None
        if backs is None and len(starters) == 11:
            count = sum(isinstance(p.get("position_id"), int) and p["position_id"] // 10 == 3 for p in starters)
            backs = count if 3 <= count <= 5 else None
        side["players"] = []
        for player in team_players:
            minutes = numeric(player.get("minutes_played"))
            started = player.get("starter") is True
            if not (started or player.get("appeared") is True or (minutes or 0) > 0):
                continue
            rating = numeric(player.get("rating"))
            metrics = {name: numeric(stat_value(player.get("stats") or [], key)) for key, name in PROCESS_KEYS.items()}
            side["players"].append({
                "id": int(player["player_id"]), "name": player.get("name"), "starter": started,
                "role": role_for(player.get("position_id"), backs) if started else None,
                "rating": rating if rating is not None and 0 < rating <= 10 else None,
                "minutes": minutes if minutes is not None and minutes > 0 else None,
                "metrics": metrics,
            })
    if not any(side["players"] for side in sides):
        raise ValueError("no_usable_player_rows")
    return {"id": mid, "kickoff": expected[0].isoformat(), "league": fixture["league"],
            "season": fixture["season"], "sides": sides, "source": "mismatch" if rich else "matched"}


def detail_quality(record):
    return (
        sum(bool(side["coach"]) for side in record["sides"]),
        sum(bool(side["formation"]) for side in record["sides"]),
        sum(len(side["stats"]) for side in record["sides"]),
        sum(p["starter"] and p["role"] is not None and p["rating"] is not None
            for side in record["sides"] for p in side["players"]),
        sum(p["rating"] is not None for side in record["sides"] for p in side["players"]),
        int(record["source"] == "matched"),
    )


def ingest(source, include_source=False):
    fixtures = fixture_index(source)
    audit = Counter()
    candidate_files = defaultdict(list)
    for filename in sorted(source.rglob("*.json")):
        directory = filename.parent.name
        if directory not in ("matches", "mismatches"):
            continue
        rich = directory == "mismatches"
        audit["mismatch files scanned" if rich else "matched files scanned"] += 1
        match = re.fullmatch(r"\d+_returned_(\d+)" if rich else r"(\d+)", filename.stem)
        if not match or int(match[1]) not in fixtures:
            audit["outside indexed fixture scope"] += 1
            continue
        candidate_files[int(match[1])].append((filename, rich))
    accepted = {}
    for mid, files in candidate_files.items():
        # Multiple requests often returned exactly the same actual fixture.
        compact = [item for item in files if not item[1]]
        rich = [item for item in files if item[1]]
        for candidates in (compact, rich):
            for filename, is_rich in candidates:
                try:
                    record = snapshot(filename, fixtures[mid], is_rich)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                    audit["invalid fixture or payload"] += 1
                    audit[f"invalid: {type(error).__name__}: {error}"] += 1
                    continue
                previous = accepted.get(mid)
                if previous is None or detail_quality(record) > detail_quality(previous):
                    if include_source:
                        record["source_file"] = filename.relative_to(source).as_posix()
                    accepted[mid] = record
                break
    records = sorted(accepted.values(), key=lambda row: (row["kickoff"], row["id"]))
    if not records:
        raise ValueError("No verified match observations")
    return fixtures, records, dict(audit)


def eda(source, out):
    fixtures, records, audit = ingest(source)
    write_eda(fixtures, records, audit, out)


def write_eda(fixtures, records, audit, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    expected = Counter((m["league"], m["season"]) for m in fixtures.values())
    observed = Counter((m["league"], m["season"]) for m in records)
    valid = Counter(m["source"] for m in records)
    players = [p for match in records for side in match["sides"] for p in side["players"]]
    sides = [side for match in records for side in match["sides"]]
    coverage = [{
        "league": league, "season": season, "fixtures": count, "detailed_matches": observed[(league, season)],
        "coverage": observed[(league, season)] / count,
    } for (league, season), count in sorted(expected.items())]
    report = {
        "indexed_fixtures": len(fixtures), "accepted_matches": len(records), "sources_used": dict(valid),
        "coverage": coverage, "appeared_player_matches": len(players),
        "distinct_players": len({p["id"] for p in players}),
        "rated_appearances": sum(p["rating"] is not None for p in players),
        "starter_rows": sum(p["starter"] for p in players),
        "starter_roles_known": sum(p["starter"] and p["role"] is not None for p in players),
        "coach_side_observations": sum(bool(side["coach"]) for side in sides),
        "formation_side_observations": sum(bool(side["formation"]) for side in sides),
        "team_stats_side_observations": sum(bool(side["stats"]) for side in sides),
        "audit": audit,
    }
    write_json(out / "eda_summary.json", report)
    write_json(out / "verified_matches.json", records)
    import pandas as pd
    pd.DataFrame(coverage).to_csv(out / "eda_match_coverage.csv", index=False)
    labels = ["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1"]
    seasons = sorted({m["season"] for m in fixtures.values()})
    heat = np.array([[100 * observed[(league, season)] / max(1, expected[(league, season)])
                      for season in seasons] for league in LEAGUES])
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    maximum = max(15.0, float(heat.max()))
    img = ax.imshow(heat, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
    ax.set(xticks=range(len(seasons)), xticklabels=seasons, yticks=range(len(labels)), yticklabels=labels,
           title="Verified FotMob match coverage by league and season")
    for y in range(heat.shape[0]):
        for x in range(heat.shape[1]):
            ax.text(x, y, f"{heat[y, x]:.1f}%", ha="center", va="center",
                    color="white" if heat[y, x] > .62 * maximum else "#18324b")
    fig.colorbar(img, ax=ax, label="Share of indexed fixtures (%)")
    fig.savefig(out / "match_coverage.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for starter, color, label in [(True, "#245686", "Starters"), (False, "#d68f3d", "Substitutes used")]:
        ratings = [p["rating"] for p in players if p["starter"] == starter and p["rating"] is not None]
        if ratings:
            ax.hist(ratings, bins=np.linspace(2, 10, 33), density=True, histtype="step", linewidth=2,
                    color=color, label=f"{label} (n={len(ratings):,})")
    ax.set(xlabel="FotMob rating", ylabel="Density", title="Rated appearances in verified matches")
    ax.legend(frameon=False)
    fig.savefig(out / "rating_distribution.png", dpi=180)
    plt.close(fig)
    print(f"EDA complete: {len(records)}/{len(fixtures)} verified matches, {len(players)} player appearances.", flush=True)


def rollup(records):
    teams = defaultdict(list)
    by_player = defaultdict(list)
    by_league_role = defaultdict(list)
    by_role = defaultdict(list)
    for match in records:
        kickoff = utc(match["kickoff"])
        for side in match["sides"]:
            game = {**side, "day": kickoff.date(), "kickoff": kickoff, "id": match["id"],
                    "season": match["season"], "league": match["league"]}
            ratings = defaultdict(list)
            for player in game["players"]:
                if player["starter"] and player["role"] and player["rating"] is not None:
                    ratings[player["role"]].append(player["rating"])
                by_player[player["id"]].append({**player, "club": side["club"], "kickoff": kickoff,
                                               "day": kickoff.date(), "match_id": match["id"],
                                               "season": match["season"]})
            game["roles"] = {role: mean(values) for role, values in ratings.items()}
            game["xi"] = {p["id"] for p in game["players"] if p["starter"]}
            teams[side["club"]].append(game)
            if len(game["xi"]) == 11:
                for role, value in game["roles"].items():
                    by_league_role[(game["league"], role)].append((game["day"], value))
                    by_role[role].append((game["day"], value))
    return teams, by_player, by_league_role, by_role


def prior_games(games, cutoff, days=180):
    lower = cutoff - timedelta(days=days)
    return [game for game in games if lower <= game["day"] < cutoff]


def coach_style(recent, cutoff):
    result = dict.fromkeys((*STYLE_NUMERIC, "coach_formation"))
    latest = next((game for game in reversed(recent) if game["coach"]), None)
    if latest is None or (cutoff - latest["day"]).days > 90:
        return result
    observations = [game for game in recent if game["coach"] == latest["coach"]]
    formations = Counter(game["formation"] for game in observations if game["formation"])
    stats = [game["stats"] for game in observations]
    result["coach_matches"] = len(observations)
    result["coach_formation"] = formations.most_common(1)[0][0] if formations else None
    for feature in ("possession", "xg", "shots", "box_touches"):
        result[f"coach_{feature}"] = average(row.get(feature) for row in stats)
    for feature, a, b in (("opp_half_pass_share", "opposition_half_passes", "own_half_passes"),
                          ("set_play_xg_share", "set_play_xg", "open_play_xg")):
        known = [(row[a], row[b]) for row in stats if a in row and b in row]
        denominator = sum(x+y for x, y in known)
        result[f"coach_{feature}"] = sum(x for x, _ in known) / denominator if denominator else None
    return result


def prior_metric_rate(players, metric):
    known = [(row["metrics"].get(metric), row["minutes"]) for row in players
             if row["minutes"] is not None and row["metrics"].get(metric) is not None]
    return 90 * sum(v for v, _ in known) / sum(m for _, m in known) if known else None


def build_squad(teams, by_league_role, by_role, *, forecast_clubs=None, forecast_season=None):
    import numpy as np

    counts = Counter()
    rows = []
    forecasting = forecast_clubs is not None
    if forecasting and forecast_season is None:
        raise ValueError("Supply the season for a preseason forecast")
    club_ids = sorted(forecast_clubs if forecasting else teams)
    for club in club_ids:
        games = teams.get(club, [])
        seasons = [forecast_season] if forecasting else sorted({game["season"] for game in games})
        for season in seasons:
            year = int(season[:4])
            decision = date(year, 11, 1) if year == 2021 else date(year, 7, 1)
            outcome_end = date(year + 1, 7, 1)
            outcome = [g for g in games if g["season"] == season and decision <= g["day"] < outcome_end
                       and len(g["xi"]) == 11]
            recent = [g for g in prior_games(games, decision) if len(g["xi"]) == 11][-10:]
            if len(recent) < 3:
                counts["club_season_lt3_history_matches"] += 1
                continue
            occurrences = Counter(pid for game in recent for pid in game["xi"])
            xi = max(recent, key=lambda game: (sum(occurrences[pid] for pid in game["xi"]), game["kickoff"]))
            full_prior = [p for game in recent for p in game["players"] if p["starter"] and p["id"] in xi["xi"]]
            style = coach_style(prior_games(games, decision), decision)
            league = forecast_clubs[club] if forecasting else (outcome[0]["league"] if outcome else xi["league"])
            for position in POSITIONS:
                future = [g["roles"][position] for g in outcome if position in g["roles"]]
                if not forecasting and len(future) < 3:
                    counts["role_lt3_outcome_matches"] += 1
                    continue
                since = decision - timedelta(days=730)
                distribution = [r for day, r in by_league_role[(league, position)] if since <= day < decision]
                if len(distribution) < 20:
                    distribution = [r for day, r in by_role[position] if since <= day < decision]
                if len(distribution) < 20:
                    counts["role_lt20_benchmark_observations"] += 1
                    continue
                cutoff = float(np.quantile(distribution, .25))
                assigned = {p["id"] for p in xi["players"] if p["starter"] and p["role"] == position}
                if not assigned:
                    counts["role_absent_from_predecision_xi"] += 1
                    continue
                prior = [g["roles"][position] for g in recent if position in g["roles"]]
                selected = [p for p in full_prior if p["id"] in assigned and p["role"] == position]
                rows.append({
                    "event_id": f"{club}/{season}", "club_id": club, "season": season, "league": league,
                    "position": position, "decision_date": decision, "label_end": outcome_end,
                    "label": None if forecasting else int(sum(r < cutoff for r in future) * 2 >= len(future)),
                    "benchmark": cutoff, "outcome_rated_matches": None if forecasting else len(future), "xi_match": xi["id"],
                    "xi_matches": len(recent), "xi_role_count": len(assigned), "xi_formation": xi["formation"],
                    "xi_role_mean_rating": average(p["rating"] for p in selected),
                    "xi_role_start_share": average(occurrences[pid] / len(recent) for pid in assigned),
                    "xi_role_rating_coverage": sum(p["rating"] is not None for p in selected) / len(selected)
                        if selected else None,
                    "xi_mean_rating": average(p["rating"] for p in full_prior),
                    "recent_role_weak_rate": sum(r < cutoff for r in prior) / len(prior) if prior else None,
                    "recent_role_rated_matches": len(prior),
                    "xi_role_chances_p90": prior_metric_rate(selected, "chances"),
                    "xi_role_interceptions_p90": prior_metric_rate(selected, "interceptions"),
                    **style,
                })
    counts["labelled_rows"] = len(rows)
    return rows, dict(counts)


def build_transfer(teams, by_player):
    arrival_history = {
        pid: [{**row, "club_id": row["club"], "club": None} for row in history]
        for pid, history in by_player.items()
    }
    arrivals, ambiguous = infer_arrivals(arrival_history)
    labelled = []
    counts = Counter(inferred_arrivals=len(arrivals), ambiguous_player_dates=len(ambiguous))
    study_end = date(2026, 7, 1)
    spells = defaultdict(list)
    for arrival in arrivals:
        spells[arrival["player_id"]].append(arrival)
    for player_id, moves in spells.items():
        history = by_player[player_id]
        appearance_by_match = {row["match_id"]: row for row in history}
        for index, arrival in enumerate(moves):
            destination = arrival["destination_club_id"]
            first = appearance_by_match[arrival["first_destination_match_id"]]
            start = first["day"]
            arrival_season = int(first["season"][:4])
            prior_season = f"{arrival_season-1}/{arrival_season}"
            before = [p for p in history if p["day"] < start and p["club"] == arrival["origin_club_id"]
                      and p["season"] == prior_season]
            origin_rated = [p for p in before if p["rating"] is not None]
            if not origin_rated:
                counts["no_previous_origin_season_rating"] += 1
                continue
            roles = Counter(p["role"] for p in before if p["starter"] and p["role"])
            if not roles:
                counts["no_prearrival_role"] += 1
                continue
            position = sorted(roles, key=lambda r: (-roles[r], r))[0]
            end = start + timedelta(days=180)
            if index + 1 < len(moves):
                end = min(end, date.fromisoformat(moves[index + 1]["start_date"]))
            if end > study_end:
                counts["right_censored_spells"] += 1
                continue
            observed = [p["rating"] for p in history if p["club"] == destination and
                        start <= p["day"] < end and p["starter"] and p["role"] == position and p["rating"] is not None]
            if len(observed) < 3:
                counts["lt3_rated_destination_role_starts"] += 1
                continue
            recent = prior_games(teams[destination], start)[-10:]
            role_history = [g["roles"][position] for g in recent if position in g["roles"]]
            incumbents = {p["id"] for g in recent for p in g["players"] if p["starter"] and p["role"] == position}
            home_league = next((g["league"] for g in teams[destination] if g["id"] == first["match_id"]), None)
            role_before = [p for p in before if p["starter"] and p["role"] == position]
            style = coach_style(prior_games(teams[destination], start), start)
            labelled.append({
                "event_id": f"{player_id}/{destination}/{start}", "player_id": player_id,
                "player_name": first["name"], "origin_club_id": arrival["origin_club_id"],
                "destination_club_id": destination, "arrival_date": start, "label_end": end,
                "role": position, "destination_league": home_league, "prior_season": prior_season,
                "prior_average_rating": average(p["rating"] for p in origin_rated),
                "prior_rated_matches": len(origin_rated), "prior_role_starts": len(role_before),
                "prior_role_avg_rating": average(p["rating"] for p in role_before),
                "prior_npxg_p90": prior_metric_rate(before, "npxg"),
                "prior_xa_p90": prior_metric_rate(before, "xa"),
                "prior_interceptions_p90": prior_metric_rate(before, "interceptions"),
                "destination_role_rated_matches": len(role_history),
                "destination_role_avg_rating": average(role_history),
                "destination_role_incumbents": len(incumbents) if recent else None,
                "role_rated_matches": len(observed), "observed_role_rating": mean(observed),
                **style,
            })
    counts["labelled_rows"] = len(labelled)
    return labelled, dict(counts)


SQUAD_FEATURES = (
    "xi_matches", "xi_role_count", "xi_role_mean_rating", "xi_role_start_share",
    "xi_role_rating_coverage", "xi_mean_rating", "recent_role_weak_rate", "recent_role_rated_matches",
    "xi_role_chances_p90", "xi_role_interceptions_p90", *STYLE_NUMERIC,
)
TRANSFER_FEATURES = (
    "prior_average_rating", "prior_rated_matches", "prior_role_starts", "prior_role_avg_rating",
    "prior_npxg_p90", "prior_xa_p90", "prior_interceptions_p90",
    "destination_role_rated_matches", "destination_role_avg_rating", "destination_role_incumbents",
    *STYLE_NUMERIC,
)


def split_table(rows, decision, squad):
    import pandas as pd

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No labelled rows survived the input and target criteria")
    left, right = date(2024, 7, 1), date(2025, 7, 1)
    t = frame[decision]
    e = frame["label_end"]
    frame["split"] = "purged"
    frame.loc[(t < left) & (e <= left), "split"] = "train"
    frame.loc[(t >= left) & (t < right) & (e <= right), "split"] = "validation"
    frame.loc[t >= right, "split"] = "test"
    names = ("train", "validation", "test")
    parts = [frame[frame.split.eq(part)] for part in names]
    primary = {part: len(sub) for part, sub in zip(names, parts)}
    primary["purged"] = int(frame.split.eq("purged").sum())
    primary_ok = all(not part.empty and (not squad or part.label.nunique() == 2) for part in parts)
    if primary_ok:
        protocol = {"primary_counts": primary, "evaluation": "chronological train/validation/test",
                    "cutoffs": [str(left), str(right)]}
        return frame, parts, protocol

    # Keep the same held-out season. At its first observed decision, use all earlier mature labels.
    if not parts[2].empty:
        cutoff = parts[2][decision].min()
        frame["split"] = "purged"
        frame.loc[(t < cutoff) & (e <= cutoff), "split"] = "train"
        frame.loc[t >= right, "split"] = "test"
        parts = [frame[frame.split.eq(part)] for part in names]
        protocol = {"primary_counts": primary, "evaluation": "exploratory chronological train/test",
                    "cutoffs": [str(cutoff)], "threshold_policy": "fixed 0.5 for squad gap"}
        return frame, parts, protocol
    return frame, parts, {"primary_counts": primary, "evaluation": "blocked", "cutoffs": [str(left), str(right)]}


def fit_models(frame, parts, squad, protocol):
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                                 precision_recall_curve, root_mean_squared_error)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier, XGBRegressor

    train, val, test = parts
    target = "label" if squad else "observed_role_rating"
    split = {}
    for part, sub in zip(("train", "validation", "test"), parts):
        split[part] = {"rows": len(sub), "events": int(sub.event_id.nunique()),
                       "with_coach_style": int(sub.coach_matches.notna().sum())}
        if squad:
            split[part]["positives"] = int(sub[target].sum())
    result = {**protocol, "split": split,
              "purged": int(frame.split.eq("purged").sum()), "models": {}}
    if train.empty or test.empty or (squad and (train[target].nunique() < 2 or test[target].nunique() < 2)):
        result["blocked"] = "A required chronological fold is empty or has only one squad-gap label class."
        return result, pd.DataFrame()
    ytrain, yval, ytest = (part[target].to_numpy() for part in parts)
    cols, cats = ((SQUAD_FEATURES, ("position", "league", "xi_formation", "coach_formation")) if squad
                  else (TRANSFER_FEATURES, ("role", "destination_league", "coach_formation")))

    # Preserve nulls on disk. Use train-fold statistics only when a model needs numeric imputation.
    available_num = [col for col in cols if train[col].notna().any()]
    available_cat = [col for col in cats if train[col].notna().any()]
    missing_in_train = [col for col in (*cols, *cats) if col not in available_num + available_cat]
    result["features"] = {"numeric": available_num, "categorical": available_cat, "unavailable_in_train": missing_in_train}
    if not available_num and not available_cat:
        result["blocked"] = "All training features are missing."
        return result, pd.DataFrame()

    def preprocessor(numeric_cols, categorical_cols, tree=False):
        steps = []
        if numeric_cols:
            numeric_steps = "passthrough" if tree else make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            )
            steps.append(("numeric", numeric_steps, numeric_cols))
        if categorical_cols:
            encoder = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore", drop=None if tree else "first", sparse_output=False),
            )
            steps.append(("categorical", encoder, categorical_cols))
        return ColumnTransformer(steps)

    def design(sub):
        copy = sub.copy()
        for c in available_cat:
            copy[c] = copy[c].astype(object).where(copy[c].notna(), np.nan)
        for c in available_num:
            copy[c] = pd.to_numeric(copy[c], errors="coerce")
        return copy

    train_x, val_x, test_x = (design(part) for part in parts)
    other = "position" if squad else "role"
    predictions = pd.concat([val, test], ignore_index=True)[["event_id", "split", other, target]].copy()

    def evaluate(y_hat_val, y_hat_test):
        if squad:
            cutoff = .5
            if len(yval):
                p, r, thresholds = precision_recall_curve(yval, y_hat_val)
                f1 = np.divide(2*p[:-1]*r[:-1], p[:-1]+r[:-1], out=np.zeros(len(thresholds)),
                               where=(p[:-1]+r[:-1]) > 0)
                cutoff = float(thresholds[np.flatnonzero(np.isclose(f1, f1.max()))[-1]])
            flags = y_hat_test >= cutoff
            tp = int(np.sum(flags & (ytest == 1)))
            return {"ap": float(average_precision_score(ytest, y_hat_test)),
                    "brier": float(brier_score_loss(ytest, y_hat_test)),
                    "precision": tp / int(flags.sum()) if flags.any() else 0.0,
                    "recall": tp / int(ytest.sum()), "validation_cutoff": cutoff, "test_flags": int(flags.sum())}
        return {"mae": float(mean_absolute_error(ytest, y_hat_test)),
                "rmse": float(root_mean_squared_error(ytest, y_hat_test)),
                "bias": float(np.mean(y_hat_test - ytest))}

    def remember(name, predictions_by_seed):
        scores = []
        for seed, (pred_val, pred_test) in predictions_by_seed.items():
            predictions[name if seed is None else f"{name}_{seed}"] = np.concatenate((pred_val, pred_test))
            scores.append(evaluate(pred_val, pred_test))
        result["models"][name] = {
            name: {"mean": float(np.mean([score[name] for score in scores])),
                   "sd": float(np.std([score[name] for score in scores], ddof=1)) if len(scores) > 1 else None}
            for name in scores[0]
        }

    center = float(np.mean(ytrain))

    def paired(predict):
        return (predict(val_x) if len(val) else np.array([], dtype=float), predict(test_x))

    if squad:
        remember("recent_weak_rate", {None: tuple(
            part.recent_role_weak_rate.fillna(center).to_numpy(dtype=float) for part in (val, test)
        )})
    else:
        remember("training_mean", {None: (np.full(len(val), center), np.full(len(test), center))})
        simple = make_pipeline(preprocessor(["prior_average_rating"], ["role"]), LinearRegression())
        simple.fit(train_x, ytrain)
        remember("rating_and_position_ols", {None: paired(simple.predict)})

    linear = LogisticRegression(C=.3, max_iter=1500) if squad else LinearRegression()
    full = make_pipeline(preprocessor(available_num, available_cat), linear)
    full.fit(train_x, ytrain)
    predict = (lambda part: full.predict_proba(part)[:, 1]) if squad else full.predict
    remember("logistic" if squad else "full_ols", {None: paired(predict)})

    scores = {}
    xgb = XGBClassifier if squad else XGBRegressor
    for seed in SEEDS:
        booster = make_pipeline(preprocessor(available_num, available_cat, tree=True), xgb(
            n_estimators=60, max_depth=2, learning_rate=.05, reg_lambda=3, min_child_weight=3,
            subsample=.85, colsample_bytree=.85, tree_method="hist", n_jobs=2, random_state=seed))
        booster.fit(train_x, ytrain)
        if squad:
            scores[seed] = paired(lambda part: booster.predict_proba(part)[:, 1])
        else:
            scores[seed] = paired(booster.predict)
    remember("xgboost", scores)
    return result, predictions


def train(out):
    import pandas as pd

    records = load(out / "verified_matches.json")
    teams, players, by_league_role, by_role = rollup(records)
    results = {}
    for name in ("squad_gap", "transfer_fit"):
        is_squad = name == "squad_gap"
        rows, audit = (build_squad(teams, by_league_role, by_role) if is_squad
                       else build_transfer(teams, players))
        print(f"{name}: {len(rows)} labelled rows, {audit}", flush=True)
        try:
            frame, parts, protocol = split_table(rows, "decision_date" if is_squad else "arrival_date", is_squad)
        except ValueError as error:
            results[name] = {"audit": audit, "blocked": str(error), "models": {}}
            continue
        frame.to_csv(out / f"{name}_features_and_splits.csv", index=False)
        result, predictions = fit_models(frame, parts, is_squad, protocol)
        if not predictions.empty:
            predictions.to_csv(out / f"{name}_predictions.csv", index=False)
        # Count nulls in the engineered feature columns, rather than all metadata columns.
        numeric, cats = ((SQUAD_FEATURES, ("position", "league", "xi_formation", "coach_formation")) if is_squad
                         else (TRANSFER_FEATURES, ("role", "destination_league", "coach_formation")))
        keys = list(numeric + cats)
        missing = frame.groupby("split")[keys].apply(lambda sub: sub.isna().mean(), include_groups=False)
        missing.T.to_csv(out / f"{name}_missingness.csv")
        results[name] = {"audit": audit, **result}
        write_json(out / "model_metrics.json", results)
        print(f"{name}: {result.get('split')}", flush=True)
    write_json(out / "model_metrics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("eda", "train", "all"), default="all")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage in ("eda", "all"):
        eda(args.source, args.out)
    if args.stage in ("train", "all"):
        train(args.out)


if __name__ == "__main__":
    main()
