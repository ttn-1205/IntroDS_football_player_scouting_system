"""Infer dated club arrivals from previously collected FotMob appearances."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import groupby
import json
from pathlib import Path
import sys

from build_database import match_record, write_json


from pipeline_paths import FOTMOB_REFRESHED, RUNS

DEFAULT_MATCHES = FOTMOB_REFRESHED
DEFAULT_OUTPUT = RUNS / "fotmob_arrivals_from_matches"


def load_appearances(root):
    files = root.glob("*.json") if root.name == "matches" else root.rglob("matches/*.json")
    matches = {}
    failed = []
    for path in sorted(files):
        try:
            with path.open(encoding="utf-8-sig") as stream:
                match = json.load(stream)
            if "payload" in match and "players" not in match and match.get("id_matches") is True:
                match = match_record(match["requested_fixture"], match["payload"],
                                     match["source"]["url"], match["source"]["method"])
            if match.get("id_matches") is not True or match.get("finished") is not True:
                continue
            match_id = int(match["match_id"])
            if int(match["returned_match_id"]) != match_id:
                raise ValueError("Match ID disagrees with the returned match ID")
            raw_time = match.get("kickoff_utc") or match["utc_time"]
            kickoff = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
            if kickoff.tzinfo is None:
                raise ValueError("Match kickoff has no time zone")
            kickoff = kickoff.astimezone(timezone.utc)
            club_ids = {int(match["home_team_id"]), int(match["away_team_id"])}
            appearances = {}
            for player in match["players"]:
                minutes = player.get("minutes_played")
                played = player.get("appeared") is True or player.get("starter") is True
                if not played and not (minutes is not None and float(minutes) > 0):
                    continue
                player_id = int(player["player_id"])
                club_id = int(player["team_id"])
                if club_id not in club_ids:
                    raise ValueError(f"Player {player_id} has a club outside the matched fixture")
                if player_id in appearances and appearances[player_id]["club_id"] != club_id:
                    raise ValueError(f"Player {player_id} is listed for both clubs")
                appearances[player_id] = {
                    "club_id": club_id,
                    "club": player.get("team_name"),
                    "name": player.get("name"),
                    "kickoff": kickoff,
                    "match_id": match_id,
                }
            if match_id not in matches or len(appearances) > len(matches[match_id]):
                matches[match_id] = appearances
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            failed.append({"file": str(path), "error": str(error)})

    by_player = defaultdict(list)
    for appearances in matches.values():
        for player_id, appearance in appearances.items():
            by_player[player_id].append(appearance)
    return by_player, len(matches), failed


def infer_arrivals(by_player):
    arrivals = []
    ambiguous = []
    for player_id, appearances in sorted(by_player.items()):
        appearances.sort(key=lambda row: (row["kickoff"], row["match_id"]))
        previous = None
        for day, daily_rows in groupby(appearances, key=lambda row: row["kickoff"].date()):
            daily = list(daily_rows)
            clubs = {row["club_id"] for row in daily}
            if len(clubs) > 1:
                ambiguous.append({
                    "player_id": player_id,
                    "date": day.isoformat(),
                    "match_ids": [row["match_id"] for row in daily],
                })
                previous = None
                continue

            first = daily[0]
            if previous is not None and previous["club_id"] != first["club_id"]:
                arrivals.append({
                    "player_id": player_id,
                    "player_name": first["name"],
                    "origin_club_id": previous["club_id"],
                    "origin_club": previous["club"],
                    "destination_club_id": first["club_id"],
                    "destination_club": first["club"],
                    "start_date": day.isoformat(),
                    "start_date_basis": "first_observed_appearance",
                    "date_precision": "day",
                    "first_destination_match_id": first["match_id"],
                    "last_origin_match_id": previous["match_id"],
                    "last_origin_appearance_date": previous["kickoff"].date().isoformat(),
                })
            previous = daily[-1]
    return sorted(arrivals, key=lambda row: (row["start_date"], row["player_id"])), ambiguous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches-root", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.matches_root.is_dir():
        parser.error(f"Match directory does not exist: {args.matches_root}")

    by_player, matches_read, failed = load_appearances(args.matches_root)
    if not by_player:
        parser.exit(1, f"No verified player appearances found in {args.matches_root}\n")
    arrivals, ambiguous = infer_arrivals(by_player)
    write_json(args.out / "arrivals.json", arrivals)
    write_json(args.out / "run_report.json", {
        "matches_root": str(args.matches_root.resolve()),
        "verified_matches_read": matches_read,
        "players_with_appearances": len(by_player),
        "inferred_arrivals": len(arrivals),
        "ambiguous_player_dates": ambiguous,
        "failed_matches": failed,
    })
    print(f"Saved {len(arrivals)} inferred arrivals from {len(by_player)} players to {args.out}")
    if ambiguous or failed:
        print(
            f"See run_report.json for {len(ambiguous)} ambiguous player dates and {len(failed)} failed files.",
            file=sys.stderr,
        )
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
