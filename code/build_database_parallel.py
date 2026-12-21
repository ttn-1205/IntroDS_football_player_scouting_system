"""Collect raw FotMob match payloads with parallel Chromium workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import sys
from threading import Event, Lock
import time

import build_database as fotmob


from pipeline_paths import FOTMOB_REFRESHED

OUTPUT = FOTMOB_REFRESHED


def match_detail_url(match_id):
    return f"{fotmob.BASE_URL}/match/{match_id}"


def validate_fixture_identity(page, fixture):
    general = page["general"]
    if fotmob.match_id_from(page) != fixture["match_id"] or general.get("finished") is not True:
        raise ValueError("Returned match has the wrong ID or is unfinished")
    actual = (
        int(general["leagueId"]),
        int(general["homeTeam"]["id"]),
        int(general["awayTeam"]["id"]),
        datetime.fromisoformat(general["matchTimeUTCDate"].replace("Z", "+00:00")),
    )
    expected = (
        int(fixture["league_id"]),
        int(fixture["home_team_id"]),
        int(fixture["away_team_id"]),
        datetime.fromisoformat(fixture["utc_time"].replace("Z", "+00:00")),
    )
    if actual != expected:
        raise ValueError("Returned league, clubs or kickoff differ from the fixture catalogue")
    status = (page.get("header") or {}).get("status") or {}
    actual_score = re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*", str(status.get("scoreStr")))
    expected_score = re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*", str(fixture.get("score")))
    if actual_score and expected_score and actual_score.groups() != expected_score.groups():
        raise ValueError("Returned score differs from the fixture catalogue")


def already_refreshed(path, fixture):
    try:
        record = json.loads(path.read_bytes())
        if (record.get("format") != "fotmob_raw_v1"
                or record["requested_match_id"] != fixture["match_id"]
                or record["returned_match_id"] != fixture["match_id"]
                or record["source"].get("request_url") != match_detail_url(fixture["match_id"])):
            return False
        validate_fixture_identity(record["payload"], fixture)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def discover_fixtures(client, leagues, seasons):
    fixtures = {}
    sources = []
    for league in leagues:
        for season in seasons:
            matches, url = fotmob.read_fixtures(client, league, season)
            for fixture in matches:
                match_id = fixture["match_id"]
                if match_id in fixtures:
                    raise ValueError(f"Match ID {match_id} appears in multiple league-season lists")
                fixtures[match_id] = fixture
            sources.append({"league": league, "season": season, "match_count": len(matches), "url": url})
            print(f"{league} {season}: {len(matches)} finished fixtures", flush=True)
    ordered = sorted(fixtures.values(), key=lambda fixture: (fixture["utc_time"] or "", fixture["match_id"]))
    return ordered, sources


class CrawlQueue:
    def __init__(self, jobs, delay, next_request):
        self.jobs = SimpleQueue()
        for job in jobs:
            self.jobs.put(job)
        self.delay = delay
        self.next_request = next_request
        self.lock = Lock()
        self.stop = Event()

    def next_job(self):
        with self.lock:
            if self.stop.is_set():
                return None
            try:
                job = self.jobs.get_nowait()
            except Empty:
                return None
            delay = max(0.0, self.next_request - time.monotonic())
            if self.stop.wait(delay):
                return None
            self.next_request = time.monotonic() + self.delay
            return job


def export_match(context, fixture, output):
    requested_id = fixture["match_id"]
    match_url = match_detail_url(requested_id)
    page, method, source_url = fotmob.collect_browser_match(context, match_url, requested_id)
    record = fotmob.capture_record(requested_id, page, method, match_url, source_url)
    record["format"] = "fotmob_raw_v1"
    record["source"]["request_url"] = match_url
    record["requested_fixture"] = fixture
    actual_id = record["returned_match_id"]
    if actual_id == requested_id:
        validate_fixture_identity(page, fixture)
        fotmob.write_json(output / "matches" / f"{requested_id}.json", record)
        print(f"{requested_id}: raw payload saved", flush=True)
        return "saved", requested_id

    relative_path = Path("mismatches") / f"{requested_id}_returned_{actual_id}.json"
    fotmob.write_json(output / relative_path, record)
    print(f"{requested_id}: received {actual_id}; saved to {relative_path}", flush=True)
    return "mismatch", {
        "requested_match_id": requested_id,
        "returned_match_id": actual_id,
        "file": relative_path.as_posix(),
    }


def crawl_worker(queue, events, client, output, browser_executable):
    active = None
    try:
        if queue.stop.is_set():
            return
        with fotmob.open_match_browser(browser_executable) as context:
            while (active := queue.next_job()) is not None:
                try:
                    client.check_url(match_detail_url(active["match_id"]))
                    event = export_match(context, active, output)
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    event = "failed", {
                        "match_id": active["match_id"],
                        "url": match_detail_url(active["match_id"]),
                        "error": str(error),
                    }
                    print(f"{active['match_id']}: {error}", file=sys.stderr, flush=True)
                events.put(event)
                active = None
    except Exception as error:
        queue.stop.set()
        reason = str(error) if isinstance(error, OSError) else f"{type(error).__name__}: {error}"
        if active is not None:
            events.put(("failed", {
                "match_id": active["match_id"],
                "url": match_detail_url(active["match_id"]),
                "error": reason,
            }))
        events.put(("stopped", reason))


def crawl_matches(jobs, args, client):
    events = SimpleQueue()
    selected = jobs[:args.limit]
    threads = min(args.workers, len(selected))
    if threads:
        queue = CrawlQueue(selected, client.delay, client.next_request)
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="fotmob") as pool:
            try:
                futures = [
                    pool.submit(crawl_worker, queue, events, client, args.out, args.browser_executable)
                    for _ in range(threads)
                ]
                for future in as_completed(futures):
                    future.result()
            except KeyboardInterrupt:
                queue.stop.set()
                events.put(("stopped", "Interrupted by user"))
            except Exception as error:
                queue.stop.set()
                events.put(("stopped", f"Worker error: {error}"))

    outcomes = {"saved": [], "mismatch": [], "failed": [], "stopped": []}
    while not events.empty():
        kind, value = events.get_nowait()
        outcomes[kind].append(value)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5, help="Maximum parallel Chromium workers")
    parser.add_argument("--delay", type=float, default=3.0, help="Minimum seconds between page starts across all workers")
    parser.add_argument("--league", choices=fotmob.LEAGUES)
    parser.add_argument("--season", choices=fotmob.SEASONS)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--ids-only", action="store_true", help="Fetch only the live fixture list")
    parser.add_argument("--resume", action="store_true", help="Skip verified captures already refreshed via /match/ID")
    parser.add_argument("--use-saved-fixtures", action="store_true",
                        help="Use the matching fixture list already in --out instead of fetching the league page")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Try at most N match-detail pages")
    selection.add_argument("--match-id", type=int, help="Fetch just this ID from the live fixture list")
    args = parser.parse_args()
    if args.workers < 1 or not 2 <= args.delay < float("inf") or (args.limit is not None and args.limit < 1):
        parser.error("Use positive workers and limit, and a finite delay of at least 2 seconds")
    if args.ids_only and (args.limit is not None or args.match_id is not None):
        parser.error("--ids-only cannot be combined with --limit or --match-id")

    leagues = (args.league,) if args.league else fotmob.LEAGUES
    seasons = (args.season,) if args.season else fotmob.SEASONS
    league_tag = args.league or "all_leagues"
    season_tag = args.season.replace("/", "-") if args.season else "all_seasons"
    suffix = f"{league_tag}_{season_tag}"
    match_ids_path = args.out / f"match_ids_{suffix}.json"
    report_path = args.out / f"run_report_{suffix}.json"
    try:
        client = fotmob.PublicPages(args.delay)
        if args.use_saved_fixtures:
            fixtures = json.loads(match_ids_path.read_bytes())["matches"]
            if (not fixtures or len({fixture["match_id"] for fixture in fixtures}) != len(fixtures)
                    or any(fixture["league"] not in leagues or fixture["season"] not in seasons
                           or fixture["finished"] is not True for fixture in fixtures)):
                raise ValueError("Saved fixture list is empty or inconsistent with the selected scope")
        else:
            fixtures, sources = discover_fixtures(client, leagues, seasons)
            fotmob.write_json(match_ids_path, {
                "provider": "FotMob",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "sources": sources,
                "match_count": len(fixtures),
                "match_ids": [fixture["match_id"] for fixture in fixtures],
                "matches": fixtures,
            })
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Could not collect and save the live fixture list: {error}\n")

    print(f"{'Loaded' if args.use_saved_fixtures else 'Saved'} {len(fixtures)} distinct fixture IDs "
          f"{'from' if args.use_saved_fixtures else 'to'} {match_ids_path}", flush=True)
    if args.ids_only:
        return 0
    if args.match_id is not None:
        fixtures = [fixture for fixture in fixtures if fixture["match_id"] == args.match_id]
        if not fixtures:
            parser.error("The requested finished match was not found in the selected league-season lists")

    jobs = [
        fixture for fixture in fixtures
        if not args.resume or not already_refreshed(
            args.out / "matches" / f"{fixture['match_id']}.json", fixture
        )
    ]
    resumed = len(fixtures) - len(jobs)
    outcomes = crawl_matches(jobs, args, client)
    saved = outcomes["saved"]
    mismatches = sorted(outcomes["mismatch"], key=lambda row: row["requested_match_id"])
    failed = sorted(outcomes["failed"], key=lambda row: row["match_id"])
    stopped = outcomes["stopped"][0] if outcomes["stopped"] else None
    attempted = set(saved)
    attempted.update(row["requested_match_id"] for row in mismatches)
    attempted.update(row["match_id"] for row in failed)
    unattempted = [fixture["match_id"] for fixture in jobs if fixture["match_id"] not in attempted]
    try:
        fotmob.write_json(report_path, {
            "selected_count": len(fixtures),
            "already_exported": resumed,
            "saved": len(saved),
            "mismatches": mismatches,
            "failed": failed,
            "unattempted_match_ids": unattempted,
            "stopped_reason": stopped,
        })
    except OSError as error:
        parser.exit(1, f"Could not save the run report: {error}\n")
    if stopped:
        print(f"Stopped: {stopped}", file=sys.stderr)
    print(
        f"Saved: {len(saved)}. Mismatches saved: {len(mismatches)}. Resumed: {resumed}. "
        f"Failed: {len(failed)}. Unattempted: {len(unattempted)}."
    )
    return int(bool(failed or stopped or mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
