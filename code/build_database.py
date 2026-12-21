"""Collect Big Five fixtures and player-match statistics from public FotMob pages."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import parse_qs, urldefrag, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser


BASE_URL = "https://www.fotmob.com"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)
from pipeline_paths import RUNS

OUTPUT = RUNS / "fotmob_serial_capture"
LEAGUES = {
    "premier_league": (47, "premier-league"),
    "la_liga": (87, "laliga"),
    "bundesliga": (54, "bundesliga"),
    "serie_a": (55, "serie"),
    "ligue_1": (53, "ligue-1"),
}
SEASONS = tuple(f"{year}/{year + 1}" for year in range(2021, 2026))
PUBLIC_PATH = re.compile(
    r"/(?:[a-z]{2}(?:-[A-Za-z]{2})?/)?"
    r"(?:leagues/[0-9]+/(?:table|matches)(?:/[^/]+)?|matches/[^/]+/[^/]+|match/[0-9]+)/?"
)
ROBOTS_URL = f"{BASE_URL}/robots.txt"
MAX_BYTES = 20 * 1024 * 1024
BLOCK_CODES = {401, 403, 429}
HOSTS = {"fotmob.com", "www.fotmob.com"}


class NextData(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside_data = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self.inside_data = True

    def handle_data(self, data):
        if self.inside_data:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside_data = False


def page_props(html):
    parser = NextData()
    parser.feed(html)
    parser.close()
    if not parser.parts:
        raise ValueError("The public HTML has no embedded FotMob data")
    props = json.loads("".join(parser.parts))["props"]["pageProps"]
    nested = props.get("data")
    if isinstance(nested, dict) and ("general" in nested or "details" in nested):
        return {**props, **nested}
    return props


class PublicPages(HTTPRedirectHandler):
    def __init__(self, delay, timeout=4000):
        self.delay = delay
        self.timeout = timeout
        self.next_request = 0.0
        self.rules = None
        self.opener = build_opener(self)
        robots, _ = self.fetch(ROBOTS_URL, "text/plain")
        rules = RobotFileParser(ROBOTS_URL)
        rules.parse(robots.splitlines())
        if not rules.entries and rules.default_entry is None:
            raise PermissionError("Could not read any rules from FotMob robots.txt")
        self.rules = rules
        request_rate = rules.request_rate(USER_AGENT)
        if request_rate and request_rate.requests:
            self.delay = max(self.delay, request_rate.seconds / request_rate.requests)
        self.delay = max(self.delay, rules.crawl_delay(USER_AGENT) or 0)
        self.next_request = time.monotonic() + self.delay

    def check_url(self, url):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in {"www.fotmob.com", "fotmob.com"}:
            raise PermissionError(f"Unexpected destination: {url}")
        if self.rules is None and parts.path == "/robots.txt":
            return
        if not PUBLIC_PATH.fullmatch(parts.path):
            raise PermissionError(f"Destination is outside the public fixture and match pages: {url}")
        if self.rules is None or not self.rules.can_fetch(USER_AGENT, url):
            raise PermissionError(f"FotMob robots.txt does not allow {url}")

    def wait_for_request(self):
        time.sleep(max(0.0, self.next_request - time.monotonic()))
        self.next_request = time.monotonic() + self.delay

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.check_url(newurl)
        self.wait_for_request()
        return super().redirect_request(req, fp, code, msg, headers, newurl)

    def fetch(self, url, content_type):
        self.check_url(url)
        self.wait_for_request()
        request = Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": content_type,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with self.opener.open(request, timeout=self.timeout) as response:
            actual_type = response.headers.get_content_type()
            if actual_type != content_type:
                raise ValueError(f"Expected {content_type}, received {actual_type}")
            body = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError(f"Response exceeded {MAX_BYTES} bytes")
            charset = response.headers.get_content_charset() or "utf-8-sig"
            return body.decode(charset), response.geturl()

    def get_page(self, url):
        html, final_url = self.fetch(url, "text/html")
        if re.search(r"<title[^>]*>\s*(just a moment|attention required|access denied)", html, re.I):
            raise PermissionError(f"FotMob returned an access challenge: {final_url}")
        return page_props(html), final_url


@contextmanager
def open_match_browser(executable_path=None):
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as error:
        raise OSError("Install Playwright with: python -m pip install playwright") from error

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, executable_path=executable_path)
            try:
                yield browser.new_context(user_agent=USER_AGENT)
            finally:
                browser.close()
    except Error as error:
        raise OSError(f"Chromium: {error}") from error


def match_id_from(payload):
    match_id = str((payload.get("general") or {}).get("matchId"))
    if not match_id.isascii() or not match_id.isdecimal() or int(match_id) <= 0:
        raise ValueError(f"FotMob did not return a valid match ID: {match_id}")
    return int(match_id)


def has_player_stats(payload):
    players = (payload.get("content") or {}).get("playerStats") or {}
    return isinstance(players, dict) and any(
        isinstance(player, dict) and player.get("stats") for player in players.values()
    )


def is_match_response(response):
    url = urlsplit(response.url)
    return url.hostname in HOSTS and url.path == "/api/data/matchDetails"


def collect_browser_match(context, url, requested_id, timeout_ms=20000):
    from playwright.sync_api import Error as PlaywrightError, TimeoutError

    responses = []
    candidates = []
    blocked_status = None
    page = context.new_page()

    def observe(response):
        if is_match_response(response):
            responses.append(response)

    def add_candidate(payload, method, source_url, requested_response=False):
        try:
            actual_id = match_id_from(payload)
        except (AttributeError, TypeError, ValueError):
            return None
        score = (actual_id == requested_id, requested_response, has_player_stats(payload))
        if score[0] and score[2]:
            return payload, method, source_url
        candidates.append((score, payload, method, source_url))
        return None

    def try_embedded_html(source_url):
        try:
            embedded = page.evaluate("document.getElementById('__NEXT_DATA__')?.textContent")
            if embedded:
                raw = json.loads(embedded).get("props", {}).get("pageProps", {})
                nested = raw.get("data")
                if isinstance(nested, dict) and ("general" in nested or "details" in nested):
                    raw = {**raw, **nested}
                return add_candidate(raw, "embedded_html", source_url)
        except (KeyError, TypeError, ValueError, PlaywrightError):
            pass
        try:
            return add_candidate(page_props(page.content()), "embedded_html", source_url)
        except (KeyError, TypeError, ValueError, PlaywrightError):
            return None

    try:
        page.on("response", observe)
        navigation = page.goto(url, wait_until="domcontentloaded", timeout=15000)
        status = navigation.status if navigation else None
        if status in BLOCK_CODES or (status is not None and status >= 500):
            raise OSError(f"FotMob page returned HTTP {status}: {url}")
        if navigation is None or not navigation.ok:
            raise ValueError(f"FotMob page returned HTTP {status}: {url}")

        final_url = page.url
        if urlsplit(final_url).hostname not in HOSTS:
            raise PermissionError(f"Unexpected match page destination: {final_url}")
        if re.search(r"just a moment|attention required|access denied", page.title(), re.I):
            raise PermissionError(f"FotMob returned an access challenge: {final_url}")

        result = try_embedded_html(final_url)
        if result is not None:
            return result

        deadline = time.monotonic() + timeout_ms / 1000
        processed = 0
        while True:
            while processed < len(responses):
                response = responses[processed]
                processed += 1
                query_ids = parse_qs(urlsplit(response.url).query).get("matchId", [])
                requested_response = str(requested_id) in query_ids
                if requested_response and response.status in BLOCK_CODES:
                    blocked_status = response.status
                    continue
                if not response.ok:
                    continue
                try:
                    payload = response.json()
                except (ValueError, PlaywrightError):
                    continue
                result = add_candidate(payload, "browser_response", response.url, requested_response)
                if result is not None:
                    return result

            if blocked_status is not None and candidates:
                break

            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                break
            try:
                page.wait_for_event("response", predicate=is_match_response, timeout=remaining_ms)
            except TimeoutError:
                break

        if not candidates:
            result = try_embedded_html(page.url)
            if result is not None:
                return result

        if candidates:
            _, payload, method, source_url = max(candidates, key=lambda candidate: candidate[0])
            return payload, method, source_url
        if blocked_status is not None:
            raise OSError(f"FotMob match response returned HTTP {blocked_status}: {url}")
        raise ValueError(f"FotMob returned no identifiable match data: {url}")
    finally:
        page.close()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def stat_value(groups, key):
    for group in groups:
        for item in (group.get("stats") or {}).values():
            if item.get("key") == key:
                value = (item.get("stat") or {}).get("value")
                if value is not None:
                    return value
    return None


def player_records(content):
    lineups = content.get("lineup") or {}
    entries = {}
    for side in ("homeTeam", "awayTeam"):
        team = lineups.get(side) or {}
        for group, starter in (("starters", True), ("subs", False)):
            for player in team.get(group) or []:
                if player.get("id") is not None:
                    entries[str(player["id"])] = (team, player, starter)

    stats = {str(key): value for key, value in (content.get("playerStats") or {}).items()}
    records = []
    for player_id in dict.fromkeys([*entries, *stats]):
        team, lineup, starter = entries.get(player_id, ({}, {}, None))
        detail = stats.get(player_id) or {}
        groups = detail.get("stats") or []
        performance = lineup.get("performance") or {}
        minutes = stat_value(groups, "minutes_played")
        rating = stat_value(groups, "rating_title")
        if rating is None:
            rating = performance.get("rating")
        subbed_in = any(
            event.get("type") == "subIn"
            for event in performance.get("substitutionEvents") or []
        )
        appeared = None
        if starter or subbed_in or (minutes is not None and minutes > 0):
            appeared = True
        elif minutes == 0:
            appeared = False

        records.append({
            "player_id": int(player_id),
            "name": detail.get("name") or lineup.get("name"),
            "team_id": detail.get("teamId") or team.get("id"),
            "team_name": detail.get("teamName") or team.get("name"),
            "shirt_number": detail.get("shirtNumber") or lineup.get("shirtNumber"),
            "starter": starter,
            "appeared": appeared,
            "position_id": lineup.get("positionId"),
            "minutes_played": minutes,
            "rating": rating,
            "stats": groups,
            "shotmap": detail.get("shotmap"),
            "lineup_performance": performance,
        })
    return records


def read_fixtures(client, league, season):
    league_id, slug = LEAGUES[league]
    season_query = season.replace("/", "-")
    page, source_url = client.get_page(f"{BASE_URL}/leagues/{league_id}/table/{slug}?season={season_query}")
    details = page.get("details") or {}
    selected_season = str(details.get("selectedSeason", "")).replace("-", "/")
    if str(details.get("id")) != str(league_id) or selected_season != season:
        raise ValueError(f"FotMob returned the wrong league or season: {source_url}")

    matches = (page.get("fixtures") or {}).get("allMatches") or []
    team_count = 18 if league == "bundesliga" or (league == "ligue_1" and season >= "2023/2024") else 20
    expected_pairs = team_count * (team_count - 1)
    regular_season_pairs = set()
    fixtures = {}
    for match in matches:
        round_label = re.fullmatch(r"(?:round\s+)?([0-9]+)", str(match.get("round")).strip(), re.I)
        if not round_label:
            continue
        round_number = int(round_label.group(1))
        if not 1 <= round_number <= 2 * (team_count - 1):
            continue

        home, away = match["home"], match["away"]
        regular_season_pairs.add((int(home["id"]), int(away["id"])))
        status = match.get("status") or {}
        status_reason = (status.get("reason") or {}).get("short")
        if status.get("finished") is not True or status.get("cancelled") or status_reason in {"Ab", "Can"}:
            continue
        match_id = int(match["id"])
        page_url = match.get("pageUrl")
        if not page_url:
            raise ValueError(f"FotMob did not provide a public page URL for match {match_id}")
        url, fragment = urldefrag(urljoin(BASE_URL, page_url))
        if fragment.isdecimal() and int(fragment) != match_id:
            raise ValueError(f"Fixture link points to the wrong match: {url}#{fragment}")
        match_url = f"{url}#{match_id}"
        client.check_url(match_url)
        fixtures[match_id] = {
            "match_id": match_id,
            "league": league,
            "league_id": league_id,
            "season": season,
            "round": round_number,
            "home": home.get("name"),
            "away": away.get("name"),
            "home_team_id": int(home["id"]),
            "away_team_id": int(away["id"]),
            "utc_time": status.get("utcTime"),
            "score": status.get("scoreStr"),
            "status": status_reason,
            "finished": True,
            "match_url": match_url,
        }

    if len(regular_season_pairs) != expected_pairs or not fixtures:
        raise ValueError(
            f"Expected {expected_pairs} home-away pairings, found {len(regular_season_pairs)} "
            f"and {len(fixtures)} finished matches: {source_url}"
        )
    return list(fixtures.values()), source_url


def match_record(fixture, page, source_url, method):
    general = page.get("general") or {}
    match_id = fixture["match_id"]
    if not general:
        raise ValueError("The public HTML does not embed details for this match")
    if str(general.get("matchId")) != str(match_id):
        raise ValueError(
            f"FotMob returned match {general.get('matchId')!r}; expected {match_id}: {source_url}"
        )
    if general.get("finished") is not True:
        raise ValueError("FotMob does not mark this match as finished")
    league_ids = (str(general.get("leagueId")), str(general.get("parentLeagueId")))
    if str(fixture["league_id"]) not in league_ids:
        raise ValueError("Match detail page reports a different league")

    players = player_records(page.get("content") or {})
    with_stats = sum(bool(player["stats"]) for player in players)
    if not with_stats:
        raise ValueError("FotMob page contains no detailed player statistics")

    return {
        "schema_version": 2,
        **fixture,
        "requested_match_id": match_id,
        "returned_match_id": match_id,
        "id_matches": True,
        "kickoff_utc": general.get("matchTimeUTCDate") or fixture["utc_time"],
        "home_team": general.get("homeTeam"),
        "away_team": general.get("awayTeam"),
        "scoreboard": (page.get("header") or {}).get("teams"),
        "source": {
            "url": source_url,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "method": method,
        },
        "player_count": len(players),
        "players_with_stats": with_stats,
        "players": players,
    }


def capture_record(requested_id, payload, method, match_url, source_url):
    actual_id = match_id_from(payload)
    return {
        "match_id": actual_id,
        "requested_match_id": requested_id,
        "returned_match_id": actual_id,
        "id_matches": requested_id == actual_id,
        "match_url": match_url,
        "source": {
            "url": source_url,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "method": method,
        },
        "payload": payload,
    }


def already_exported(path, fixture):
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        return (
            data["schema_version"] == 2
            and data["match_id"] == fixture["match_id"]
            and data["league_id"] == fixture["league_id"]
            and data["season"] == fixture["season"]
            and data["id_matches"] is True
            and data["source"]["method"] in {"browser_response", "embedded_html"}
            and data["players_with_stats"] > 0
            and data["player_count"] == len(data["players"])
            and any(player.get("stats") for player in data["players"])
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Destination for newly collected data")
    parser.add_argument("--league", choices=LEAGUES, help="Collect only one league")
    parser.add_argument("--season", choices=SEASONS, help="Collect only one season, e.g. 2021/2022")
    parser.add_argument("--delay", type=float, default=3.0, help="Minimum seconds between requests")
    parser.add_argument("--browser-executable", type=Path, help="Use an existing Chromium installation")
    parser.add_argument("--ids-only", action="store_true", help="Fetch only the live fixture list")
    parser.add_argument("--resume", action="store_true", help="Skip valid match JSONs created by this version")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, help="Fetch at most N match-detail pages")
    selection.add_argument("--match-id", type=int, help="Fetch just this ID from the discovered fixtures")
    args = parser.parse_args()
    if not 2 <= args.delay < float("inf") or (args.limit is not None and args.limit < 1):
        parser.error("Use a finite delay of at least 2 seconds and a positive limit")
    if args.ids_only and (args.limit is not None or args.match_id is not None):
        parser.error("--ids-only cannot be combined with --limit or --match-id")

    leagues = (args.league,) if args.league else tuple(LEAGUES)
    seasons = (args.season,) if args.season else SEASONS
    fixtures = {}
    sources = []
    try:
        client = PublicPages(args.delay)
        for league in leagues:
            for season in seasons:
                matches, url = read_fixtures(client, league, season)
                for fixture in matches:
                    match_id = fixture["match_id"]
                    if match_id in fixtures:
                        raise ValueError(f"Match ID {match_id} appears in multiple league-season lists")
                    fixtures[match_id] = fixture
                sources.append({"league": league, "season": season, "match_count": len(matches), "url": url})
                print(f"{league} {season}: {len(matches)} finished fixtures", flush=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Could not collect the live fixture list: {error}\n")

    matches = sorted(fixtures.values(), key=lambda match: (match["utc_time"] or "", match["match_id"]))
    write_json(args.out / "match_ids.json", {
        "provider": "FotMob",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "match_count": len(matches),
        "match_ids": [match["match_id"] for match in matches],
        "matches": matches,
    })
    print(f"Saved {len(matches)} distinct fixture IDs to {args.out / 'match_ids.json'}", flush=True)
    if args.ids_only:
        return 0

    if args.match_id is not None:
        if args.match_id not in fixtures:
            parser.error("The requested finished match was not found in the selected league-season lists")
        matches = [fixtures[args.match_id]]

    jobs = []
    resumed = 0
    for fixture in matches:
        path = args.out / "matches" / f"{fixture['match_id']}.json"
        if args.resume and already_exported(path, fixture):
            resumed += 1
        else:
            jobs.append((fixture, path))

    failed = []
    mismatches = []
    saved = 0
    attempted = 0
    stopped = None
    active_fixture = None
    try:
        with ExitStack() as stack:
            if jobs:
                context = stack.enter_context(open_match_browser(args.browser_executable))
            for fixture, path in jobs[:args.limit]:
                match_id = fixture["match_id"]
                match_url = fixture["match_url"]
                active_fixture = fixture
                attempted += 1
                try:
                    client.check_url(match_url)
                    client.wait_for_request()
                    page, method, source_url = collect_browser_match(context, match_url, match_id)
                    actual_id = match_id_from(page)
                    if actual_id == match_id:
                        record = match_record(fixture, page, source_url, method)
                    else:
                        record = capture_record(match_id, page, method, match_url, source_url)
                        record["requested_fixture"] = fixture
                except (ValueError, KeyError, TypeError, AttributeError) as error:
                    failed.append({"match_id": match_id, "url": match_url, "error": str(error)})
                    active_fixture = None
                    print(f"{match_id}: {error}", file=sys.stderr)
                    continue

                if actual_id == match_id:
                    write_json(path, record)
                    saved += 1
                    print(f"{match_id}: {record['players_with_stats']} players with stats", flush=True)
                else:
                    relative_path = Path("mismatches") / f"{match_id}_returned_{actual_id}.json"
                    write_json(args.out / relative_path, record)
                    mismatches.append({
                        "requested_match_id": match_id,
                        "returned_match_id": actual_id,
                        "file": relative_path.as_posix(),
                    })
                    print(f"{match_id}: received {actual_id}; saved to {relative_path}", flush=True)
                active_fixture = None
    except (KeyboardInterrupt, OSError) as error:
        stopped = str(error) if isinstance(error, OSError) else "Interrupted by user"
        if active_fixture is not None:
            failed.append({
                "match_id": active_fixture["match_id"],
                "url": active_fixture["match_url"],
                "error": stopped,
            })

    write_json(args.out / "run_report.json", {
        "selected_count": len(matches),
        "already_exported": resumed,
        "saved": saved,
        "mismatches": mismatches,
        "failed": failed,
        "unattempted_match_ids": [fixture["match_id"] for fixture, _ in jobs[attempted:]],
        "stopped_reason": stopped,
    })
    print(
        f"Saved: {saved}. Mismatches saved: {len(mismatches)}. Resumed: {resumed}. "
        f"Failed: {len(failed)}. Unattempted: {len(jobs) - attempted}."
    )
    return int(bool(failed or stopped or mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
