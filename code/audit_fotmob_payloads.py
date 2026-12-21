"""Reconcile saved match payloads by content against the Big Five catalogue."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from run_new_database_models import detail_quality, fixture_index, normalize_snapshot, utc

from pipeline_paths import DATA, FOTMOB_LEGACY as SOURCE, FOTMOB_LEGACY_REFERENCE, RUNS


def inspect(path, catalogue, league_ids):
    actual = ""
    requested = ""
    try:
        raw = path.read_bytes()
        packet = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
        requested = packet.get("requested_match_id", "")
        payload = packet.get("page_props") or packet.get("payload")
        if payload is None and "general" in packet:
            payload = packet
        if payload is not None:
            actual = int(payload["general"]["matchId"])
        else:
            actual = int(packet["returned_match_id"])
        if actual not in catalogue:
            if payload is None:
                return path, requested, actual, "uncatalogued_compact", None
            details = payload["general"]
            kickoff = utc(details["matchTimeUTCDate"]).date().isoformat()
            if int(details["leagueId"]) not in league_ids:
                status = "outside_big_five"
            elif not "2021-07-01" <= kickoff < "2026-07-01":
                status = "outside_study_dates"
            elif not details.get("finished"):
                status = "unfinished_outside_catalogue"
            elif "playoff" in details.get("leagueName", "").casefold():
                status = "league_playoff"
            else:
                status = "needs_catalogue_review"
            return path, requested, actual, status, None
        if payload is not None:
            row = normalize_snapshot(
                {"payload": payload, "returned_match_id": actual}, catalogue[actual], rich=True
            )
        else:
            # Compact exports copy fixture metadata from the request. They need
            # to be matched exports to serve as evidence for that fixture.
            if int(requested) != actual:
                raise ValueError("compact mismatch lacks independent fixture metadata")
            row = normalize_snapshot(packet, catalogue[actual], rich=False)
        return path, requested, actual, "valid", row
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError) as error:
        return path, requested, actual, f"invalid: {error}", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--html", type=Path, default=DATA / "fotmob/html_pilot_matches")
    parser.add_argument("--out", type=Path, default=RUNS / "content_audit")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    catalogue = fixture_index(args.source)
    league_ids = {int(row["league_id"]) for row in catalogue.values()}
    paths = sorted(p for p in args.source.rglob("*.json") if p.parent.name in {"matches", "mismatches"})
    paths += sorted(args.html.rglob("*.json.gz"))
    reference = json.loads((FOTMOB_LEGACY_REFERENCE / "verified_matches.json").read_text(encoding="utf-8"))
    merged_ids = {row["id"] for row in reference}
    previous_parallel = {row["id"] for row in reference if "new_fotmob_collection" in row["collections_with_fixture"]}
    args.out.mkdir(parents=True, exist_ok=True)
    best = {}
    playoffs = {}
    counts = Counter()
    with (args.out / "packets.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "requested_id", "content_id", "status", "already_combined"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for path, requested, actual, status, row in pool.map(lambda p: inspect(p, catalogue, league_ids), paths):
                counts[status.split(":")[0]] += 1
                writer.writerow([path, requested, actual, status, actual in merged_ids])
                if status == "league_playoff":
                    playoffs.setdefault(actual, str(path))
                if row is None:
                    continue
                quality = detail_quality(row)
                if actual not in best or quality > best[actual][0]:
                    best[actual] = (quality, str(path))
    manifest = [
        {"fixture_id": mid, "path": best[mid][1], "quality": best[mid][0], "already_combined": mid in merged_ids}
        for mid in sorted(best)
    ]
    (args.out / "retained.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out / "league_playoffs.json").write_text(json.dumps([
        {"fixture_id": mid, "path": path} for mid, path in sorted(playoffs.items())
    ], indent=2), encoding="utf-8")
    summary = {
        "catalogue": len(catalogue), "packet_results": dict(counts), "retained_unique": len(best),
        "new_vs_combined": sorted(best.keys() - merged_ids),
        "previous_parallel_missing": sorted(previous_parallel - best.keys()),
        "supplementary_league_playoffs": sorted(playoffs),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
