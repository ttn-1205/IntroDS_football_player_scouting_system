"""Audit the refreshed FotMob snapshot and refit the existing scouting comparison."""

import csv
from collections import Counter

import run_new_database_models as pipeline

import run_combined_database as comparison
from pipeline_paths import FOTMOB_LEGACY, FOTMOB_REFRESHED, REFRESHED_RUN


def main():
    out = REFRESHED_RUN
    out.mkdir(parents=True, exist_ok=True)
    source = FOTMOB_REFRESHED
    print("Verifying the refreshed payloads against the fixture catalogue.", flush=True)
    catalogue, records, ingest_audit = pipeline.ingest(source, include_source=True)
    original = pipeline.fixture_index(FOTMOB_LEGACY)
    if catalogue.keys() != original.keys() or any(
        pipeline.fingerprint(row) != pipeline.fingerprint(original[mid])
        for mid, row in catalogue.items()
    ):
        raise ValueError("The refreshed fixture catalogue differs from the reference")

    verified = {row["id"]: row for row in records}
    direct_missing = sorted(catalogue.keys() - verified.keys())
    fallback_ids = []
    if direct_missing:
        archived, _ = comparison.load_archive(catalogue, comparison.ARCHIVE)
        for mid in direct_missing:
            if mid in archived:
                verified[mid] = archived[mid]
                fallback_ids.append(mid)
    counts = Counter()
    with (out / "fixture_quality.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "league", "season", "status", "side", "starters", "rated_starters",
                         "mapped_rated_starters", "coach", "formation", "team_stats", "source_file"])
        for mid, fixture in sorted(catalogue.items()):
            row = verified.get(mid)
            if row is None:
                writer.writerow([mid, fixture["league"], fixture["season"], "missing"])
                continue
            for side in row["sides"]:
                starts = [player for player in side["players"] if player["starter"]]
                rated = [player for player in starts if player["rating"] is not None]
                mapped = sum(bool(player["role"]) for player in rated)
                counts["team_match_sides"] += 1
                counts["complete_XI"] += len(starts) == 11 and len({p["id"] for p in starts}) == 11
                counts["eleven_rated_mapped_starters"] += mapped == 11
                counts["usable_rated_role_sides"] += mapped > 0
                counts["coach"] += bool(side["coach"])
                counts["formation"] += bool(side["formation"])
                counts["team_stats"] += bool(side["stats"])
                writer.writerow([mid, row["league"], row["season"], row["source"], side["club"], len(starts),
                                 len(rated), mapped, bool(side["coach"]), bool(side["formation"]),
                                 bool(side["stats"]), row.get("source_file", row.get("archive_object"))])
    summary = {
        "catalogue_fixtures": len(catalogue),
        "verified_refreshed": len(records),
        "missing_from_refresh": [catalogue[mid] for mid in direct_missing],
        "archive_fallback_ids": fallback_ids,
        "missing_from_training_pool": sorted(catalogue.keys() - verified.keys()),
        "quality": dict(counts),
        "ingest": ingest_audit,
    }
    pipeline.write_json(out / "data_audit.json", summary)
    print(f"Verified {len(records)}/{len(catalogue)} refreshed fixtures. Missing IDs {direct_missing}. "
          f"Archive fallback {fallback_ids}. Side quality {dict(counts)}.", flush=True)
    if (len(records) < 0.98 * len(catalogue)
            or counts["complete_XI"] < 0.95 * counts["team_match_sides"]
            or counts["usable_rated_role_sides"] < 0.95 * counts["team_match_sides"]):
        raise ValueError("The refreshed pool did not pass the pre-fit identity and lineup coverage checks")
    comparison.fit(sorted(verified.values(), key=lambda row: (row["kickoff"], row["id"])), out)


if __name__ == "__main__":
    main()
