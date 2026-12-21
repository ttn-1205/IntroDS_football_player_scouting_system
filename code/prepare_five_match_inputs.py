"""Prepare verified match observations and archived career spells from local data."""

import argparse
from collections import Counter
import gzip
import json

import run_new_database_models as pipeline

from pipeline_paths import FIVE_MATCH_RUN as OUT, FOTMOB_REFRESHED, RAW_ARCHIVE as ARCHIVE


def write_gzip(name, data):
    target = OUT / name
    partial = target.with_suffix(".partial")
    with gzip.open(partial, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    partial.replace(target)


def prepare_matches():
    index, rows, audit = pipeline.ingest(FOTMOB_REFRESHED)
    missing = sorted(set(index) - {row["id"] for row in rows})
    write_gzip("match_observations.json.gz", {"fixture_index": index, "matches": rows, "audit": audit,
                                             "missing_fixture_ids": missing})
    print(f"{len(rows)} verified fixture payloads. Missing IDs {missing}.", flush=True)


def prepare_careers():
    pages = {}
    counts = Counter()
    for line in (ARCHIVE / "raw_manifest.jsonl").open(encoding="utf-8-sig"):
        entry = json.loads(line)
        if entry.get("collection") != "big5_player_pages":
            continue
        data = (ARCHIVE / entry["raw_object"]).read_bytes()
        page = json.loads(gzip.decompress(data) if data.startswith(bytes.fromhex("1f8b")) else data)["player_page_data"]
        pid = int(page["id"])
        if pid != int(entry["source_entity_id"]):
            raise ValueError("Career page player ID differs from the archive manifest")
        career = (page.get("careerHistory") or {}).get("careerItems") or {}
        spells = (career.get("senior") or {}).get("teamEntries") or []
        counts["pages"] += 1
        if pid in pages:
            if pages[pid]["spells"] != spells:
                pages[pid]["conflicting_history"] = True
                counts["conflicting_duplicate_pages"] += 1
            continue
        pages[pid] = {"name": page.get("name"), "birth_date": page.get("birthDate"), "spells": spells}
    write_gzip("career_spells.json.gz", {"players": pages, "audit": counts})
    print(f"{len(pages)} unique archived player histories. {dict(counts)}.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", choices=("matches", "careers"))
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (prepare_matches if args.source == "matches" else prepare_careers)()
