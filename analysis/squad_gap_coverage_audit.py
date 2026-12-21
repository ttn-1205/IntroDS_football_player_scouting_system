"""Audit URL coverage for saved squad-gap positives and draw a second-review sample."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from random import Random
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "code"))

from pipeline_paths import RUNS

SOURCE = RUNS / "article_18_12/eda/predecision/report_audit.csv"
TRACKING = {"amp", "fbclid", "gclid", "ref", "ref_src", "source", "mc_cid", "mc_eid"}
ACTIVE = "2026/2027"
COVERAGE_FILE = "squad_gap_source_coverage.csv"
REVIEW_FILE = "squad_gap_second_review_sample.csv"


def publication_key(url):
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.rstrip("/")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if host == "youtu.be":
        return "youtube.com/watch?v=" + path.lstrip("/")
    if host in {"youtube.com", "m.youtube.com"} and query.get("v"):
        return "youtube.com/watch?v=" + query["v"]
    query = {k: value for k, value in query.items()
             if k.lower() not in TRACKING and not k.lower().startswith("utm_")}
    if path.endswith("/amp"):
        path = path.removesuffix("/amp")
    return host + path + ("?" + urlencode(sorted(query.items())) if query else "")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", required=True, type=Path,
                        help="Directory for a fresh audit and second-review sample")
    output = parser.parse_args().output_directory
    if any((output / name).exists() for name in (COVERAGE_FILE, REVIEW_FILE)):
        parser.error("audit output already exists; choose a fresh directory")
    output.mkdir(parents=True, exist_ok=True)

    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        reports = sorted(csv.DictReader(stream), key=lambda row: int(row["source_line"]))

    positives = defaultdict(list)
    for row in reports:
        if row["status"] == "matched":
            positives[row["club_id"], row["season"], row["position"]].append(row)
    counts = defaultdict(Counter)
    coverage = []
    for (club_id, season, position), group in sorted(positives.items()):
        urls = sorted({row["url"] for row in group})
        publications = sorted({publication_key(url) for url in urls})
        hosts = sorted({publication.split("/", 1)[0] for publication in publications})
        cohort = "provisional" if season == ACTIVE else "historical"
        counts[cohort][len(publications), len(hosts)] += 1
        coverage.append(dict(club=group[0]["club"], club_id=club_id, season=season, position=position,
                             report_rows=len(group), exact_urls=len(urls),
                             distinct_publication_keys=len(publications), distinct_hosts=len(hosts),
                             source_lines="; ".join(row["source_line"] for row in group),
                             hosts="; ".join(hosts), publication_keys="; ".join(publications),
                             raw_urls="; ".join(urls), auditor_independent_sources="", auditor_notes=""))
    write_csv(output / COVERAGE_FILE, coverage)

    fields = ("source_line", "club", "date", "url", "role", "position", "status", "reason")
    sample = sorted(Random(42).sample(reports, 30), key=lambda row: int(row["source_line"]))
    write_csv(output / REVIEW_FILE, [
        dict(**{field: row[field] for field in fields}, reviewer_position="", reviewer_status="",
             reviewer_verifiable="", reviewer_notes="") for row in sample
    ])

    for cohort, breakdown in counts.items():
        rows = [row for row in coverage if (row["season"] == ACTIVE) == (cohort == "provisional")]
        print(cohort, "positive cases:", len(rows), "raw report rows:", sum(row["report_rows"] for row in rows),
              "exact URL coverage:", dict(Counter(row["exact_urls"] for row in rows)),
              "canonical URL and host coverage:", sorted(breakdown.items()))
    print("Rows sampled:", len(sample), "from", len(reports), dict(Counter(row["status"] for row in sample)))
    for row in coverage:
        if row["exact_urls"] > row["distinct_publication_keys"] or row["distinct_hosts"] >= 3:
            print("Coverage example:", {key: row[key] for key in ("club", "season", "position", "source_lines",
                  "exact_urls", "distinct_publication_keys", "distinct_hosts")})


if __name__ == "__main__":
    main()

