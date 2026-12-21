"""Compare a rerun's aggregate metrics with the report reference tables."""

import argparse
import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = {
    "squad-gap": [
        ("squad_gap/rolling_tests.csv", "runs/gap_study/models/results.csv",
         ("year", "length", "method", "family", "params"),
         ("train_rows", "rows", "positives", "tp", "fp", "fn", "tn"),
         ("macro", "AP", "AUC", "top3", "ndcg")),
    ],
    "transfer-fit": [
        (f"transfer_fit/{stage}.csv", f"transfer_fit/final_f2/{stage}.csv",
         ("design", "id", "scheme", "parameters"),
         ("train", "columns", "n", "tp", "fp", "fn", "tn"),
         ("mae", "macro_f1", "balanced", "auc"))
        for stage in ("validation", "test")
    ],
}


REPORT_TABLES = (
    ("transfer_fit/extended_validation.csv", "runs/report_analysis/extended_transfer_fit_validation.csv",
     ("family", "scheme", "extended", "settings"), ("validation",), ("mae", "macro_f1", "auc")),
    ("transfer_all_appearances/metrics.csv", "runs/transfer_all_appearances/metrics.csv",
     ("stage", "population", "id", "scheme", "target"), ("n", "tp", "fp", "fn", "tn"),
     ("mae", "macro_f1", "balanced", "auc")),
    ("transfer_all_appearances/cohort_summary.csv", "runs/transfer_all_appearances/cohort_summary.csv",
     ("stage", "population"),
     ("train", "n", "max_apps", "exactly_five", "incomplete", "first5_pass", "all_pass",
      "pass_to_fail", "fail_to_pass"),
     ("median_apps", "first5_sd", "all_sd")),
)


def read_table(path, key):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = {}
        for row in reader:
            identity = tuple(row[column] for column in key)
            if identity in rows:
                raise ValueError(f"{path}: duplicate configuration {identity}")
            rows[identity] = row
    return rows


def verify(output, reference, rerun, key, counts, metrics):
    expected = read_table(ROOT / "results" / reference, key)
    actual = read_table(output / rerun, key)
    if expected.keys() != actual.keys():
        raise ValueError(f"{rerun}: missing or unexpected configurations")
    for identity, baseline in expected.items():
        row = actual[identity]
        for column in counts:
            if int(row[column]) != int(baseline[column]):
                raise ValueError(f"{rerun} {identity}: {column} {row[column]} != {baseline[column]}")
        for column in metrics:
            value, reference_value = row[column], baseline[column]
            if value == reference_value:
                continue
            if not (value and reference_value and
                    isclose(float(value), float(reference_value), rel_tol=0, abs_tol=0.00005)):
                raise ValueError(f"{rerun} {identity}: {column} {value} != {reference_value}")
    print(f"{rerun}: checked {len(expected)} configuration rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=(*TABLES, "all"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--report-checks", action="store_true",
                        help="Also compare the expanded transfer grid, all-appearance metrics and cohort counts")
    args = parser.parse_args()
    if args.report_checks and args.study == "squad-gap":
        parser.error("--report-checks requires transfer-fit results")
    studies = TABLES if args.study == "all" else (args.study,)
    for study in studies:
        for table in TABLES[study]:
            verify(args.output, *table)
    if args.report_checks:
        for table in REPORT_TABLES:
            verify(args.output, *table)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
