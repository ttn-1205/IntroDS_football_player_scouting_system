"""Rebuild the final capstone comparisons from local snapshots."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
ANALYSIS = ROOT / "analysis"
SQUAD_INPUT = Path("runs/gap_study/eda/features.csv.gz")
TRANSFER_INPUT = Path("transfer_fit/iteration_2/fallback.csv")


def run_stage(env, script, *args, directory=CODE, python=sys.executable):
    print(f"Running {script} {' '.join(args)}".rstrip(), flush=True)
    subprocess.run([str(python), "-B", str(directory / script), *args], env=env, check=True)


def run_report_checks(env, output, validation_python):
    for script in ("gap_diagnostics.py", "transfer_eda.py", "transfer_regression.py",
                   "transfer_check.py", "transfer_iteration_models.py",
                   "transfer_iteration_check.py", "transfer_final_check.py"):
        run_stage(env, script)
    run_stage(env, "transfer_all_appearances.py", directory=ANALYSIS)
    run_stage(env, "squad_gap_coverage_audit.py", "--output-directory",
              str(output / "runs/report_analysis/source_audit"), directory=ANALYSIS)
    run_stage(env, "run_analysis.py", "transfer-grid", directory=ANALYSIS, python=validation_python)
    for task in ("squad-grid", "intervals", "attribution"):
        run_stage(env, "run_analysis.py", task, directory=ANALYSIS)
    for kind in ("base", "attribution"):
        run_stage(env, "render_figures.py", kind, directory=ANALYSIS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("squad-gap", "transfer-fit", "all"))
    parser.add_argument("--output", required=True, type=Path, help="New or empty run directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared", type=Path, help="Root containing the frozen model inputs")
    source.add_argument("--shared-data", type=Path, help="Root containing the original offline data")
    parser.add_argument("--historical-squad-table", type=Path,
                        help="Saved eligibility table required for squad-gap preparation")
    parser.add_argument("--report-checks", action="store_true",
                        help="Also rebuild report diagnostics, sensitivity analyses and figures")
    parser.add_argument("--validation-python", type=Path,
                        help="Python 3.12 interpreter for the archived transfer validation grid")
    args = parser.parse_args()
    if args.report_checks and (args.study != "all" or not args.shared_data):
        parser.error("--report-checks requires 'all' and --shared-data")
    if args.report_checks and (not args.validation_python or not args.validation_python.is_file()):
        parser.error("--report-checks requires a valid --validation-python interpreter path")

    squad = args.study in ("squad-gap", "all")
    transfer = args.study in ("transfer-fit", "all")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output must be a new or empty directory")

    if args.prepared:
        inputs = [path for enabled, path in ((squad, SQUAD_INPUT), (transfer, TRANSFER_INPUT)) if enabled]
        missing = [args.prepared / path for path in inputs if not (args.prepared / path).is_file()]
    else:
        snapshot = args.shared_data.resolve()
        required = []
        if squad:
            if not args.historical_squad_table:
                parser.error("--historical-squad-table is required for squad-gap preparation")
            required.extend((args.historical_squad_table,
                             snapshot / "squad_gap/squadgap_newlabel_18-12.csv",
                             snapshot / "squad_gap/squadgap_ground_truth_role_reviewed.csv"))
        if transfer:
            required.append(snapshot / "fotmob/frozen_raw/raw_manifest.jsonl")
        missing = [path for path in required if not path.is_file()]
        refreshed = snapshot / "fotmob/refreshed_matches"
        if not any(refreshed.glob("*/*/match_ids*.json")):
            missing.append(refreshed / "<league>/<season>/match_ids*.json")

    if missing:
        parser.error("missing frozen input(s): " + ", ".join(map(str, missing)))

    env = dict(os.environ, CAPSTONE_RUNS_DIR=str(output / "runs"),
               CAPSTONE_TRANSFER_DIR=str(output / "transfer_fit"))
    env.pop("PYTHONPATH", None)
    output.mkdir(parents=True, exist_ok=True)
    if args.prepared:
        for relative in inputs:
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.prepared / relative, target)
    else:
        env["CAPSTONE_SHARED_DATA"] = str(snapshot)
        run_stage(env, "prepare_five_match_inputs.py", "matches")
        run_stage(env, "gap_sources.py")
        if squad:
            historical = output / "runs/retrained_2026-12-16/squad_gap_features_and_splits.csv"
            historical.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.historical_squad_table, historical)
            run_stage(env, "audit_article_18_12.py")
            run_stage(env, "gap_features.py")
        if transfer:
            run_stage(env, "prepare_five_match_inputs.py", "careers")
            run_stage(env, "run_five_match_transfer.py")
            run_stage(env, "transfer_history.py")
            run_stage(env, "transfer_iteration_data.py")

    if squad:
        run_stage(env, "gap_models.py")
    if transfer:
        run_stage(env, "transfer_final_f2.py")
    if args.report_checks:
        run_report_checks(env, output, args.validation_python.resolve())
    print(f"Results saved under {output}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
