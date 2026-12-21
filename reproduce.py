"""Rebuild the final capstone comparisons from local snapshots."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parent / "code"
SQUAD_INPUT = Path("runs/gap_study/eda/features.csv.gz")
TRANSFER_INPUT = Path("transfer_fit/iteration_2/fallback.csv")


def run_stage(env, script, *args):
    print(f"Running {script} {' '.join(args)}".rstrip(), flush=True)
    subprocess.run([sys.executable, "-B", str(CODE / script), *args], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("squad-gap", "transfer-fit", "all"))
    parser.add_argument("--output", required=True, type=Path, help="New or empty run directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepared", type=Path, help="Root containing the frozen model inputs")
    source.add_argument("--shared-data", type=Path, help="Root containing the original offline data")
    parser.add_argument("--historical-squad-table", type=Path,
                        help="Saved eligibility table required for squad-gap preparation")
    args = parser.parse_args()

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
    print(f"Results saved under {output}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
