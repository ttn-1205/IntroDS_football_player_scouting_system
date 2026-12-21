"""Paths for this pipeline and its external data inputs."""

import os
from pathlib import Path
import sys

PIPELINE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CAPSTONE_SHARED_DATA", PIPELINE.parent / "shared_data")).resolve()
RUNS = Path(os.environ.get("CAPSTONE_RUNS_DIR", PIPELINE / "runs")).resolve()
TRANSFER_RUN = Path(os.environ.get("CAPSTONE_TRANSFER_DIR", PIPELINE / "transfer_fit")).resolve()
FOTMOB_REFRESHED = DATA / "fotmob/refreshed_matches"
FOTMOB_LEGACY = DATA / "fotmob/legacy_parallel_matches"
FOTMOB_LEGACY_REFERENCE = DATA / "fotmob/legacy_reference"
RAW_ARCHIVE = DATA / "fotmob/frozen_raw"
REFRESHED_RUN = RUNS / "retrained_2026-12-16"
FIVE_MATCH_RUN = RUNS / "five_match_transfer"
PLAYERELO_RUN = RUNS / "playerelo_collection"
LABEL_DATA = DATA / "squad_gap"


def use_local_dependencies():
    vendor = PIPELINE / "vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
