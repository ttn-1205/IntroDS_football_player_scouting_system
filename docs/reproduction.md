# Reproduction guide

## Fit from the frozen feature tables

Preserve these paths under the root passed to +BT+--prepared+BT+. The launcher copies the tables into the new output directory and calls the same experiment scripts that produced the saved results.

| Study | Required file relative to the prepared root | Experiment script |
| --- | --- | --- |
| Squad gap | +BT+runs/gap_study/eda/features.csv.gz+BT+ | +BT+code/gap_models.py+BT+ |
| Transfer fit | +BT+transfer_fit/iteration_2/fallback.csv+BT+ | +BT+code/transfer_final_f2.py+BT+ |

The files contain the original engineered inputs and outcomes. A public clone provides the scripts and aggregate metrics. Use the original project snapshot for an exact rerun. On macOS or Linux, create the virtual environment with +BT+python3.13 -m venv .venv+BT+ and use +BT+.venv/bin/python+BT+ in place of the Windows executable in the README.

## Rebuild the feature tables offline

Use the original snapshot with its relative paths intact. Current live data can change the rows and outcomes.

| Needed for | Input in the original checkout |
| --- | --- |
| Both studies | +BT+shared_data/fotmob/refreshed_matches/<league>/<season>/+BT+ with fixture catalogues and match packets |
| Squad gap | +BT+shared_data/squad_gap/squadgap_newlabel_18-12.csv+BT+ and +BT+shared_data/squad_gap/squadgap_ground_truth_role_reviewed.csv+BT+ |
| Squad gap | +BT+pipeline_latest/runs/retrained_2026-12-16/squad_gap_features_and_splits.csv+BT+, the saved historical eligibility reference used by the article audit |
| Transfer fit | +BT+shared_data/fotmob/frozen_raw/raw_manifest.jsonl+BT+ and the archive objects referenced by the +BT+big5_player_pages+BT+ entries |

From +BT+pipeline_latest/+BT+ in the original checkout:

```powershell
.\.venv\Scripts\python.exe reproduce.py all --shared-data ..\shared_data --historical-squad-table .\runs\retrained_2026-12-16\squad_gap_features_and_splits.csv --output reproduction-rebuild
.\.venv\Scripts\python.exe verify_results.py all reproduction-rebuild
```

Use the corresponding snapshot paths when running from a clone. A transfer-only rebuild uses `transfer-fit` and can omit `--historical-squad-table`. The squad-gap rebuild prepares verified observations and actions, audits the article labels against the eligible forecasting universe, then constructs the feature table. The transfer rebuild also prepares the career spells and the earlier five-match case table used as a consistency check. It reconstructs the chronological cohorts and then builds the 180-day features with the longer-window role fallback. These commands read local snapshots and write derived files under `--output`.

## Output and evidence

| Reference distributed in the repository | Source in the saved run |
| --- | --- |
| `results/squad_gap/rolling_tests.csv` | `runs/gap_study/models/results.csv` |
| `results/squad_gap/feature_controls.csv` | `runs/gap_study/models/controls.csv` |
| `results/squad_gap/search_space.json` | `runs/gap_study/models/search_space.json` |
| `results/transfer_fit/{validation,test,plan}.*` | `transfer_fit/final_f2/{validation.csv,test.csv,plan.json}` |
| `results/transfer_fit/weighting.csv` | `transfer_fit/final_f2/matched.csv` |
| `results/transfer_fit/role_ablation.csv` | `transfer_fit/final_f2/roles.csv` |

Each rerun writes the same source paths relative to its output root. The verifier checks that the squad-gap result rows and transfer validation and test rows use the same model settings, sample counts, and confusion counts, with absolute tolerance 0.00005 for selected metrics. Predicted positions and event-level transfer forecasts are available in the rerun directory. Report typesetting, report-specific figures, and the supplementary attribution and uncertainty analyses are maintained with the companion report. The modelling workflow here covers the headline comparisons, the squad-gap feature controls, and the matched transfer weighting and role ablations.

The publication allowlist in `.gitignore` keeps the checkout's archived code, local data, model files, individual predictions, and Windows vendor directory outside the first commit. To add release material later, update the allowlist for the specific file and review the staged changes.
