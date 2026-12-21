# Reproduction guide

## Fit from the frozen feature tables

Preserve these paths under the root passed to `--prepared`. The launcher copies the tables into the new output directory and calls the same experiment scripts that produced the saved results.

| Study | Required file relative to the prepared root | Experiment script |
| --- | --- | --- |
| Squad gap | `runs/gap_study/eda/features.csv.gz` | `code/gap_models.py` |
| Transfer fit | `transfer_fit/iteration_2/fallback.csv` | `code/transfer_final_f2.py` |

The files contain the original engineered inputs and outcomes. A public clone provides the scripts and aggregate metrics. Use the original project snapshot for an exact rerun. On macOS or Linux, create the virtual environment with `python3.13 -m venv .venv` and use `.venv/bin/python` in place of the Windows executable in the README.

## Rebuild the feature tables offline

Use the original snapshot with its relative paths intact. Current live data can change the rows and outcomes.

| Needed for | Input in the original checkout |
| --- | --- |
| Both studies | `shared_data/fotmob/refreshed_matches/<league>/<season>/` with fixture catalogues and match packets |
| Squad gap | `shared_data/squad_gap/squadgap_newlabel_18-12.csv` and `shared_data/squad_gap/squadgap_ground_truth_role_reviewed.csv` |
| Squad gap | `pipeline_latest/runs/retrained_2026-12-16/squad_gap_features_and_splits.csv`, the saved historical eligibility reference used by the article audit |
| Transfer fit | `shared_data/fotmob/frozen_raw/raw_manifest.jsonl` and the archive objects referenced by the `big5_player_pages` entries |

From `pipeline_latest/` in the original checkout:

```powershell
.\.venv\Scripts\python.exe reproduce.py all --shared-data ..\shared_data --historical-squad-table .\runs\retrained_2026-12-16\squad_gap_features_and_splits.csv --output reproduction-rebuild
.\.venv\Scripts\python.exe verify_results.py all reproduction-rebuild
```

Use the corresponding snapshot paths when running from a clone. A transfer-only rebuild uses `transfer-fit` and can omit `--historical-squad-table`. The squad-gap rebuild prepares verified observations and actions, audits the article labels against the eligible forecasting universe, then constructs the feature table. The transfer rebuild also prepares the career spells and the earlier five-match case table used as a consistency check. It reconstructs the chronological cohorts and then builds the 180-day features with the longer-window role fallback. These commands read local snapshots and write derived files under `--output`.

## Rebuild the full report analysis

From a GitHub clone, install the pinned requirements and point the launcher at the original offline data and eligibility table. Add `--report-checks` to regenerate the report diagnostics, historical sensitivity tables, all-appearance transfer experiment, article audit, uncertainty and attribution analyses, and figures. The expanded transfer validation grid in Section 6B.8 was saved with scikit-learn 1.7.2 on Python 3.12. The headline fits use Python 3.13 and scikit-learn 1.9.0. Supply a second interpreter for the expanded grid so both sets of archived results can be reproduced.

```powershell
py -3.12 -m venv .venv-validation
.\.venv-validation\Scripts\python.exe -m pip install -r requirements-validation.txt
.\.venv\Scripts\python.exe reproduce.py all --shared-data 'C:\path\to\shared_data' --historical-squad-table 'C:\path\to\squad_gap_features_and_splits.csv' --output reproduction-report --report-checks --validation-python .\.venv-validation\Scripts\python.exe
.\.venv\Scripts\python.exe verify_results.py all reproduction-report --report-checks
```

In the original capstone checkout, the preceding offline rebuild example can use the same `--report-checks` and `--validation-python` options. This mode uses the raw snapshot because the all-appearance outcome requires dated career spells and match observations and the label audit requires the recruitment-report inputs. The prepared-table command is sufficient for the headline comparisons. The full workflow also runs 2,000 bootstrap resamples and block permutations; those stages can take several minutes on a CPU.

| Generated path relative to the selected output directory | Contents |
| --- | --- |
| `runs/gap_study/` | Squad-gap features, model results, role metrics, and diagnostics |
| `transfer_fit/` | Transfer cohort and feature tables, chronological and feature sensitivities, and final model results |
| `runs/transfer_all_appearances/` | Matched first-five and all-appearance test results, cohort counts, and individual audit rows |
| `runs/report_analysis/` | Grid extensions, attribution, and clustered intervals |
| `runs/report_analysis/source_audit/` | The article coverage audit and reproducible second-review sample |
| `runs/report_analysis/figures/rewritten/` | The 13 PNG figures used in the LaTeX report |

These folders are created on execution. A fresh clone provides the source scripts and aggregate reference tables under `results/`. The generated folders contain snapshot-derived tables and individual records and stay outside the Git publication allowlist. To typeset the companion report, use its LaTeX and bibliography sources with the generated `figures/rewritten/` files at their report-relative paths.

The historical eligibility table is a frozen input to this command. The archive-era scripts `code/retrain_verified.py` and `code/run_combined_database.py` are included for its provenance and regeneration with the corresponding legacy fixture catalogue and raw archive. The offline report command reads the supplied historical table directly.

## Output and evidence

| Reference distributed in the repository | Source in the saved run |
| --- | --- |
| `results/squad_gap/rolling_tests.csv` | `runs/gap_study/models/results.csv` |
| `results/squad_gap/feature_controls.csv` | `runs/gap_study/models/controls.csv` |
| `results/squad_gap/search_space.json` | `runs/gap_study/models/search_space.json` |
| `results/transfer_fit/{validation,test,plan}.*` | `transfer_fit/final_f2/{validation.csv,test.csv,plan.json}` |
| `results/transfer_fit/weighting.csv` | `transfer_fit/final_f2/matched.csv` |
| `results/transfer_fit/role_ablation.csv` | `transfer_fit/final_f2/roles.csv` |
| `results/transfer_fit/extended_validation.csv` | Archived grid extension from `runs/report_analysis/extended_transfer_fit_validation.csv` |
| `results/transfer_all_appearances/` | Aggregate metrics, cohort counts, and method from `runs/transfer_all_appearances/` |

Each rerun writes the same source paths relative to its output root. The verifier checks that the squad-gap result rows and transfer validation and test rows use the same model settings, sample counts, and confusion counts, with absolute tolerance 0.00005 for selected metrics. With `--report-checks`, the verifier also compares the expanded transfer validation grid, all-appearance metrics, and cohort counts. Predicted positions and event-level transfer forecasts are available in the rerun directory. The full workflow also regenerates the report-specific figures and supplementary analyses listed above.

The publication allowlist in `.gitignore` keeps the checkout's archived code, local data, model files, individual predictions, and Windows vendor directory outside the first commit. To add release material later, update the allowlist for the specific file and review the staged changes.
