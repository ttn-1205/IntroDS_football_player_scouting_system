# Football scouting capstone

We use historical match data to study two recruitment decisions. **Squad gap prediction** ranks positions within a club by whether a recruitment need will be reported. Its unit is a club, season, and position. **Transfer fit prediction** estimates a player's mean rating over the first five rated appearances at the destination, subject to the documented spell and 180-day follow-up rules. It also evaluates a screen that passes a prediction strictly above 6.5.

Public reporting measures observed recruitment coverage. The transfer target measures early performance for moves with enough verified follow-up. Both outcomes have limits as measures of a club's underlying recruitment needs or a player's long-term fit. See Sections 5 and 6 of the companion capstone report for the full methods and results.

## Report metrics

### Squad gap prediction

The completed tests use 2024/25 (270 cases) and 2025/26 (370 cases), with three prior seasons for each test. The figures below give each test season equal weight. Average precision (AP) summarizes the ranking of reported positions. Macro F1 gives both classes equal weight, and recall is for the reported class.

| Model | Macro F1 | AP | Recall |
| --- | ---: | ---: | ---: |
| Always unreported | 0.4359 | 0.2271 | 0.0000 |
| Position prior | 0.6134 | 0.4080 | 0.5915 |
| Shared logistic regression | 0.6144 | 0.4331 | 0.4297 |
| Additive model | 0.6324 | 0.4255 | 0.4188 |
| XGBoost | 0.6306 | 0.4110 | 0.4097 |

The additive model led on completed-season macro F1. Shared logistic regression led on AP. In the separate provisional 2026/27 test of 243 cases, the five-season role-adjusted logistic model scored 0.6148 macro F1 and the position prior scored 0.6060. The provisional report snapshot ends on 16 December 2026. The [season-level metrics](results/squad_gap/rolling_tests.csv) use the last-season validation method for the headline comparisons.

### Transfer fit prediction

The main F2 design combines player and destination evidence with the receiving-role block. We select settings on 547 validation moves in 2024/25, refit on 2,004 mature moves, and evaluate on 584 moves in 2025/26. The test includes 407 outcomes above 6.5 and 177 at or below it. Mean absolute error (MAE) is in rating points. Macro F1 applies to the strict 6.5 screen.

| Model | Test MAE | Test macro F1 |
| --- | ---: | ---: |
| Training-mean baseline | 0.3273 | 0.4107 |
| Uniform forest, minimum leaf 20 and all features eligible | 0.3093 | 0.4482 |
| Balanced Ridge, alpha 1,000 | 0.3149 | 0.5289 |
| Uniform boosting, 31 leaves and L2 penalty 10 | 0.3161 | 0.5228 |
| Balanced tree, depth 12 and minimum leaf 40 | 0.3277 | 0.5639 |

These four fitted models are the leaders under the two validation metrics and weighting schemes. The uniform forest gave the lowest test MAE among these four. The balanced tree gave their highest test macro F1 and rejected 81 low outcomes and 130 high outcomes. See the [validation](results/transfer_fit/validation.csv) and [test](results/transfer_fit/test.csv) tables for the full results. The code and CSVs use I1 for uniform weighting and I2 for balanced weighting. Balanced weighting gives half of the total training weight to outcomes above 6.5 and half to outcomes at or below it.

## Repository layout

| Path | Contents |
| --- | --- |
| [code/](code/) | Data preparation, feature engineering, chronological experiments, and shared modelling functions |
| [reproduce.py](reproduce.py) | Offline entry point for either study or both |
| [verify_results.py](verify_results.py) | Compares rerun metrics and counts with the reference CSVs |
| [results/](results/) | Aggregate tables and search settings from the saved report runs |
| [docs/reproduction.md](docs/reproduction.md) | Required inputs, output paths, and table provenance |

## Reproduce the runs

Use Python 3.13 and install the pinned model dependencies. From the repository root on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reproduction.txt
```

The two frozen feature files must be supplied from the original project snapshot. In the original capstone checkout they already sit under +BACKTICK+pipeline_latest/+BACKTICK+, so +BACKTICK+--prepared .+BACKTICK+ works there. In a clone, point +BACKTICK+--prepared+BACKTICK+ at a directory containing the same structure.

```powershell
.\.venv\Scripts\python.exe reproduce.py all --prepared . --output reproduction-run
.\.venv\Scripts\python.exe verify_results.py all reproduction-run
```

Use `squad-gap` or `transfer-fit` in place of `all` to run one study. Each run starts in a new or empty output directory. The repository includes aggregate results for inspection without the input data. Exact reruns require the same frozen data, which are stored separately. The [reproduction guide](docs/reproduction.md) gives the earlier offline preparation route and the limits of the repository's coverage.
