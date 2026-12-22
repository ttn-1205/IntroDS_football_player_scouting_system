# Group 16 - Football Player Scouting System

We use historical match data to study two recruitment decisions. **Squad gap prediction** ranks positions within a club by whether a recruitment need will be reported. Its unit is a club, season, and position. **Transfer fit prediction** estimates a player's mean rating over the first five rated appearances at the destination, subject to the documented spell and 180-day follow-up rules. It also evaluates a screen that passes a prediction strictly above 6.5.

Public reporting measures observed recruitment coverage. The transfer target measures early performance for moves with enough verified follow-up. Both outcomes have limits as measures of a club's underlying recruitment needs or a player's long-term fit. See Sections 5 and 6 of the companion capstone report for the full methods and results.

## Data and study design

The match archive covers 8,907 domestic league fixtures across the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1 from August 2021 to May 2026. It provides lineups, substitutions, ratings, player actions, formations, and coaches.

| Study | How the outcome is built | What the model sees |
| --- | --- | --- |
| Squad gap | We consolidate 595 collected recruitment-report rows by club, season, and position. An eligible position without a matching report counts as a negative within a club-season with at least one eligible reported position. | Pre-cutoff lineup and position profiles, recent ratings, and how often ratings fall below the historical positional median. The position prior provides a reference for how far these features improve on historical reporting rates by position. |
| Transfer fit | We verify 3,381 completed moves before applying the chronological evaluation filters. The primary rating averages the first five eligible rated domestic league appearances in the original destination spell within 180 days. | Pre-arrival player and destination evidence. The feature comparisons test whether adding receiving-role context and incumbent performance helps predict the early rating. |

Both studies evaluate on later seasons. In squad gap, average precision measures the quality of the position ranking, while recall shows how many reported gaps the decision threshold captures. In transfer fit, the rating error evaluates the numeric forecast and macro F1 evaluates the pass/fail screen. The preferred model can therefore depend on how the prediction is used.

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

### All rated appearances within 180 days

The sensitivity analysis compares the primary first-five target with the mean across all eligible rated appearances in the same 180-day window. In the matched test cohort of 584 moves, the median was 14 rated appearances. The number of observed means above 6.5 rose from 407 to 435. In total, 98 moves changed class, with 63 moving above 6.5 and 35 moving to 6.5 or below. Rating standard deviation fell from 0.412 to 0.340. The separate 582-move check excludes the two test moves whose record could be verified through the fifth rating but had unresolved later fixtures. See the [cohort summary](results/transfer_all_appearances/cohort_summary.csv) and the [refitted model comparisons](results/transfer_all_appearances/metrics.csv).

### TabPFN v2 and TabTransformer

The compact-feature benchmark tests a pretrained TabPFN v2 on labelled historical rows supplied as inference context and a supervised TabTransformer that learns categorical interactions from the scouting data. Each task uses 2024/25 validation for model settings and decision cutoffs, then scores the 2025/26 test. TabPFN uses fixed v2 checkpoints and four ensemble members. TabTransformer searches embedding width, attention depth, dropout, learning rate and epochs. See the [saved settings](results/dl_benchmark/settings.json) and [recorded environment](results/dl_benchmark/environment.json).

| Task and test metric | Test cases | Role and league baseline | TabPFN v2 | TabTransformer | Best conventional test score |
| --- | ---: | ---: | ---: | ---: | --- |
| Squad gap, 1 July, mean club-season recall@3 ↑ | 675 | 0.6540 | 0.6709 | 0.5692 | Lasso, 0.6850 |
| Squad gap, 1 August, mean club-season recall@3 ↑ | 675 | 0.6466 | 0.6638 | 0.6264 | Ridge, 0.6724 |
| Transfer rating, MAE ↓ | 217 | 0.2484 | 0.2341 | 0.2488 | OLS, 0.2312 |
| Transfer non-success, AP ↑ | 217 | 0.2531 | 0.3420 | 0.3677 | SVR, 0.3808 |

TabPFN improved shortlist recall over the role and league baseline at both scouting dates. TabTransformer's strongest comparison was ranking transfer non-successes. Conventional models retained the highest test score on the primary metric of each task.

Squad-gap rankings include 1,056 candidate roles at each date and average recall across club-seasons with at least one reported gap. Transfer ratings average locally observed league ratings for stints with at least five observed appearances. Of the 217 stints, 214 are open or extend beyond the local fixture calendar and 33 have an observed mean at or below 6.5. The compact transfer classifier estimates that risk directly. These outcomes, cohorts and ranking measures differ from the report's 370-case squad-gap comparison and its 584-move first-five-rating experiment. The compact runs are retrospective because feature exploration included the 2025/26 cohort.

The [full compact leaderboard](results/dl_benchmark/leaderboard.csv) includes the baseline and conventional ML comparisons. The [split counts](results/dl_benchmark/split_summary.csv) record the labelled rows used at each stage.

## Repository layout

| Path | Contents |
| --- | --- |
| [code/](code/) | Data preparation, feature engineering, chronological experiments, and shared modelling functions |
| [analysis/](analysis/) | All-appearance sensitivity, coverage audit, attribution, uncertainty, and figure scripts |
| [dl_benchmark/](dl_benchmark/) | Compact benchmark runner, split and scoring code, and both tabular transformers |
| [reproduce.py](reproduce.py) | Offline entry point for either study or both |
| [verify_results.py](verify_results.py) | Compares rerun metrics and counts with the reference CSVs |
| [results/](results/) | Aggregate tables and search settings from the saved report runs |
| [docs/reproduction.md](docs/reproduction.md) | Required inputs, output paths, and table provenance |

## Reproduce the report experiments

Use Python 3.13 and install the pinned model dependencies. From the repository root on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-reproduction.txt
```

The two frozen feature files must be supplied from the original project snapshot. In the original capstone checkout they already sit under `pipeline_latest/`, so `--prepared .` works there. In a clone, point `--prepared` at a directory containing the same structure.

```powershell
.\.venv\Scripts\python.exe reproduce.py all --prepared . --output reproduction-run
.\.venv\Scripts\python.exe verify_results.py all reproduction-run
```

Use `squad-gap` or `transfer-fit` in place of `all` to run one study. Each run starts in a new or empty output directory. The repository includes aggregate results for inspection without the input data. Exact reruns require the same frozen data, which are stored separately. For the complete report workflow, use the offline snapshot and the launcher's `--report-checks` option. The [reproduction guide](docs/reproduction.md) lists the required inputs, commands, and generated folders. The [all-appearance sensitivity tables](results/transfer_all_appearances/) accompany Section 6B.5.

## Reproduce the compact benchmark

Use a separate Python 3.13 environment for the compact benchmark. Its versions are pinned in [requirements-dl-benchmark.txt](requirements-dl-benchmark.txt). The saved DL runs used CUDA 12.8. For the matching CUDA build of PyTorch, install it before the requirements.

### Local inputs

Point `--prepared` to the root of the frozen compact feature snapshots. In the capstone workspace this is `..\additional_DL_models\models\data` relative to `pipeline_latest`. The documented run requires `december_07-01/squad.parquet`, `december_08-01/squad.parquet`, and `december_07-01/transfer.parquet`. Transfer runs once, using the first requested scouting date's snapshot. Code and aggregate metrics are available in the Git checkout. Feature snapshots and TabPFN checkpoints are local inputs supplied by the original experiment folder or an equivalent copy.

Use the [official v2 classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) and [v2 regressor](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) checkpoints recorded in the saved settings. The explicit paths below select the same checkpoint files as the archived runs.

```powershell
py -3.13 -m venv .venv-dl
.\.venv-dl\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv-dl\Scripts\python.exe -m pip install -r requirements-dl-benchmark.txt

$benchmarkSource = '..\additional_DL_models\models'
.\.venv-dl\Scripts\python.exe -m dl_benchmark.train `
  --prepared "$benchmarkSource\data" `
  --output .\reproduction-dl `
  --tabpfn-classifier "$benchmarkSource\tabpfn\checkpoints\tabpfn-v2-classifier-finetuned-zk73skhh.ckpt" `
  --tabpfn-regressor "$benchmarkSource\tabpfn\checkpoints\tabpfn-v2-regressor.ckpt"
```

In a clone, set `$benchmarkSource` to the directory holding your copy of the snapshots and checkpoints. Run from the directory containing this README. The launcher defaults to TabPFN and TabTransformer, both squad-gap cutoffs, transfer rating, and transfer non-success, using the compact feature preset, seed 42 and up to three validation candidates. It selects CUDA when available. Use CUDA for the full TabPFN benchmark because both squad-gap refits exceed the library's default CPU row limit. A smaller CPU run uses `--device cpu --models tab_transformer baseline_context --tasks squad_gap --scout-dates 07-01` and needs no TabPFN checkpoint.

The output path must be new. Each model and task writes settings, a validation search, held-out metrics, predictions and the fitted artifact there. `leaderboard.csv` and `split_summary.csv` summarize the run. For the full compact comparison, add the remaining model IDs with `--models` and install the optional CatBoost and XGBoost versions listed in the requirements file. The published scores came from the recorded CUDA environment. CPU or library-version changes can affect exact scores.
