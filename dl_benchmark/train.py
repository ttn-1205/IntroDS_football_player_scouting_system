"""Fit tabular models on the separate compact scouting benchmark."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .benchmark import TASKS, evaluate, f1_threshold, feature_columns, model_inputs, partitions, ranked_cases
from .families import BASELINES, FAMILIES, TabPFNModel, build_model, score_model, tabpfn_checkpoint, tuning_candidates
from .inputs import normalize_date, prepared_table


RULE_REGRESSORS = {"ols", "lasso", "ridge", "elastic_net", "svr"}


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(f"Unsupported JSON value {type(value).__name__}")


def write_json(path, values):
    def finite(obj):
        if isinstance(obj, dict):
            return {name: finite(value) for name, value in obj.items()}
        if isinstance(obj, list):
            return [finite(value) for value in obj]
        if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
            return None
        return obj

    path.write_text(json.dumps(finite(values), indent=2, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")


def _calibration_input(scores, probabilities):
    scores = np.asarray(scores)
    return (logit(np.clip(scores, 1e-6, 1 - 1e-6)) if probabilities else scores).reshape(-1, 1)


def decision_policy(task, validation, scores, probabilities, seed, fixed_threshold):
    y = validation[task.target].astype(int).to_numpy()
    policy = {"calibrator": None, "raw_probabilities": probabilities, "threshold": f1_threshold(y, scores, fixed_threshold),
              "calibration": "Not selected because the validation calibration and threshold subsets lack class support"}
    if task.dataset == "squad":
        fit, tune = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed).split(validation, groups=validation["event_id"]))
    else:
        middle_date = validation["cutoff"].sort_values().iloc[len(validation) // 2]
        fit = np.flatnonzero(validation["cutoff"].lt(middle_date))
        tune = np.flatnonzero(validation["cutoff"].ge(middle_date))
    counts = [np.bincount(y[split], minlength=2) for split in (fit, tune)]
    policy["calibration_fit_counts"] = counts[0].tolist()
    policy["threshold_check_counts"] = counts[1].tolist()
    if fixed_threshold is not None or counts[0].min() < 20 or counts[1].min() < 15:
        return policy
    calibrator = LogisticRegression(C=1.0).fit(_calibration_input(scores[fit], probabilities), y[fit])
    if calibrator.coef_[0, 0] <= 0:
        policy["calibration"] = "Calibration slope did not preserve score order"
        return policy
    candidate = calibrator.predict_proba(_calibration_input(scores[tune], probabilities))[:, 1]
    calibrated_error = brier_score_loss(y[tune], candidate)
    raw_error = brier_score_loss(y[tune], scores[tune]) if probabilities else None
    policy.update({"threshold_check_brier_calibrated": calibrated_error, "threshold_check_brier_raw": raw_error})
    if raw_error is not None and calibrated_error >= raw_error:
        policy["calibration"] = "Raw probabilities had the lower Brier score on the separate validation subset"
        return policy
    policy.update({"calibrator": calibrator, "calibration": "Monotone Platt calibration fitted on a separate validation subset",
                   "threshold": f1_threshold(y[tune], candidate)})
    return policy


def apply_policy(policy, scores):
    calibrator = policy["calibrator"]
    if calibrator is None:
        return scores
    return calibrator.predict_proba(_calibration_input(scores, policy["raw_probabilities"]))[:, 1]


def _role_metrics(task, cases, ranking, threshold):
    labels = cases.set_index("case_id")[task.target]
    judged = ranking.loc[ranking["case_id"].isin(labels.index)].assign(
        actual=lambda rows: rows["case_id"].map(labels).astype(float), role=lambda rows: rows["role"].fillna("Unknown"))
    entries = []
    for role, rows in judged.groupby("role"):
        values = {"role": role, "rows": len(rows)}
        if task.classification:
            y = rows["actual"].to_numpy()
            scores = rows["score"].to_numpy()
            positive = int(y.sum())
            reliable = len(rows) >= 15 and positive >= 3 and len(rows) - positive >= 3
            values.update({"positive": positive, "negative": len(rows) - positive, "adequate_class_support": reliable,
                           "average_precision": None, "roc_auc": None, "precision": None, "recall": None, "top_3_gap_recall": None})
            if reliable:
                from sklearn.metrics import average_precision_score

                values.update({"average_precision": average_precision_score(y, scores), "roc_auc": roc_auc_score(y, scores),
                               "precision": precision_score(y, scores >= threshold, zero_division=0),
                               "recall": recall_score(y, scores >= threshold, zero_division=0)})
            if task.dataset == "squad" and positive >= 3:
                values["top_3_gap_recall"] = rows.loc[rows["actual"].eq(1), "rank"].le(3).mean()
        else:
            residual = rows["actual"] - rows["score"]
            values.update({"mae": residual.abs().mean() if len(rows) >= 5 else None,
                           "rmse": np.sqrt(residual.pow(2).mean()) if len(rows) >= 5 else None})
        entries.append(values)
    return pd.DataFrame(entries)


def _training_target(task, rows, rule):
    if rule and task.name == "transfer_success":
        return rows["rating_target"].astype(float)
    return rows[task.target].astype(int if task.classification and not rule else float)


def _model_score(model, frame, task, rule):
    result = score_model(model, frame, task.classification and not rule)
    return 6.5 - result if rule and task.name == "transfer_success" else result


def _artifact_note(policy, rule, task):
    if rule and task.name == "transfer_success":
        return "A rating regressor produces a risk score of 6.5 minus predicted mean rating. The validation threshold makes the binary decision."
    if rule:
        return "A regressor learns a gap score from the observed binary labels. The validation threshold makes the binary decision."
    if task.classification:
        return "A native classifier produces the positive outcome score. The validation threshold makes the binary decision."
    return "The regressor predicts the mean destination-club rating on the FotMob scale."


def fit_task(family, task, parts, numeric, categorical, args, destination):
    started = time.monotonic()
    rule = task.classification and family in RULE_REGRESSORS
    probabilistic = task.classification and not rule
    fit_classification = task.classification and not rule
    checkpoint = None
    if family == "tabpfn":
        override = args.tabpfn_classifier if fit_classification else args.tabpfn_regressor
        checkpoint = tabpfn_checkpoint(fit_classification, override)
    hp_budget = min(args.budget, len(tuning_candidates(family, fit_classification)))
    options = tuning_candidates(family, fit_classification)[:hp_budget]
    train_target = _training_target(task, parts["train"], rule)
    tuning_x = model_inputs(parts["validation_candidates"], numeric, categorical)
    train_x = model_inputs(parts["train"], numeric, categorical)
    validation_y = parts["validation"][task.target].astype(int if task.classification else float).to_numpy()
    validation_index = parts["validation_candidates"].index.get_indexer(parts["validation"].index)
    assert (validation_index >= 0).all()
    selection = "recall_at_3" if task.dataset == "squad" else ("average_precision" if task.classification else "mae")
    training_pos_weight = float(train_target.eq(0).sum() / train_target.eq(1).sum()) if fit_classification else 1.0
    ledger = []
    history = []
    for candidate in options:
        model = build_model(family, fit_classification, numeric, categorical, candidate, args.seed, args.jobs, args.device,
                            checkpoint=checkpoint, positive_weight=training_pos_weight)
        model.fit(train_x, train_target)
        if isinstance(model, TabPFNModel):
            with tempfile.TemporaryDirectory(prefix="validation_tabpfn_", dir=destination) as checkpoint_dir:
                model.save(Path(checkpoint_dir))
                model.restore(Path(checkpoint_dir))
        predicted = _model_score(model, tuning_x, task, rule)
        if not np.isfinite(predicted).all():
            raise ValueError("Validation prediction contains a non-finite score")
        threshold = f1_threshold(validation_y, predicted[validation_index], args.fixed_threshold) if task.classification else None
        ranks = ranked_cases(task, parts["validation_candidates"], predicted)
        metrics = evaluate(task, parts["validation"], ranks, threshold, probabilistic)
        tiebreaker = metrics["average_precision"] if task.classification else -metrics["rmse"]
        primary = metrics[selection] if task.classification else -metrics[selection]
        history.append(((primary, tiebreaker), candidate, predicted))
        ledger.append({"candidate": candidate, "validation_metrics": metrics})
        del model

    _, candidate, validation_raw = max(history, key=lambda item: item[0])
    final_y = _training_target(task, parts["final_train"], rule)
    final_pos_weight = float(final_y.eq(0).sum() / final_y.eq(1).sum()) if fit_classification else 1.0
    model = build_model(family, fit_classification, numeric, categorical, candidate, args.seed, args.jobs, args.device,
                        checkpoint=checkpoint, positive_weight=final_pos_weight)
    model.fit(model_inputs(parts["final_train"], numeric, categorical), final_y)
    if isinstance(model, TabPFNModel):
        # Score the saved inference context so exported probabilities replay from the archive.
        model.save(destination)
        model.restore(destination)
    test_x = model_inputs(parts["test_candidates"], numeric, categorical)
    test_raw = _model_score(model, test_x, task, rule)
    if not np.isfinite(test_raw).all():
        raise ValueError("Held-out prediction contains a non-finite score")

    policy = (decision_policy(task, parts["validation"], validation_raw[validation_index], probabilistic, args.seed,
                              args.fixed_threshold) if task.classification else None)
    threshold = policy["threshold"] if policy else None
    validation_scores = apply_policy(policy, validation_raw) if policy else validation_raw
    test_scores = apply_policy(policy, test_raw) if policy else test_raw
    probabilities = bool(policy and (policy["raw_probabilities"] or policy["calibrator"] is not None))
    validation_ranks = ranked_cases(task, parts["validation_candidates"], validation_scores)
    test_ranks = ranked_cases(task, parts["test_candidates"], test_scores)
    validation_metrics = evaluate(task, parts["validation"], validation_ranks, threshold, probabilities)
    test_metrics = evaluate(task, parts["test"], test_ranks, threshold, probabilities)

    destination.mkdir(parents=True, exist_ok=True)
    if not isinstance(model, TabPFNModel):
        joblib.dump(model, destination / "model.joblib", compress=3)
    if policy:
        joblib.dump(policy, destination / "decision_policy.joblib", compress=3)
    metadata = {
        "family": family, "task": task.name, "implementation": (type(model.steps[-1][1]).__name__ if hasattr(model, "steps") else type(model).__name__),
        "preset": args.preset, "club_ids": args.club_ids, "seed": args.seed, "device": args.device if family in {"tab_transformer", "tabpfn"} else "cpu",
        "test_season": args.test_season, "scouting_date": args.active_date if task.dataset == "squad" else None,
        "label_version": args.label_version if task.dataset == "squad" else None, "categorical_features": categorical,
        "numeric_features": numeric, "hyperparameters": candidate, "selection_metric": selection,
        "rule_regressor": rule, "score_is_probability": probabilities, "score_threshold": threshold,
        "tabpfn_checkpoint": str(checkpoint) if checkpoint else None, "decision_rule": _artifact_note(policy, rule, task),
        "calibration": {key: value for key, value in policy.items() if key != "calibrator"} if policy else None,
    }
    write_json(destination / "settings.json", metadata)
    write_json(destination / "validation_search.json", ledger)

    for name, ranks, raw in (("validation", validation_ranks, validation_raw), ("test", test_ranks, test_raw)):
        candidates = parts[f"{name}_candidates"]
        labels = parts[name].set_index("case_id")[task.target]
        ranks["actual"] = ranks["case_id"].map(labels)
        ranks["scored_in_metrics"] = ranks["actual"].notna()
        ranks["raw_model_score"] = ranks["case_id"].map(pd.Series(raw, index=candidates["case_id"]))
        if threshold is not None:
            ranks["binary_prediction"] = ranks["score"].ge(threshold).astype(int)
            if task.name == "transfer_success":
                ranks["predicted_success"] = 1 - ranks["binary_prediction"]
                if probabilities:
                    ranks["predicted_success_probability"] = 1 - ranks["score"]
                if rule:
                    ranks["predicted_mean_rating"] = 6.5 - ranks["raw_model_score"]
                    ranks["success_at_rating_6_5"] = ranks["predicted_mean_rating"].gt(6.5)
        ranks.to_csv(destination / f"{name}_predictions.csv", index=False, encoding="utf-8-sig")
    _role_metrics(task, parts["test"], test_ranks, threshold).to_csv(destination / "test_metrics_by_role.csv", index=False)
    diagnostics = {}
    if task.dataset == "transfer":
        known = parts["test"].loc[~parts["test"]["stint_open_or_past_club_calendar"].fillna(True)]
        if len(known) >= 5 and (not task.classification or known[task.target].nunique() == 2):
            diagnostics["test_with_end_inside_local_calendar"] = evaluate(task, known, test_ranks, threshold, probabilities)
        diagnostics["test_open_or_past_local_calendar_rows"] = int(len(parts["test"]) - len(known))
        if rule and task.name == "transfer_success":
            fixed = ranked_cases(task, parts["test_candidates"], test_raw)
            diagnostics["test_with_literal_rating_threshold_6_5"] = evaluate(task, parts["test"], fixed, 0.0, False)

    reload_sample = test_x if isinstance(model, TabPFNModel) else test_x.iloc[: min(8, len(test_x))]
    reloaded = reload_predictions(destination, reload_sample, device=args.device)
    expected = test_scores[:len(reloaded)]
    if not np.allclose(expected, reloaded, rtol=2e-4, atol=2e-4):
        raise ValueError("Reloaded model predictions did not match the trained artifact")
    metrics = {"validation": validation_metrics, "test": test_metrics, "diagnostics": diagnostics,
               "artifact_reload_verified": True, "runtime_seconds": time.monotonic() - started,
               "split_sizes": {name: len(rows) for name, rows in parts.items()}}
    write_json(destination / "metrics.json", metrics)
    (destination / "README.md").write_text(
        f"# {family} for {task.name.replace('_', ' ')}\n\n{metadata['decision_rule']}\n\n"
        "See the repository README for the command and required frozen inputs. "
        f"This fit uses the {args.preset} feature preset with seed {args.seed}.\n\n"
        "The settings file records the feature columns and fit parameters. The prediction CSVs retain the evaluation flag and case score.\n",
        encoding="utf-8",
    )
    return metadata, metrics


def reload_predictions(directory, frame, device="auto"):
    directory = Path(directory)
    metadata = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
    task = TASKS[metadata["task"]]
    frame = model_inputs(frame, metadata["numeric_features"], metadata["categorical_features"])
    if metadata["family"] == "tabpfn":
        from tabpfn.model_loading import load_fitted_tabpfn_model

        model = load_fitted_tabpfn_model(directory / "model.tabpfn_fit", device=device)
        transform = joblib.load(directory / "preprocessing.joblib")
        raw = score_model(model, transform.transform(frame), task.classification)
    else:
        model = joblib.load(directory / "model.joblib")
        raw = _model_score(model, frame, task, metadata["rule_regressor"])
    if not task.classification:
        return raw
    return apply_policy(joblib.load(directory / "decision_policy.joblib"), raw)


def _resolve_device(requested):
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _merge_csv(path, new, keys):
    new_frame = pd.DataFrame(new)
    if path.is_file():
        previous = pd.read_csv(path, dtype={"scouting_date": "string"})
        columns = list(dict.fromkeys([*previous.columns, *new_frame.columns]))
        combined = pd.concat([frame.dropna(axis=1, how="all") for frame in (previous, new_frame)],
                             ignore_index=True).reindex(columns=columns)
    else:
        combined = new_frame
    combined = combined.drop_duplicates(keys, keep="last")
    combined.to_csv(path, index=False, encoding="utf-8-sig")


def main(args):
    date_values = list(dict.fromkeys(args.scout_dates))
    tasks = [TASKS[name] for name in dict.fromkeys(args.tasks)]
    runs = [
        (scout_date, task)
        for date_index, scout_date in enumerate(date_values)
        for task in tasks
        if task.dataset == "squad" or date_index == 0
    ]
    paths = {
        (scout_date, task.dataset): prepared_table(
            args.prepared.resolve(), scout_date, args.label_version, task.dataset
        )
        for scout_date, task in runs
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit("Missing frozen benchmark input(s):\n  " + "\n  ".join(missing))

    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"--output must be a new directory: {output}")
    args.device = _resolve_device(args.device)
    if "tabpfn" in args.models:
        try:
            kinds = {task.classification for task in tasks}
            if True in kinds:
                args.tabpfn_classifier = tabpfn_checkpoint(True, args.tabpfn_classifier)
            if False in kinds:
                args.tabpfn_regressor = tabpfn_checkpoint(False, args.tabpfn_regressor)
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from error

    output.mkdir(parents=True)
    failures = []
    summaries = []
    split_counts = []
    for scout_date, task in runs:
        args.active_date = scout_date
        parts = partitions(pd.read_parquet(paths[scout_date, task.dataset]), task, args.test_season, args.closed_stints)
        numeric, categorical = feature_columns(task, args.preset, args.club_ids)
        task_dir = task.name if task.dataset != "squad" else f"{task.name}_{scout_date.replace('-', '_')}"
        suffix = (f"_{args.preset}" if args.preset != "compact" else "") + ("_club_ids" if args.club_ids else "")
        if args.label_version != "december" and task.dataset == "squad":
            suffix += f"_{args.label_version}"
        for name, frame in parts.items():
            outcome = frame[task.target].notna()
            split_counts.append({"task": task_dir + suffix, "split": name, "rows": len(frame), "labeled_rows": int(outcome.sum()),
                                 "positive_rows": int(frame.loc[outcome, task.target].sum()) if task.classification else None,
                                 "first_cutoff": frame["cutoff"].min(), "last_cutoff": frame["cutoff"].max(),
                                 "latest_known_outcome": frame.loc[outcome, "label_known_by"].max()})
        for family in args.models:
            folder = output / family / (task_dir + suffix)
            # The temporary directory stays inside the model folder so completed files can be replaced on the same volume.
            folder.parent.mkdir(parents=True, exist_ok=True)
            print(f"Fitting {family} / {task_dir}{suffix} on {len(parts['train'])} tuning-train, "
                  f"{len(parts['validation'])} validation, {len(parts['final_train'])} final-train and {len(parts['test'])} test rows", flush=True)
            try:
                with tempfile.TemporaryDirectory(prefix="pending_", dir=folder.parent) as temporary:
                    staging = Path(temporary)
                    metadata, metrics = fit_task(family, task, parts, numeric, categorical, args, staging)
                    folder.mkdir(parents=True, exist_ok=True)
                    for file in staging.iterdir():
                        file.replace(folder / file.name)
                row = {"family": family, "run": task_dir + suffix, "task": task.name, "preset": args.preset,
                       "club_ids": args.club_ids, "scouting_date": metadata["scouting_date"], "status": "trained",
                       "selection_metric": metadata["selection_metric"],
                       "validation_selection_score": metrics["validation"][metadata["selection_metric"]],
                       "artifact_dir": folder.relative_to(output).as_posix(), "implementation": metadata["implementation"],
                       "runtime_seconds": round(metrics["runtime_seconds"], 2), **metrics["test"]}
                summaries.append(row)
                print(f"Saved {family} / {task_dir}{suffix}", flush=True)
            except Exception as error:
                failure = {"family": family, "run": task_dir + suffix, "task": task.name, "preset": args.preset,
                           "club_ids": args.club_ids, "scouting_date": scout_date if task.dataset == "squad" else None,
                           "status": "failed", "error": f"{type(error).__name__}: {error}"}
                failures.append(failure)
                summaries.append(failure)
                print(f"Failed {family} / {task_dir}{suffix}: {failure['error']}", flush=True)
            _merge_csv(output / "leaderboard.csv", summaries[-1:], ["family", "run"])
    _merge_csv(output / "split_summary.csv", split_counts, ["task", "split"])
    if failures:
        print(f'{len(failures)} of {len(summaries)} fits failed. See {output / "leaderboard.csv"}.', flush=True)
    else:
        print(f"Trained and reloaded {len(summaries)} model-task artifacts.", flush=True)
    return bool(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path,
                        help="Frozen benchmark data root containing december_MM-DD folders")
    parser.add_argument("--output", required=True, type=Path,
                        help="New directory for fits, predictions and aggregate CSVs")
    parser.add_argument("--models", nargs="+", choices=(*FAMILIES, *BASELINES),
                        default=["tabpfn", "tab_transformer"])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["transfer_success", "transfer_rating", "squad_gap"])
    parser.add_argument("--scout-dates", nargs="+", type=normalize_date, default=["07-01", "08-01"])
    parser.add_argument("--label-version", choices=("december", "role_reviewed"), default="december")
    parser.add_argument("--preset", choices=("compact", "broad"), default="compact")
    parser.add_argument("--club-ids", action="store_true")
    parser.add_argument("--closed-stints", action="store_true")
    parser.add_argument("--test-season", type=int, default=2025)
    parser.add_argument("--fixed-threshold", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--budget", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tabpfn-classifier", type=Path, help="Local TabPFN v2 classifier checkpoint")
    parser.add_argument("--tabpfn-regressor", type=Path, help="Local TabPFN v2 regressor checkpoint")
    raise SystemExit(main(parser.parse_args()))
