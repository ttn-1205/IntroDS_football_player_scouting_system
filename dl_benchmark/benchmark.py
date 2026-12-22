"""Chronological partitions and common out-of-time scoring."""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             mean_absolute_error, precision_recall_curve, precision_score, r2_score,
                             recall_score, roc_auc_score, root_mean_squared_error)

from .inputs import (LEGACY_NUMERIC, SQUAD_BROAD, SQUAD_CATEGORICAL, SQUAD_CORE, TRANSFER_BROAD,
                           TRANSFER_CATEGORICAL, TRANSFER_CORE)


@dataclass(frozen=True)
class Task:
    name: str
    dataset: str
    target: str
    classification: bool


TASKS = {task.name: task for task in (
    Task("transfer_success", "transfer", "risk_target", True),
    Task("transfer_rating", "transfer", "rating_target", False),
    Task("squad_gap", "squad", "gap_label", True),
    Task("legacy_rating", "legacy", "rating_target", False),
)}


def feature_columns(task, preset, club_ids):
    if task.dataset == "transfer":
        categories = [*TRANSFER_CATEGORICAL, *(["club_id", "player_prior_club_id"] if club_ids else [])]
        return list(TRANSFER_BROAD if preset == "broad" else TRANSFER_CORE), categories
    if task.dataset == "squad":
        return list(SQUAD_BROAD if preset == "broad" else SQUAD_CORE), [*SQUAD_CATEGORICAL, *(["club_id"] if club_ids else [])]
    numeric = list(LEGACY_NUMERIC) if preset == "broad" else ["prior_role_avg_rating", "prior_role_starts", "destination_role_avg_rating"]
    categories = ["role", "destination_league", *(["club_id"] if club_ids else [])]
    return numeric, categories


def model_inputs(frame, numeric, categorical):
    result = pd.DataFrame(index=frame.index)
    for field in numeric:
        result[field] = pd.to_numeric(frame[field], errors="raise").astype(float).replace([np.inf, -np.inf], np.nan)
    for field in categorical:
        result[field] = frame[field].astype("string").fillna("Unknown").astype(str)
    return result


def partitions(frame, task, test_season, closed_stints=False):
    eligible = frame[task.target].notna()
    if closed_stints and task.dataset == "transfer":
        eligible &= ~frame["stint_open_or_past_club_calendar"].fillna(True)
    if task.dataset == "legacy":
        partition = {name: frame.loc[frame["provided_split"].eq(name) & eligible].copy()
                     for name in ("train", "validation", "test")}
        partition["validation_candidates"] = partition["validation"]
        partition["test_candidates"] = partition["test"]
        partition["final_train"] = pd.concat([partition["train"], partition["validation"]])
        if partition["train"]["label_known_by"].max() >= partition["validation"]["cutoff"].min():
            raise ValueError("Legacy training outcomes extend beyond the first validation arrival")
        if partition["final_train"]["label_known_by"].max() >= partition["test"]["cutoff"].min():
            raise ValueError("Legacy development outcomes extend beyond the first test arrival")
        return partition

    validation_season = test_season - 1
    if task.dataset == "squad":
        validation_date = frame.loc[frame["event_season"].eq(validation_season), "cutoff"].min()
        test_date = frame.loc[frame["event_season"].eq(test_season), "cutoff"].min()
    else:
        validation_date = pd.Timestamp(validation_season, 7, 1)
        test_date = pd.Timestamp(test_season, 7, 1)
    train = frame["event_season"].lt(validation_season) & frame["label_known_by"].lt(validation_date)
    development = frame["event_season"].lt(test_season) & frame["label_known_by"].lt(test_date)
    validation = frame["event_season"].eq(validation_season) & frame["label_known_by"].lt(test_date)
    test = frame["event_season"].eq(test_season)
    validation_window = frame["event_season"].eq(validation_season)
    selected = {
        "train": frame.loc[train & eligible].copy(), "validation": frame.loc[validation & eligible].copy(),
        "final_train": frame.loc[development & eligible].copy(), "test": frame.loc[test & eligible].copy(),
        "validation_candidates": frame.loc[validation_window].copy(), "test_candidates": frame.loc[test].copy(),
    }
    if any(selected[name].empty for name in ("train", "validation", "test")):
        raise ValueError(f"A chronological split is empty for {task.name}: { {name: len(rows) for name, rows in selected.items()} }")
    if task.classification and any(selected[name][task.target].nunique() != 2 for name in ("train", "validation", "test")):
        raise ValueError(f"Each labeled split must contain both outcome classes for {task.name}")
    if (set(selected["train"]["case_id"]) & set(selected["validation"]["case_id"]) or
            set(selected["final_train"]["case_id"]) & set(selected["test"]["case_id"])):
        raise ValueError(f"Overlapping evaluation cases for {task.name}")
    return selected


def f1_threshold(target, score, fixed=None):
    if fixed is not None:
        return fixed
    precision, recall, thresholds = precision_recall_curve(target, score)
    numerator = 2 * precision[:-1] * recall[:-1]
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return float(thresholds[np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]])


def ranked_cases(task, candidates, scores):
    columns = [name for name in ("case_id", "event_id", "player_id", "club_id", "role", "cutoff", "event_season",
                                  "label_status", "role_provenance", "latest_fixture_before_scouting",
                                  "stint_open_or_past_club_calendar") if name in candidates]
    ranked = candidates[columns].copy().assign(score=np.asarray(scores))
    if task.dataset == "squad":
        ranked["ranking_group"] = ranked["event_id"]
        tie = "role"
    else:
        half_season = np.where(ranked["cutoff"].dt.month.ge(7), "summer_half", "winter_half")
        group = ranked["club_id"].astype("string") + "/" + ranked["role"].astype("string") + "/" + ranked["event_season"].astype(str) + "/" + half_season
        ranked["ranking_group"] = group.fillna("unresolved/" + ranked["case_id"].astype(str))
        tie = "player_id"
    # Transfer success ranks lower predicted risk first. Squad gap and rating rank higher scores first.
    ranked = ranked.sort_values(["ranking_group", "score", tie], ascending=[True, task.name == "transfer_success", True])
    ranked["rank"] = ranked.groupby("ranking_group", dropna=False).cumcount() + 1
    return ranked


def evaluate(task, cases, ranking, cutoff=None, probability_output=True):
    outcomes = cases.set_index("case_id")[task.target]
    rows = ranking.loc[ranking["case_id"].isin(outcomes.index)].copy()
    rows["actual"] = rows["case_id"].map(outcomes).astype(float)
    y = rows["actual"].to_numpy()
    estimate = rows["score"].to_numpy()
    size = len(y)
    if not task.classification:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConstantInputWarning)
            rho = spearmanr(y, estimate).statistic
        return {"rows": size, "mae": mean_absolute_error(y, estimate), "rmse": root_mean_squared_error(y, estimate),
                "r2": r2_score(y, estimate), "spearman": float(rho)}
    predicted = estimate >= cutoff
    probability = np.clip(estimate, 1e-7, 1 - 1e-7)
    result = {"rows": size, "positive": int(y.sum()), "prevalence": float(y.mean()),
              "average_precision": average_precision_score(y, estimate), "roc_auc": roc_auc_score(y, estimate),
              "precision": precision_score(y, predicted, zero_division=0), "recall": recall_score(y, predicted, zero_division=0),
              "f1": f1_score(y, predicted, zero_division=0),
              "brier": brier_score_loss(y, probability) if probability_output else None,
              "log_loss": log_loss(y, probability, labels=[0, 1]) if probability_output else None, "threshold": float(cutoff),
              "scores_outside_probability_range": int(((estimate < 0) | (estimate > 1)).sum())}
    if probability_output:
        reliability = pd.DataFrame({"actual": y, "probability": probability, "bin": (probability * 10).astype(int)})
        summary = reliability.groupby("bin").agg(rows=("actual", "size"), observed=("actual", "mean"),
                                                  predicted=("probability", "mean"))
        result["calibration_error_10_bins"] = float(((summary["observed"] - summary["predicted"]).abs() * summary["rows"]).sum() / size)
    else:
        result["calibration_error_10_bins"] = None
    if task.dataset == "squad":
        positives = rows.loc[rows["actual"].eq(1)]
        recalled = positives["rank"].le(3).groupby(positives["ranking_group"]).mean()
        result.update({"positive_events": len(recalled), "recall_at_3": float(recalled.mean()),
                       "hit_at_3": float(recalled.gt(0).mean())})
    else:
        paired = [roc_auc_score(group["actual"], group["score"]) for _, group in rows.groupby("ranking_group")
                  if group["actual"].nunique() == 2]
        result.update({"mixed_outcome_club_role_windows": len(paired),
                       "within_club_role_window_auc": float(np.mean(paired)) if paired else None})
    return result
