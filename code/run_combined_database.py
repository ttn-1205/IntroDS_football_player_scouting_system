"""Deduplicate both FotMob collections and refit the existing scouting pipeline."""

import argparse
from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pandas as pd


import run_new_database_models as pipeline


from pipeline_paths import FOTMOB_LEGACY, RAW_ARCHIVE, RUNS

OUT = RUNS / "combined_legacy_reproduction"
ARCHIVE = RAW_ARCHIVE
TARGET_COUNTS = {"squad_gap": (1300, 150, 150), "transfer_fit": (150, 20, 20)}
SPLITS = ("train", "validation", "test")


def load_archive(fixtures, raw):
    accepted = {}
    audit = Counter()
    with (raw / "raw_manifest.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            item = json.loads(line)
            if (item.get("provider"), item.get("collection"), item.get("snapshot_id")) != (
                    "fotmob", "fotmob_matches", "legacy_2026_11"):
                continue
            audit["archived FotMob packets scanned"] += 1
            mid = int(item["source_entity_id"])
            if mid not in fixtures:
                audit["archive packets outside shared catalogue"] += 1
                continue
            try:
                contents = (raw / item["raw_object"]).read_bytes()
                packet = json.loads(gzip.decompress(contents) if contents.startswith(b"\x1f\x8b") else contents)
                payload = packet.get("page_props") or packet.get("payload") or packet
                actual_id = payload.get("general", {}).get("matchId")
                row = pipeline.normalize_snapshot({"payload": payload, "returned_match_id": actual_id},
                                                  fixtures[mid], rich=True)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                audit["invalid archive packets"] += 1
                audit[f"archive invalid: {type(error).__name__}: {error}"] += 1
                continue
            row["source"] = "old_fotmob_cache"
            row["archive_object"] = item["raw_object"]
            if mid not in accepted or pipeline.detail_quality(row) > pipeline.detail_quality(accepted[mid]):
                accepted[mid] = row
    if not accepted:
        raise ValueError("No verified cached FotMob matches were found")
    return accepted, dict(audit)


def combine(source, archive, out):
    catalogue, newer, new_audit = pipeline.ingest(source, include_source=True)
    old, old_audit = load_archive(catalogue, archive)
    new_by_id = {row["id"]: row for row in newer}
    overlap = sorted(old.keys() & new_by_id.keys())
    combined = dict(old)
    for mid, row in new_by_id.items():
        existing = combined.get(mid)
        if existing is None or pipeline.detail_quality(row) >= pipeline.detail_quality(existing):
            combined[mid] = {**row, "source": f"new_{row['source']}"}
    for mid, chosen in combined.items():
        chosen["collections_with_fixture"] = [
            name for name, index in (("old_fotmob_cache", old), ("new_fotmob_collection", new_by_id))
            if mid in index
        ]
    records = sorted(combined.values(), key=lambda row: (row["kickoff"], row["id"]))
    assert len(records) == len(old) + len(new_by_id) - len(overlap)
    partial = out / "raw_matches.zip.partial"
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for row in records:
            original = (archive / row["archive_object"] if row["source"] == "old_fotmob_cache"
                        else source / row["source_file"])
            gzipped = original.suffix.lower() == ".gz"
            member = f"matches/{row['id']}.json" + (".gz" if gzipped else "")
            bundle.write(original, member, compress_type=ZIP_STORED if gzipped else ZIP_DEFLATED)
            row["raw_member"] = member
    partial.replace(out / "raw_matches.zip")
    summary = {
        "old_verified_matches": len(old), "new_verified_matches": len(new_by_id),
        "overlap": len(overlap), "old_only": len(old.keys() - new_by_id.keys()),
        "new_only": len(new_by_id.keys() - old.keys()), "combined_verified_matches": len(records),
        "overlapping_match_ids": overlap, "retained_from": dict(Counter(row["source"] for row in records)),
        "old_audit": old_audit, "new_audit": new_audit,
    }
    pipeline.write_json(out / "merge_audit.json", summary)
    pipeline.write_eda(catalogue, records, {**old_audit, **new_audit}, out)
    return records


def closest_split(frame, decision, goals, squad):
    dates = sorted(set(frame[decision]))
    start, end = frame[decision], frame["label_end"]
    best = None
    feasible = 0
    for left, right in combinations(dates[1:], 2):
        raw = (start.lt(left), start.ge(left) & start.lt(right), start.ge(right))
        masks = (raw[0] & end.le(left), raw[1] & end.le(right), raw[2])
        counts = tuple(int(mask.sum()) for mask in masks)
        if not all(counts):
            continue
        if squad and any(frame.loc[mask, "label"].nunique() != 2 for mask in masks):
            continue
        feasible += 1
        distance = sum(abs(actual - requested) for actual, requested in zip(counts, goals))
        purged = len(frame) - sum(counts)
        # Minimize count error, then keep as many rows as possible.
        score = (distance, purged, abs(counts[0] - goals[0]), left, right)
        if best is None or score < best[0]:
            best = (score, masks, raw)
    if best is None:
        raise ValueError("No chronological train/validation/test split can support the agreed models")
    (distance, purged, _, left, right), masks, raw = best
    frame = frame.copy()
    frame["split"] = "purged"
    for name, mask in zip(SPLITS, masks):
        frame.loc[mask, "split"] = name
    train, val, test = parts = [frame[mask] for mask in masks]
    assert train[decision].max() < val[decision].min() < test[decision].min()
    assert val[decision].max() < test[decision].min()
    assert train.label_end.max() <= val[decision].min() and val.label_end.max() <= test[decision].min()
    assert frame.groupby("event_id").split.nunique().max() == 1
    protocol = {
        "evaluation": "closest strictly chronological split with purged outcome windows",
        "target_counts": dict(zip(SPLITS, goals)), "cutoffs": [str(left), str(right)],
        "counts_before_purge": {name: int(mask.sum()) for name, mask in zip(SPLITS, raw)},
        "date_ranges": {name: [str(part[decision].min()), str(part[decision].max())]
                        for name, part in zip(SPLITS, parts)},
        "feasible_cutoff_pairs": feasible, "absolute_count_error": distance, "exact_counts": distance == 0,
        "purged": purged,
    }
    return frame, parts, protocol


def set_squad_gap_macro_ap(result, predictions):
    from sklearn.metrics import average_precision_score

    test = predictions.loc[predictions["split"].eq("test")]
    groups = {position: rows for position, rows in test.groupby("position", sort=True)}
    counts = {
        position: {"rows": len(games), "positives": int(games["label"].sum())}
        for position, games in groups.items()
    }
    included = [position for position, count in counts.items() if count["positives"]]
    if not included:
        raise ValueError("Macro AP requires at least one test position with a positive label")

    model_columns = {
        "recent_weak_rate": ("recent_weak_rate",),
        "logistic": ("logistic",),
        "xgboost": tuple(f"xgboost_{seed}" for seed in pipeline.SEEDS),
    }
    for model in ("position_balanced_logistic", "legacy_xgboost"):
        if model in result["models"]:
            model_columns[model] = (model,)
    for model, columns in model_columns.items():
        position_scores = {
            position: [
                float(average_precision_score(groups[position]["label"], groups[position][column]))
                for column in columns
            ]
            for position in included
        }
        seed_scores = [mean(scores) for scores in zip(*position_scores.values())]
        result["models"][model]["ap"] = {
            "mean": mean(seed_scores),
            "sd": stdev(seed_scores) if len(seed_scores) > 1 else None,
        }
        for position, scores in position_scores.items():
            counts[position].setdefault("ap_by_model", {})[model] = mean(scores)

    result["ap_protocol"] = {
        "aggregation": "unweighted mean of position-level AP on the test split",
        "included_positions": included,
        "excluded_positions": sorted(set(pipeline.POSITIONS) - set(included)),
        "constant_ranking_ap": mean(counts[p]["positives"] / counts[p]["rows"] for p in included),
        "by_position": counts,
    }


def rescore_squad_gap(out):
    metrics_path = out / "model_metrics.json"
    metrics = pipeline.load(metrics_path)
    predictions = pd.read_csv(out / "squad_gap_predictions.csv", float_precision="round_trip")
    set_squad_gap_macro_ap(metrics["squad_gap"], predictions)
    pipeline.write_json(metrics_path, metrics)


def fit_squad_gap_refits(result, frame, predictions):
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, precision_recall_curve
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier

    train = frame.loc[frame.split.eq("train")]
    held = frame.loc[frame.split.isin(("validation", "test"))].sort_values("split", ascending=False, kind="stable")
    keys = ["event_id", "split", "position", "label"]
    if not held[keys].reset_index(drop=True).equals(predictions[keys].reset_index(drop=True)):
        raise ValueError("Saved squad-gap predictions do not match the feature rows and split assignments")
    categorical = ["league", "xi_formation", "coach_formation"]

    def design(categories, legacy=False):
        numeric_steps = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=legacy),
            StandardScaler(),
        )
        encoder = OneHotEncoder(
            handle_unknown="ignore", drop=None if legacy else "first", sparse_output=False,
        )
        if not legacy:
            encoder = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), encoder)
        return ColumnTransformer([("numeric", numeric_steps, list(pipeline.SQUAD_FEATURES)),
                                  ("categorical", encoder, categories)])

    scores = np.empty(len(held))
    held_positions = held.position.to_numpy()
    support = {}
    for position in sorted(set(held_positions)):
        subset = train.loc[train.position.eq(position)]
        mask = held_positions == position
        support[position] = {"rows": len(subset), "positives": int(subset.label.sum())}
        if subset.label.nunique() < 2:
            scores[mask] = subset.label.mean() if len(subset) else train.label.mean()
            support[position]["prevalence_fallback"] = True
            continue
        logistic = make_pipeline(design(categorical), LogisticRegression(
            C=.1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=42,
        ))
        logistic.fit(subset, subset.label)
        scores[mask] = logistic.predict_proba(held.loc[mask])[:, 1]

    boost = make_pipeline(design(["position", *categorical], legacy=True), XGBClassifier(
        n_estimators=100, max_depth=2, learning_rate=.05, reg_lambda=2,
        objective="binary:logistic", tree_method="hist", n_jobs=1, random_state=42,
    ))
    boost.fit(train, train.label)
    predictions = predictions.copy()
    predictions["position_balanced_logistic"] = scores
    predictions["legacy_xgboost"] = boost.predict_proba(held)[:, 1].astype(float)
    validation = predictions.loc[predictions.split.eq("validation")]
    test = predictions.loc[predictions.split.eq("test")]

    for name in ("position_balanced_logistic", "legacy_xgboost"):
        precision, recall, cutoffs = precision_recall_curve(validation.label, validation[name])
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
        cutoff = float(cutoffs[np.flatnonzero(np.isclose(f1, f1.max()))[-1]])
        flags = test[name].ge(cutoff)
        tp = int((flags & test.label.eq(1)).sum())
        result["models"][name] = {
            metric: {"mean": float(value), "sd": None}
            for metric, value in {
                "brier": brier_score_loss(test.label, test[name]),
                "precision": tp / flags.sum() if flags.any() else 0,
                "recall": tp / test.label.sum(),
                "validation_cutoff": cutoff,
                "test_flags": flags.sum(),
            }.items()
        }
    result["refit_configurations"] = {
        "position_balanced_logistic": {
            "C": .1, "class_weight": "balanced", "solver": "liblinear", "max_iter": 2000,
            "random_state": 42, "training_support_by_position": support,
        },
        "legacy_xgboost": {
            "n_estimators": 100, "max_depth": 2, "learning_rate": .05, "reg_lambda": 2,
            "objective": "binary:logistic", "tree_method": "hist", "n_jobs": 1, "random_state": 42,
        },
    }
    set_squad_gap_macro_ap(result, predictions)
    return predictions


def refit_saved_squad_gap(out):
    metrics_path = out / "model_metrics.json"
    metrics = pipeline.load(metrics_path)
    frame = pd.read_csv(out / "squad_gap_features_and_splits.csv", float_precision="round_trip")
    predictions_path = out / "squad_gap_predictions.csv"
    predictions = pd.read_csv(predictions_path, float_precision="round_trip")
    updated = fit_squad_gap_refits(metrics["squad_gap"], frame, predictions)
    updated.to_csv(predictions_path, index=False)
    pipeline.write_json(metrics_path, metrics)


def fit(records, out):
    teams, players, by_league_role, by_role = pipeline.rollup(records)
    tasks = {}
    for name, goals in TARGET_COUNTS.items():
        squad = name == "squad_gap"
        rows, audit = (pipeline.build_squad(teams, by_league_role, by_role) if squad
                       else pipeline.build_transfer(teams, players))
        decision = "decision_date" if squad else "arrival_date"
        print(f"{name}: {len(rows)} rows before split selection", flush=True)
        frame, parts, protocol = closest_split(pd.DataFrame(rows), decision, goals, squad)
        frame.to_csv(out / f"{name}_features_and_splits.csv", index=False)
        result, predictions = pipeline.fit_models(frame, parts, squad, protocol)
        if squad:
            predictions = fit_squad_gap_refits(result, frame, predictions)
        predictions.to_csv(out / f"{name}_predictions.csv", index=False)
        columns = list(pipeline.SQUAD_FEATURES + ("position", "league", "xi_formation", "coach_formation") if squad
                       else pipeline.TRANSFER_FEATURES + ("role", "destination_league", "coach_formation"))
        frame.groupby("split")[columns].apply(lambda part: part.isna().mean()).T.to_csv(
            out / f"{name}_missingness.csv")
        tasks[name] = {"audit": audit, **result}
        pipeline.write_json(out / "model_metrics.json", tasks)
        print(f"{name}: {result['split']}, purged={result['purged']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-source", type=Path, default=FOTMOB_LEGACY)
    parser.add_argument("--old-cache", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=OUT)
    squad_command = parser.add_mutually_exclusive_group()
    squad_command.add_argument("--rescore-squad-gap", action="store_true",
                               help="Recompute macro AP from saved predictions without fitting models")
    squad_command.add_argument("--refit-squad-gap", action="store_true",
                               help="Refit the two squad-gap variants on the saved chronological split")
    args = parser.parse_args()
    if args.rescore_squad_gap:
        rescore_squad_gap(args.out)
        return
    if args.refit_squad_gap:
        refit_saved_squad_gap(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    records = combine(args.new_source, args.old_cache, args.out)
    fit(records, args.out)


if __name__ == "__main__":
    main()
