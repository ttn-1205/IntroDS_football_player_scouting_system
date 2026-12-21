"""Score saved squad-gap predictions against dated positive-only article annotations."""

import joblib
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from pipeline_paths import LABEL_DATA, REFRESHED_RUN, RUNS
from run_new_database_models import POSITIONS, SEEDS, write_json

OUT = RUNS / "article_holdout"
KEY = ["event_id", "position"]


def proxy_metrics(rows):
    y = rows.article_reported
    flags = rows.predicted_gap
    precision, recall, f1, support = precision_recall_fscore_support(
        y, flags, labels=[True, False], zero_division=0,
    )
    return {
        "rows": len(rows),
        "flagged": int(flags.sum()),
        "reported_hits": int((flags & y).sum()),
        "unreported_flags": int((flags & ~y).sum()),
        "missed_reports": int((~flags & y).sum()),
        "unreported_not_flagged": int((~flags & ~y).sum()),
        "reported_gap_support": int(support[0]),
        "reported_gap_precision_proxy": float(precision[0]),
        "reported_gap_recall": float(recall[0]),
        "reported_gap_f1_proxy": float(f1[0]),
        "no_report_support": int(support[1]),
        "no_report_precision_proxy": float(precision[1]),
        "no_report_recall_proxy": float(recall[1]),
        "no_report_f1_proxy": float(f1[1]),
        "macro_f1_proxy": float(f1.mean()),
    }


def main():
    features = pd.read_csv(REFRESHED_RUN / "squad_gap_features_and_splits.csv")
    pool = features.loc[features.split.eq("test"), KEY + ["club_id", "season", "league",
                       "decision_date", "label_end", "label"]].rename(columns={"label": "fotmob_proxy_label"})
    predictions = pd.read_csv(REFRESHED_RUN / "squad_gap_predictions.csv", float_precision="round_trip")
    columns = [f"xgboost_{seed}" for seed in SEEDS]
    scores = predictions.loc[predictions.split.eq("test"), KEY + columns]
    holdout = pool.merge(scores, on=KEY, how="left", validate="one_to_one")
    if len(pool) != len(scores) or holdout[columns].isna().any().any():
        raise ValueError("Saved predictions do not cover the full original holdout")
    if set(holdout.position) != set(POSITIONS):
        raise ValueError("The holdout differs from the 11 expected model positions")

    labels = pd.read_csv(LABEL_DATA / "squadgap_ground_truth_processed.csv")
    eligible = labels.loc[
        labels.reported_gap.eq(1) & labels.model_alignment.eq("matches_model_outcome_window"),
        ["model_event_id", "model_position", "time", "source_url"],
    ].rename(columns={"model_event_id": "event_id", "model_position": "position"})
    evidence = pool[KEY + ["decision_date", "label_end"]].merge(eligible, on=KEY, validate="one_to_many")
    if not (evidence.time.ge(evidence.decision_date) & evidence.time.lt(evidence.label_end)).all():
        raise ValueError("An article label falls outside its model outcome window")
    grouped = evidence.groupby(KEY, as_index=False).agg(
        reports=("time", "size"), first_report_date=("time", "min"),
        article_urls=("source_url", lambda values: " | ".join(sorted(set(values)))),
    )
    holdout = holdout.merge(grouped, on=KEY, how="left", validate="one_to_one")
    holdout["reports"] = holdout.reports.fillna(0).astype(int)
    holdout["article_reported"] = holdout.reports.gt(0)
    holdout["article_label_status"] = holdout.article_reported.map({True: "reported_gap", False: "unlabelled"})

    models = joblib.load(REFRESHED_RUN / "squad_gap_full_xgboost.joblib")
    thresholds = {seed: float(models[seed]["threshold"]) for seed in SEEDS}
    votes = [holdout[f"xgboost_{seed}"].ge(thresholds[seed]) for seed in SEEDS]
    holdout["positive_votes"] = sum(vote.astype(int) for vote in votes)
    holdout["predicted_gap"] = holdout.positive_votes.ge(2)
    holdout["mean_xgboost_score"] = holdout[columns].mean(axis=1)
    holdout = holdout.sort_values(["event_id", "mean_xgboost_score", "position"], ascending=[True, False, True])
    holdout["within_club_rank"] = holdout.groupby("event_id").cumcount() + 1
    by_position = pd.DataFrame([
        {"position": position, **proxy_metrics(holdout.loc[holdout.position.eq(position)])}
        for position in POSITIONS
    ])
    top_three = holdout.within_club_rank.le(3)
    clubs = holdout.groupby("event_id").article_reported.agg(["sum", "size"])
    positives = int(holdout.article_reported.sum())
    top_three_hits = int((top_three & holdout.article_reported).sum())
    expected_random_hits = float((clubs["sum"] * clubs["size"].clip(upper=3) / clubs["size"]).sum())
    summary = {
        "model": "Full-feature XGBoost, majority vote at saved per-seed FotMob validation thresholds",
        "thresholds": thresholds,
        "articles_linked_to_holdout": int(evidence.source_url.nunique()),
        "article_report_rows": len(evidence),
        "club_season_cases": int(len(clubs)),
        "club_season_cases_with_a_reported_gap": int(clubs["sum"].gt(0).sum()),
        "reported_gaps_in_top_three": top_three_hits,
        "reported_gap_recall_at_three": top_three_hits / positives,
        "top_three_slots": int(top_three.sum()),
        "expected_random_top_three_hits": expected_random_hits,
        "expected_random_reported_gap_recall_at_three": expected_random_hits / positives,
        "by_label_and_macro_with_unreported_as_negative_proxy": proxy_metrics(holdout),
        "always_no_report_macro_f1_proxy": proxy_metrics(holdout.assign(predicted_gap=False))["macro_f1_proxy"],
        "position_macro_f1_proxy_mean": float(by_position.macro_f1_proxy.mean()),
        "limitation": "The article file identifies positives only. Unreported cases are unknown.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(OUT / "all_holdout_positions.csv", index=False)
    by_position.to_csv(OUT / "metrics_by_position.csv", index=False)
    write_json(OUT / "metrics.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
