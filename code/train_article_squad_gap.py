"""Train and test squad-gap models on article labels in rolling season windows."""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from pipeline_paths import LABEL_DATA, REFRESHED_RUN, RUNS
from run_new_database_models import POSITIONS, SEEDS, SQUAD_FEATURES, write_json
from score_article_holdout import KEY, proxy_metrics
from xgboost import XGBClassifier

OUT = RUNS / "article_squad_gap"
SEASONS = ("2021/2022", "2022/2023", "2023/2024", "2024/2025", "2025/2026")
CATEGORIES = ("position", "league", "xi_formation", "coach_formation")
REFERENCE_FAMILIES = ("shared_logistic", "full_xgboost")
EXPANDED_FAMILIES = (*REFERENCE_FAMILIES, "pooled_role_logistic", "penalized_gam", "histogram_boosting")
ROLE_SIGNAL = ("recent_role_weak_rate", "xi_role_mean_rating")


def build_labels():
    cases = pd.read_csv(REFRESHED_RUN / "squad_gap_features_and_splits.csv", float_precision="round_trip")
    cases = cases.rename(columns={"split": "original_split", "label": "fotmob_proxy_label"})
    if cases.duplicated(KEY).any() or set(cases.season) != set(SEASONS):
        raise ValueError("Unexpected club–season–position feature population")
    for name in CATEGORIES:
        cases[name] = cases[name].astype(object).where(cases[name].notna(), np.nan)
    articles = pd.read_csv(LABEL_DATA / "squadgap_ground_truth_processed.csv")
    positive = articles.loc[
        articles.reported_gap.eq(1) & articles.model_alignment.eq("matches_model_outcome_window"),
        ["model_event_id", "model_position", "time", "source_url"],
    ].rename(columns={"model_event_id": "event_id", "model_position": "position"})
    evidence = positive.merge(cases[KEY + ["decision_date", "label_end"]], on=KEY, validate="many_to_one")
    if len(evidence) != len(positive) or not (
        evidence.time.ge(evidence.decision_date) & evidence.time.lt(evidence.label_end)
    ).all():
        raise ValueError("A reported gap does not have a valid forecast outcome window")
    grouped = evidence.groupby(KEY, as_index=False).agg(
        report_count=("time", "size"), first_report_date=("time", "min"),
        report_urls=("source_url", lambda urls: " | ".join(sorted(set(urls)))),
    )
    result = cases.merge(grouped, on=KEY, how="left", validate="one_to_one")
    result["report_count"] = result.report_count.fillna(0).astype(int)
    result["article_reported"] = result.report_count.gt(0)
    result["article_label_status"] = np.where(result.article_reported, "reported_gap", "unlabelled_proxy_negative")
    return result


def shrink_role_terms(values):
    signals, roles = values[:, :len(ROLE_SIGNAL)], values[:, len(ROLE_SIGNAL):]
    interactions = (roles[:, :, None] * signals[:, None, :]).reshape(len(values), -1)
    # A half-scale coefficient block incurs four times the L2 penalty per unit of effect.
    return 0.5 * np.column_stack((roles, interactions))


def train_models(train, families=REFERENCE_FAMILIES):
    numeric = [name for name in SQUAD_FEATURES if train[name].notna().any()]
    categories = [name for name in CATEGORIES if train[name].notna().any()]
    if train.article_reported.nunique() < 2:
        raise ValueError("Training data must contain both article proxy classes")

    def encode():
        return make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                             OneHotEncoder(handle_unknown="ignore", sparse_output=False))

    def design(scale, *, pooled=False, additive=False):
        spline_columns = [name for name in (*ROLE_SIGNAL, "xi_role_start_share")
                          if additive and train[name].nunique() >= 3]
        values = (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
                  if scale else "passthrough")
        terms = [
            ("numeric", values, [name for name in numeric if name not in spline_columns]),
            ("category", encode(), [name for name in categories if not pooled or name != "position"]),
        ]
        if pooled:
            raw_terms = ColumnTransformer([
                ("signals", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                          StandardScaler()), list(ROLE_SIGNAL)),
                ("roles", encode(), ["position"]),
            ])
            terms.append(("role_deviations", make_pipeline(raw_terms, FunctionTransformer(shrink_role_terms)),
                          ["position", *ROLE_SIGNAL]))
        if spline_columns:
            terms.append(("curves", make_pipeline(SimpleImputer(strategy="median"),
                          SplineTransformer(n_knots=3, degree=2, include_bias=False, extrapolation="constant"),
                          StandardScaler()), spline_columns))
            terms.append(("curve_missing", MissingIndicator(features="all"), spline_columns))
        return ColumnTransformer(terms)

    y = train.article_reported.astype(int)
    estimators = {
        "shared_logistic": lambda: [make_pipeline(design(True), LogisticRegression(C=.3, max_iter=1500))],
        "full_xgboost": lambda: [
            make_pipeline(design(False), XGBClassifier(
                n_estimators=60, max_depth=2, learning_rate=.05, reg_lambda=3,
                min_child_weight=3, subsample=.85, colsample_bytree=.85, tree_method="hist",
                n_jobs=2, random_state=seed))
            for seed in SEEDS
        ],
        "pooled_role_logistic": lambda: [
            make_pipeline(design(True, pooled=True), LogisticRegression(C=.3, max_iter=1500))
        ],
        "penalized_gam": lambda: [
            make_pipeline(design(True, additive=True), LogisticRegression(C=.3, max_iter=1500))
        ],
        "histogram_boosting": lambda: [
            make_pipeline(design(False), HistGradientBoostingClassifier(
                max_iter=60, max_depth=2, max_leaf_nodes=4, learning_rate=.05,
                min_samples_leaf=20, l2_regularization=3, early_stopping=False, random_state=42))
        ],
    }
    return {name: [estimator.fit(train, y) for estimator in estimators[name]()] for name in families}


def position_prior(train):
    counts = train.groupby("position").article_reported.agg(["sum", "size"])
    return ((counts["sum"] + 10 * train.article_reported.mean()) / (counts["size"] + 10)).to_dict()


def scores(models, prevalence, rows, *, role_prior=None):
    result = {
        "always_no_report": np.full(len(rows), prevalence),
        "recent_weakness": rows.recent_role_weak_rate.fillna(prevalence).to_numpy(),
    }
    if role_prior is not None:
        result["position_prior"] = rows.position.map(role_prior).fillna(prevalence).to_numpy()
    for name, fits in models.items():
        result[name] = np.mean([fit.predict_proba(rows)[:, 1] for fit in fits], axis=0)
    return result


def select_cutoff(y, values):
    candidates = np.unique(np.r_[values, np.nextafter(values.max(), np.inf), .5])
    flags = values[:, None] >= candidates
    positive = np.asarray(y, dtype=bool)[:, None]
    tp, tn = (flags & positive).sum(axis=0), (~flags & ~positive).sum(axis=0)
    errors = len(y) - tp - tn
    f1_pos = np.divide(2 * tp, 2 * tp + errors, out=np.zeros(len(candidates)), where=2 * tp + errors > 0)
    f1_neg = np.divide(2 * tn, 2 * tn + errors, out=np.zeros(len(candidates)), where=2 * tn + errors > 0)
    f1 = (f1_pos + f1_neg) / 2
    return float(max(candidates[np.isclose(f1, f1.max(), atol=1e-12, rtol=0)]))


def evaluate(rows):
    result = proxy_metrics(rows)
    result["ap_reported"] = (float(average_precision_score(rows.article_reported, rows.score))
                             if rows.article_reported.any() else None)
    ranked = rows.sort_values(["event_id", "score", "position"], ascending=[True, False, True])
    rank = ranked.groupby("event_id").cumcount() + 1
    positives = int(rows.article_reported.sum())
    result["reported_hits_top_three"] = int((rank.le(3) & ranked.article_reported).sum())
    result["reported_recall_top_three"] = result["reported_hits_top_three"] / positives if positives else None
    return result


def split_window(cases, seasons):
    early_seasons, validation_season, test_season = seasons[:-2], seasons[-2], seasons[-1]
    early = cases.loc[cases.season.isin(early_seasons)]
    validation = cases.loc[cases.season.eq(validation_season)].copy()
    test = cases.loc[cases.season.eq(test_season)].copy()
    validation_start = validation.decision_date.min()
    test_start = test.decision_date.min()
    warmup_train = early.loc[early.label_end.le(validation_start)].copy()
    validation = validation.loc[validation.label_end.le(test_start)]
    candidates = cases.loc[cases.season.isin(seasons[:-1])]
    final_train = candidates.loc[candidates.label_end.le(test_start)].copy()
    for fold, cutoff in ((warmup_train, validation_start), (validation, test_start), (final_train, test_start)):
        if fold.empty or not (fold.decision_date.lt(cutoff) & fold.label_end.le(cutoff)).all():
            raise ValueError("Empty split or incomplete outcome before next forecast")
    return warmup_train, validation, final_train, test


def run_window(cases, seasons, *, out=OUT, families=REFERENCE_FAMILIES, include_position_prior=False):
    warmup, validation, final_train, test = split_window(cases, seasons)
    initial = train_models(warmup, families)
    warmup_prior = position_prior(warmup) if include_position_prior else None
    val_scores = scores(initial, warmup.article_reported.mean(), validation, role_prior=warmup_prior)
    cutoffs = {name: select_cutoff(validation.article_reported, values) for name, values in val_scores.items()
               if name != "always_no_report"}
    cutoffs["always_no_report"] = 1.01
    fit = train_models(final_train, families)
    final_prior = position_prior(final_train) if include_position_prior else None
    test_scores = scores(fit, final_train.article_reported.mean(), test, role_prior=final_prior)
    folds = {"train_for_validation": warmup, "validation": validation,
             "train_refit": final_train, "test": test}
    position_support = [
        {"test_season": seasons[-1], "stage": name, "position": position, "rows": len(rows),
         "positive": int(rows.article_reported.sum()), "proxy_negative": int((~rows.article_reported).sum())}
        for name, fold in folds.items() for position in POSITIONS
        for rows in [fold.loc[fold.position.eq(position)]]
    ]
    kept = KEY + ["season", "article_reported", "article_label_status", "report_count", "report_urls"]
    test_rows = pd.concat([
        test[kept].assign(model=name, score=values, predicted_gap=values >= cutoffs[name])
        for name, values in test_scores.items()
    ], ignore_index=True)
    validation_results = {
        name: evaluate(validation[kept].assign(score=values, predicted_gap=values >= cutoffs[name]))
        for name, values in val_scores.items()
    }
    # Choose only between trained models on validation. Test scores never select a model or threshold.
    chosen = max(fit, key=lambda name: validation_results[name]["macro_f1_proxy"])
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": fit, "validation_cutoffs": cutoffs, "chosen_on_validation": chosen,
                 "training_prevalence": float(final_train.article_reported.mean()), "position_prior": final_prior,
                 "training_seasons": seasons[:-1]}, out / f"models_{seasons[-1].replace('/', '-')}.joblib", compress=3)
    return test_rows, position_support, {
        "seasons": seasons, "cutoffs": cutoffs, "selected_on_validation": chosen,
        "split": {name: {"rows": len(fold), "positive": int(fold.article_reported.sum())}
                  for name, fold in folds.items()},
        "validation_metrics": validation_results,
        "test_metrics": {str(name): evaluate(rows) for name, rows in test_rows.groupby("model")},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = build_labels()
    cases.to_csv(OUT / "article_labels_and_features.csv", index=False)
    predictions, support, results = [], [], {}
    for start in range(len(SEASONS) - 3):
        years = SEASONS[start:start + 4]
        pred, positions, metrics = run_window(cases, years)
        predictions.append(pred)
        support.extend(positions)
        results[years[-1]] = metrics
    all_test = pd.concat(predictions, ignore_index=True)
    assert not all_test.duplicated(KEY + ["model"]).any()
    all_test.to_csv(OUT / "rolling_test_predictions.csv", index=False)
    pd.DataFrame(support).to_csv(OUT / "position_split_support.csv", index=False)
    strata = [(season, rows) for season, rows in all_test.groupby("season")] + [("pooled", all_test)]
    pos_metrics = [
        {"test_season": season, "model": model, "position": position, **evaluate(rows.loc[rows.position.eq(position)])}
        for season, scope in strata for model, rows in scope.groupby("model") for position in POSITIONS
    ]
    pd.DataFrame(pos_metrics).to_csv(OUT / "test_metrics_by_position.csv", index=False)
    selected = all_test.loc[all_test.model.eq(all_test.season.map(
        {season: result["selected_on_validation"] for season, result in results.items()}
    ))]
    selected_strata = list(selected.groupby("season")) + [("pooled", selected)]
    pd.DataFrame([
        {"test_season": season, "position": position, **evaluate(rows.loc[rows.position.eq(position)])}
        for season, rows in selected_strata for position in POSITIONS
    ]).to_csv(OUT / "selected_model_metrics_by_position.csv", index=False)
    summary = {
        "target": "article-reported club–season–position gap",
        "label_policy": "Unreported cases are proxy negatives, not verified negatives",
        "position_preference": "Whole chronological seasons take precedence over position quotas",
        "eligible_rows": len(cases), "reported_positive": int(cases.article_reported.sum()),
        "windows": results,
        "pooled_test": {str(name): evaluate(rows) for name, rows in all_test.groupby("model")},
        "pooled_selected_on_validation": evaluate(selected),
    }
    write_json(OUT / "metrics.json", summary)
    print({season: {"folds": res["split"], "model": res["selected_on_validation"]}
           for season, res in results.items()})
    print(summary["pooled_selected_on_validation"])


if __name__ == "__main__":
    main()
