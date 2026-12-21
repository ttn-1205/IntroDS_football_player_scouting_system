"""Approved analyses on frozen report inputs. Run with python -B run_analysis.py."""
import ast
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "code"))

from pipeline_paths import RUNS, TRANSFER_RUN

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import transfer_iteration_models as transfer
from transfer_regression import score as transfer_metrics

GAP = RUNS / "gap_study"
TF = TRANSFER_RUN
OUT = RUNS / "report_analysis"
N = 2000
SEED = 20261221


def write(rows, filename):
    pd.DataFrame(rows).to_csv(OUT / filename, index=False)


def assert_scores(new, frozen, name):
    max_error = float(np.max(np.abs(new - frozen)))
    print(f"{name}: maximum prediction difference {max_error:.3g}", flush=True)
    if max_error > 1e-5:
        raise ValueError(f"{name}: predictions differ from the frozen run")


def cluster_samples(groups, rng, n=N):
    members = list(pd.Series(groups).groupby(groups, sort=True).indices.values())
    for draw in rng.integers(len(members), size=(n, len(members))):
        yield np.concatenate([members[i] for i in draw])


def interval_rows(rows, study, comparison, method, metric, observed, values):
    for label, index in (("model", 0), ("reference", 1), ("difference", 2)):
        column = values[:, index]
        low, high = (np.nanquantile(column, [.025, .975])
                     if np.isfinite(column).any() else (np.nan, np.nan))
        rows.append(dict(study=study, comparison=comparison, resampling=method,
                         metric=metric, quantity=label, estimate=observed[index],
                         lower=low, upper=high, valid_replicates=np.isfinite(column).sum()))


def gap_intervals():
    rng = np.random.default_rng(SEED)
    pred = pd.read_csv(GAP / "models/predictions.csv").query("method == 'last'")
    rows = []
    for year, length, model in ((2025, 3, "gam"), (2026, 5, "pooled")):
        block = pred.query("year == @year and length == @length")
        merged = block[block.family.eq(model)].merge(
            block[block.family.eq("prior")][["event_id", "position", "score", "flag"]],
            on=["event_id", "position"], suffixes=("", "_prior"), validate="1:1")
        keys = ["macro", "precision", "recall", "AP", "AUC", "top3", "ndcg", "brier"]
        intervals = []
        # A repeated draw of a club-season must remain a separate ranked list.
        groups = list(merged.groupby("event_id", sort=True).indices.values())
        sizes = np.array([len(ix) for ix in groups])
        for draw in rng.integers(len(groups), size=(N, len(groups))):
            ix = np.concatenate([groups[i] for i in draw])
            sampled = merged.iloc[ix].copy()
            sampled["event_id"] = np.repeat(np.arange(len(draw)), sizes[draw])
            intervals.append(gap_pair(sampled, keys))
        observed = gap_pair(merged, keys)
        intervals = np.array(intervals)
        comparison = f"{year}-{length}: {model} minus prior"
        for i, key in enumerate(keys):
            interval_rows(rows, "squad gap", comparison, "club-season", key, observed[i], intervals[:, i])
    write(rows, "squad_gap_intervals.csv")


def gap_pair(frame, keys):
    import gap_models as gap

    values = []
    for suffix in ("", "_prior"):
        score = frame["score" + suffix].to_numpy()
        # Reuse the rank and score definitions, then use the stored decisions exactly.
        stats = gap.metrics(frame, score, np.inf)
        stats.update(gap.classification(frame.target.to_numpy(int), frame["flag" + suffix].to_numpy()))
        values.append(np.array([stats.get(k, np.nan) for k in keys]))
    return np.column_stack([*values, values[0] - values[1]])


def transfer_intervals():
    rng = np.random.default_rng(SEED + 1)
    pred = pd.read_csv(TF / "final_f2/predictions.csv").query("stage == 'test' and design == 'F2'")
    data = pd.read_csv(TF / "iteration_2/fallback.csv", usecols=["event_id", "player_id", "destination_club"])
    keys = ["mae", "rmse", "r2", "rho", "bias", "macro_f1", "balanced", "auc", "tn", "fn",
            "precision", "recall", "specificity", "rejected"]
    comparisons = [
        ("Forest-6", "I1", "Mean-0", "reference"),
        ("Ridge-5", "I2", "Mean-0", "reference"),
        ("Boost-6", "I1", "Mean-0", "reference"),
        ("Tree-6", "I2", "Mean-0", "reference"),
        ("Boost-1", "I2", "Boost-1", "I1"),
    ]
    output = []
    for a, ascheme, b, bscheme in comparisons:
        left = pred.query("id == @a and scheme == @ascheme")[["event_id", "rating", "prediction"]]
        right = pred.query("id == @b and scheme == @bscheme")[["event_id", "rating", "prediction"]]
        pair = left.merge(right, on=["event_id", "rating"], suffixes=("", "_reference"), validate="1:1")
        pair = pair.merge(data, on="event_id", validate="1:1")
        assert len(pair) == 584
        y, p, q = [pair[col].to_numpy() for col in ["rating", "prediction", "prediction_reference"]]

        def compare(ix):
            values = [[stats[k] for k in keys] for stats in (transfer_metrics(y[ix], p[ix]), transfer_metrics(y[ix], q[ix]))]
            return np.column_stack([*values, np.asarray(values[0]) - values[1]])

        observed = compare(np.arange(len(pair)))
        name = f"{a} {ascheme} minus {b} {bscheme}"
        for group in ("player_id", "destination_club"):
            scores = np.array([compare(ix) for ix in cluster_samples(pair[group].to_numpy(), rng)])
            for i, key in enumerate(keys):
                interval_rows(output, "transfer fit", name, group, key, observed[i], scores[:, i])
    write(output, "transfer_fit_intervals.csv")


def gap_frames():
    data = pd.read_csv(GAP / "eda/features.csv.gz", low_memory=False)
    return data[data.main.notna()].assign(target=lambda d: d.main.astype(int))


def transfer_frames():
    data = pd.read_csv(TF / "iteration_2/fallback.csv", low_memory=False).query("not extra")
    tr, va = transfer.split(data, 3, "validation")
    refit, test = transfer.split(data, 3, "test")
    return tr, va, refit, test


def extend_squad_grid(data):
    import gap_models as gap

    rows = []
    warm, val = gap.split(data, 2022, 2024)
    parts = gap.design(warm, val, gap.FEATURES)
    y = val.target.to_numpy()
    for role_scale in (.25, .5, .75, 1, 1.25, 1.5, 2):
        for c in (.01, .1, .3, 1, 3, 10):
            scores = gap.score(warm, val, parts, "pooled", (c, role_scale))
            cutoff = gap.select_cutoff(y, scores)
            rows.append(dict(family="role-adjusted logistic", scheme="uniform", extended=role_scale > 1,
                             settings=json.dumps(dict(C=c, role_scale=role_scale)),
                             validation=len(val), cutoff=cutoff, **gap.classification(y, scores >= cutoff)))
    write(rows, "extended_squad_gap_validation.csv")


def extend_transfer_grid(frames):
    train, validation, _, _ = frames
    original = pd.read_csv(TF / "final_f2/validation.csv")
    matrix = transfer.features(train, validation, "F2")
    rows = []
    extensions = {
        "Forest": ("I1", [dict(min_samples_leaf=m, max_features=f) for m in (30, 40) for f in (.5, 1.)]),
        "Boost": ("I1", [dict(max_leaf_nodes=l, l2_regularization=a)
                          for l in (31, 47, 63) for a in (10, 20, 30) if (l, a) != (31, 10)]),
        "Tree": ("I2", [dict(max_depth=d, min_samples_leaf=m)
                         for d in (12, 16, 20) for m in (40, 60, 80) if (d, m) != (12, 40)]),
    }
    for family, (scheme, options) in extensions.items():
        saved = original.query("family == @family and scheme == @scheme")
        for row in saved.itertuples():
            rows.append(dict(family=family, scheme=scheme, extended=False, settings=row.parameters,
                             validation=row.n, mae=row.mae, macro_f1=row.macro_f1, auc=row.auc))
        for params in options:
            predictions = transfer.predict(family, params, train, validation, matrix, scheme == "I2")
            scores = transfer_metrics(validation.rating, predictions)
            rows.append(dict(family=family, scheme=scheme, extended=True, settings=json.dumps(params),
                             validation=len(validation), **{k: scores[k] for k in ("mae", "macro_f1", "auc")}))
    write(rows, "extended_transfer_fit_validation.csv")


def permute_blocks(test, blocks, evaluate, rng, baseline, loss, study, model, output):
    for group, columns in blocks.items():
        if not columns:
            continue
        for draw in range(200):
            shuffled = test.copy()
            shuffled.loc[:, columns] = test[columns].to_numpy()[rng.permutation(len(test))]
            metric = evaluate(shuffled)
            output.append(dict(study=study, model=model, group=group, draw=draw,
                               delta=(metric - baseline) if loss else (baseline - metric)))


def squad_attribution(data):
    import gap_models as gap

    rng = np.random.default_rng(SEED + 2)
    train, test = gap.split(data, 2022, 2025)
    saved = pd.read_csv(GAP / "models/results.csv").query("year==2025 and length==3 and method=='last'").set_index("family")
    frozen = pd.read_csv(GAP / "models/predictions.csv").query("year==2025 and length==3 and method=='last'")
    parts = gap.design(train, test, gap.FEATURES)
    coeffs, effects, permutations = [], [], []
    hypotheses = ["half_W2", "half_rating_pct", "xi_role_start_share", "half_main_share", "coach_xg"]
    groups = dict(context=gap.CONTEXT, coach_team=gap.COACH, weakness=["half_W2"],
                  lineup_role=[x for x in gap.FEATURES if x not in gap.CONTEXT + gap.COACH + ["half_W2"]])
    n = len(train)
    for family in ("shared", "pooled", "gam"):
        params = ast.literal_eval(saved.loc[family, "params"])
        matrix = gap.matrix(parts, family, params, n)
        fit = LogisticRegression(C=params[0], max_iter=1500).fit(matrix[:n], train.target)
        target = test[["event_id", "position"]].merge(
            frozen.query("family == @family")[["event_id", "position", "score"]],
            on=["event_id", "position"], how="left", validate="1:1")
        base = fit.predict_proba(matrix[n:])[:, 1]
        assert_scores(base, target.score.to_numpy(), f"squad gap {family}")

        def evaluator(frame):
            varied = gap.matrix(gap.design(train, frame, gap.FEATURES), family, params, n)[n:]
            return average_precision_score(test.target, fit.predict_proba(varied)[:, 1])

        permute_blocks(test, groups, evaluator, rng, average_precision_score(test.target, base), False,
                       "squad gap", family, permutations)
        # Controlled changes hold the other raw inputs and the fitted model fixed.
        focal = hypotheses if family != "gam" else hypotheses[:3]
        for feature in focal:
            observed = train[feature].dropna()
            if family != "gam":
                templates = [(None, test)] if family == "shared" else [(None, test)] + list(test.groupby("position"))
                for role, template in templates:
                    if role is not None and feature not in hypotheses[:2]:
                        continue
                    lo, hi = template.copy(), template.copy()
                    lo[feature] = observed.mean()
                    hi[feature] = observed.mean() + observed.std(ddof=0)
                    lo_x = gap.matrix(gap.design(train, lo, gap.FEATURES), family, params, n)[n:]
                    hi_x = gap.matrix(gap.design(train, hi, gap.FEATURES), family, params, n)[n:]
                    coeffs.append(dict(model=family, feature=feature, role=role or "all",
                                       change_log_odds=(fit.decision_function(hi_x) - fit.decision_function(lo_x)).mean()))
            else:
                # For an additive spline, centre the partial effect at the held-out median.
                bounds = test[feature].quantile([.05, .50, .95])
                values = np.linspace(bounds.iloc[0], bounds.iloc[-1], 31)
                numeric = np.r_[values, bounds.iloc[1]]
                template = pd.concat([test.iloc[[0]]] * len(numeric), ignore_index=True)
                template[feature] = numeric
                design = gap.matrix(gap.design(train, template, gap.FEATURES), family, params, n)[n:]
                logits = fit.decision_function(design)
                for x, effect in zip(values, logits[:-1]-logits[-1]):
                    effects.append(dict(feature=feature, value=x, log_odds_change=effect, reference=bounds.iloc[1]))
    write(coeffs, "squad_gap_logistic_terms.csv")
    write(effects, "squad_gap_additive_effects.csv")
    write(permutations, "squad_gap_permutations.csv")


def transfer_attribution(frames):
    rng = np.random.default_rng(SEED + 3)
    _, _, train, test = frames
    saved = pd.read_csv(TF / "final_f2/predictions.csv").query("stage=='test' and design=='F2' and id=='Ridge-5'")
    coefficients, permutations = [], []
    for design in ("F2", "F3"):
        a, b, columns = transfer.features(train, test, design)
        groups = {
            "player": [c for c in test if c.startswith("P_")],
            "destination_club": [c for c in test if c.startswith("T_")],
            "coach": [c for c in test if c.startswith("C_")],
            "destination_role": [c for c in test if c.startswith("R_") and c not in ("R_W2", "R_W3")],
        }
        if design == "F3":
            groups["weakness"] = ["R_W2"]
        for scheme in ("I1", "I2"):
            groups_y = train.rating.gt(6.5)
            weights = (.5 / groups_y.map(groups_y.value_counts(normalize=True))) if scheme == "I2" else None
            fit = Ridge(alpha=1000).fit(a, train.rating, sample_weight=weights)
            base = fit.predict(b)
            if design == "F2":
                reference = test[["event_id"]].merge(saved.query("scheme == @scheme"), on="event_id", validate="1:1")
                assert_scores(base, reference.prediction.to_numpy(), f"transfer Ridge {scheme}")
                coefficients.extend(dict(scheme=scheme, term=column, effect=coef)
                                    for column, coef in zip(columns, fit.coef_))

            def evaluator(shuffled):
                _, x, _ = transfer.features(train, shuffled, design)
                return np.abs(test.rating.to_numpy()-fit.predict(x)).mean()

            permute_blocks(test, groups, evaluator, rng, np.abs(test.rating.to_numpy()-base).mean(), True,
                           "transfer fit", f"{design} {scheme}", permutations)
    write(coefficients, "transfer_fit_ridge_terms.csv")
    write(permutations, "transfer_fit_permutations.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("squad-grid", "transfer-grid", "intervals", "attribution"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        if args.task == "squad-grid":
            extend_squad_grid(gap_frames())
        elif args.task == "transfer-grid":
            extend_transfer_grid(transfer_frames())
        elif args.task == "intervals":
            gap_intervals()
            transfer_intervals()
        else:
            squad_attribution(gap_frames())
            transfer_attribution(transfer_frames())

