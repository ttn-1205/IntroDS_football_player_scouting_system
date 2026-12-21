"""Evaluate first-five-rated-appearance transfer targets on dated club spells."""

from collections import Counter, defaultdict
from datetime import date, timedelta
import gzip
import json
from statistics import mean

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             mean_absolute_error, precision_recall_fscore_support, roc_auc_score,
                             root_mean_squared_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_five_match_inputs import OUT
from run_new_database_models import average, coach_style, prior_metric_rate, STYLE_NUMERIC, write_json

START = date(2021, 7, 1)
END = date(2026, 7, 1)
VALIDATION = date(2024, 7, 1)
HOLDOUT = date(2025, 7, 1)
WINDOW = timedelta(days=180)
DAY = timedelta(days=1)
LABELS = {"good_vs_teammates": "teammate_average", "good_above_6_0": 6.0, "good_above_6_5": 6.5}
PLAYER = ("age", "prior_rating", "recent_rating", "prior_apps", "prior_minutes", "prior_starts",
          "prior_npxg", "prior_xa", "prior_interceptions")
CONTEXT = ("club_prior_rating", "club_prior_games", "club_points_per_game", "club_goal_difference",
           *STYLE_NUMERIC)
CATEGORIES = ("prior_role", "destination_league", "coach_formation")


def parse_day(value):
    if isinstance(value, dict):
        value = value.get("utcTime")
    try:
        return date.fromisoformat(value[:10]) if isinstance(value, str) else None
    except ValueError:
        return None


def read_gzip(name):
    with gzip.open(OUT / name, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def catalogued_matches(data):
    schedule = defaultdict(list)
    standings = defaultdict(list)
    playing = defaultdict(list)
    details = {}
    for fixture in data["fixture_index"].values():
        mid = fixture["match_id"]
        day = parse_day(fixture["utc_time"])
        home, away = map(int, (fixture["home_team_id"], fixture["away_team_id"]))
        goals = tuple(map(int, fixture["score"].split("-")))
        for club, differential in ((home, goals[0] - goals[1]), (away, goals[1] - goals[0])):
            schedule[club].append((day, mid, fixture["league"]))
            standings[club].append((day, 3 if differential > 0 else int(differential == 0), differential))
    for entries in (*schedule.values(), *standings.values()):
        entries.sort()
    for row in data["matches"]:
        for side in row["sides"]:
            team = {**side, "day": parse_day(row["kickoff"])}
            details[(side["club"], row["id"])] = team
            for player in side["players"]:
                playing[player["id"]].append({**player, "day": team["day"], "club": side["club"],
                                               "fixture": row["id"]})
    return schedule, standings, details, playing


def pre_arrival(player_history, club, day, schedule, standings, details, birth):
    long = [p for p in player_history if day - timedelta(days=365) <= p["day"] < day]
    recent = [p for p in long if p["day"] >= day - timedelta(days=90)]
    roles = Counter(p["role"] for p in long if p["starter"] and p["role"])
    role = min(roles, key=lambda name: (-roles[name], name), default="unknown")
    games = [details[(club, mid)] for when, mid, _ in schedule[club]
             if day - WINDOW <= when < day and (club, mid) in details]
    last = games[-10:]
    results = [(points, gd) for when, points, gd in standings[club] if day - WINDOW <= when < day][-10:]
    return {
        "age": (day - birth).days / 365.25 if birth and 14 <= (day - birth).days / 365.25 <= 50 else None,
        "prior_role": role, "prior_rating": average(p["rating"] for p in long),
        "recent_rating": average(p["rating"] for p in recent), "prior_apps": len(long),
        "prior_minutes": sum(p["minutes"] or 0 for p in long), "prior_starts": sum(p["starter"] for p in long),
        **{f"prior_{key}": prior_metric_rate(long, key) for key in ("npxg", "xa", "interceptions")},
        "club_prior_rating": average(p["rating"] for game in last for p in game["players"] if p["starter"]),
        "club_prior_games": len(last), "club_points_per_game": average(points for points, _ in results),
        "club_goal_difference": average(gd for _, gd in results),
        **coach_style(games, day),
    }


def build_cases(data, careers, *, count=5, horizon=WINDOW, catalogue=None, documented_return=None):
    if count not in (3, 5):
        raise ValueError("Expected three or five rated appearances")
    schedule, standings, details, playing = catalogue or catalogued_matches(data)
    audit = Counter()
    cases = []
    excluded = []

    def omit(reason, pid, club, day):
        audit[reason] += 1
        excluded.append({"player_id": pid, "destination_club": club, "arrival": day, "reason": reason})

    for pid_text, person in careers["players"].items():
        pid = int(pid_text)
        if person.get("conflicting_history"):
            omit("conflicting_archived_histories", pid, None, None)
            continue
        by_day = defaultdict(dict)
        for spell in person["spells"]:
            day = parse_day(spell.get("startDate"))
            if day is None or not spell.get("teamId"):
                by_day[None][None] = spell
            else:
                club = int(spell["teamId"])
                existing = by_day[day].get(club)
                if existing is None:
                    by_day[day][club] = spell
                elif existing.get("endDate") != spell.get("endDate") or existing.get("hasUncertainData") != spell.get("hasUncertainData"):
                    by_day[day][club] = {**spell, "hasUncertainData": True}
        if None in by_day:
            omit("imprecise_career_history", pid, None, None)
            continue
        days = sorted(by_day)
        previous = None
        seen = {}
        history = playing[pid]
        for j, day in enumerate(days):
            entries = by_day[day]
            if len(entries) != 1:
                for club in entries:
                    if START <= day < END and club in schedule:
                        omit("multiple_clubs_at_spell_start", pid, club, day)
                previous = None
                continue
            club, spell = next(iter(entries.items()))
            end = parse_day(spell.get("endDate"))
            next_day = days[j + 1] if j + 1 < len(days) else END
            if end is not None and end < day:
                omit("spell_end_before_start", pid, club, day)
                previous = None
                continue
            boundary = min(next_day, end + DAY) if end else next_day
            origin = previous
            earlier = seen.get(club)
            seen[club] = (day, boundary)
            previous = (club, spell)
            if not START <= day < END or club not in schedule or origin is None or origin[0] == club:
                continue
            audit["candidate_club_changes"] += 1
            if spell.get("hasUncertainData") or origin[1].get("hasUncertainData"):
                omit("uncertain_origin_or_destination", pid, club, day)
                continue
            maturity = day + horizon
            if maturity > END:
                omit(f"incomplete_{horizon.days}_day_followup", pid, club, day)
                continue
            away = None if earlier is None else len({
                p["fixture"] for p in history if earlier[1] <= p["day"] < day and p["club"] != club
            })
            if (away is not None and away < 3 and
                    not (documented_return and documented_return(pid, club, day, origin, away))):
                omit("return_fewer_than_three_verified_away_appearances", pid, club, day)
                if catalogue is not None:
                    excluded[-1].update(verified_away=away, origin=origin[0],
                                        reported_apps=origin[1].get("appearances"),
                                        origin_start=origin[1].get("startDate"))
                continue
            window = [(when, mid, league) for when, mid, league in schedule[club]
                      if day <= when < min(maturity, boundary)]
            if not window:
                omit("no_in_scope_destination_schedule", pid, club, day)
                continue
            observed = {p["fixture"]: p for p in history if p["club"] == club}
            five = []
            ambiguous = False
            for when, mid, league in window:
                match = details.get((club, mid))
                if match is None or len({p["id"] for p in match["players"] if p["starter"]}) != 11:
                    ambiguous = True
                    break
                p = observed.get(mid)
                if p is None or p["rating"] is None:
                    continue
                peers = [player["rating"] for player in match["players"]
                         if player["id"] != pid and player["rating"] is not None]
                if not peers:
                    ambiguous = True
                    break
                five.append((when, mid, league, p["rating"], mean(peers), p["starter"]))
                if len(five) == count:
                    break
            if ambiguous or len(five) < count:
                ordinal, number = ("fifth", "five") if count == 5 else ("third", "three")
                omit(f"unresolved_fixture_before_{ordinal}" if ambiguous else f"fewer_than_{number}_rated_appearances",
                     pid, club, day)
                continue
            rating = mean(row[3] for row in five)
            peers = mean(row[4] for row in five)
            split = ("train" if maturity <= VALIDATION else "purged") if day < VALIDATION else (
                ("validation" if maturity <= HOLDOUT else "purged") if day < HOLDOUT else "holdout"
            )
            cases.append({
                "event_id": f"{pid}/{club}/{day}", "player_id": pid, "player": person["name"],
                "origin_club": origin[0], "destination_club": club, "destination_league": window[0][2],
                "arrival": day, "maturity": maturity, "split": split, "return_away_apps": away,
                "fifth_match": five[-1][0], "match_ids": ",".join(str(row[1]) for row in five),
                "starts_out_of_five": sum(row[5] for row in five), "rating": rating, "teammate_average": peers,
                "good_vs_teammates": int(round(rating - peers, 12) > 0),
                "good_above_6_0": int(round(rating, 12) > 6.0), "good_above_6_5": int(round(rating, 12) > 6.5),
                **pre_arrival(history, club, day, schedule, standings, details, parse_day(person["birth_date"])),
            })
    frame = pd.DataFrame(cases)
    assert frame.event_id.is_unique
    assert (frame.fifth_match < frame.maturity).all()
    assert frame.loc[frame.split.eq("train"), "maturity"].le(VALIDATION).all()
    assert frame.loc[frame.split.eq("validation"), "maturity"].le(HOLDOUT).all()
    if count == 3:
        frame.rename(columns={"fifth_match": "third_match", "starts_out_of_five": "starts_out_of_three"}, inplace=True)
    return frame, pd.DataFrame(excluded), audit


def model_pipeline(model, features, categoricals, *, scale=False, train):
    features = [name for name in features if train[name].notna().any()]
    categoricals = [name for name in categoricals if train[name].notna().any()]
    numeric = (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
               if scale else "passthrough")
    return make_pipeline(ColumnTransformer([
        ("numeric", numeric, features),
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categoricals),
    ]), model)


def binary_metrics(y, scores, threshold):
    pred = scores > threshold
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision_good": float(p[1]), "recall_good": float(r[1]), "f1_good": float(f[1]),
            "recall_bad": float(r[0]), "macro_f1": float(f.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "ap_good": float(average_precision_score(y, scores)),
            "roc_auc": float(roc_auc_score(y, scores)), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def validation_threshold(y, scores):
    cutoffs = np.unique(np.r_[np.nextafter(scores.min(), -np.inf), scores, .5])
    actual = np.asarray(y, dtype=bool)
    positive = scores[:, None] > cutoffs
    tp = (positive & actual[:, None]).sum(axis=0)
    tn = (~positive & ~actual[:, None]).sum(axis=0)
    wrong = len(actual) - tp - tn
    good_f1 = np.divide(2 * tp, 2 * tp + wrong, out=np.zeros(len(cutoffs)), where=2 * tp + wrong > 0)
    bad_f1 = np.divide(2 * tn, 2 * tn + wrong, out=np.zeros(len(cutoffs)), where=2 * tn + wrong > 0)
    macro = (good_f1 + bad_f1) / 2
    tied = cutoffs[np.isclose(macro, macro.max(), rtol=0, atol=1e-12)]
    return float(min(tied, key=lambda cut: (abs(cut - .5), -cut)))


def run_models(frame, gap):
    frame = frame.loc[frame.return_away_apps.isna() | frame.return_away_apps.ge(gap)].copy()
    frame[list(CATEGORIES)] = frame[list(CATEGORIES)].astype(object).where(frame[list(CATEGORIES)].notna(), np.nan)
    train, validation, test = [frame.loc[frame.split.eq(split)] for split in ("train", "validation", "holdout")]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One chronological fold is empty")
    pred = test[["event_id", "arrival", "rating", "teammate_average", *LABELS]].copy()
    regression = {}
    saved_models = {}
    for name, features, categories in (("player_only", PLAYER, ["prior_role"]),
                                        ("player_plus_club", PLAYER + CONTEXT, CATEGORIES)):
        reg = model_pipeline(HistGradientBoostingRegressor(
            max_iter=60, max_depth=2, min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=42,
        ), features, categories, train=train).fit(train, train.rating)
        score = reg.predict(test)
        saved_models[f"rating_{name}"] = reg
        pred[f"rating_{name}"] = score
        regression[name] = {"mae": mean_absolute_error(test.rating, score), "rmse": root_mean_squared_error(test.rating, score)}
    baseline_rating = np.full(len(test), train.rating.mean())
    regression["train_mean"] = {"mae": mean_absolute_error(test.rating, baseline_rating),
                                "rmse": root_mean_squared_error(test.rating, baseline_rating)}
    binary = {}
    for target, benchmark in LABELS.items():
        support = {name: {"rows": len(fold), "good": int(fold[target].sum())}
                   for name, fold in (("train", train), ("validation", validation), ("holdout", test))}
        if train[target].nunique() < 2 or test[target].nunique() < 2:
            binary[target] = {"counts": support, "blocked": "train or holdout has only one class"}
            continue
        guesses = {"training_prevalence": np.full(len(test), train[target].mean())}
        selected = {}
        for name, features, categories, model, scale in (
            ("logistic_player", PLAYER, ["prior_role"], LogisticRegression(C=.3, max_iter=2000), True),
            ("logistic_player_club", PLAYER + CONTEXT, CATEGORIES, LogisticRegression(C=.3, max_iter=2000), True),
            ("histogram_player_club", PLAYER + CONTEXT, CATEGORIES, HistGradientBoostingClassifier(
                max_iter=60, max_depth=2, min_samples_leaf=20, l2_regularization=1, early_stopping=False,
                random_state=42), False),
        ):
            est = model_pipeline(model, features, categories, scale=scale, train=train).fit(train, train[target])
            guesses[name] = est.predict_proba(test)[:, 1]
            val_scores = est.predict_proba(validation)[:, 1]
            threshold = validation_threshold(validation[target], val_scores)
            selected[name] = {"threshold": threshold, **binary_metrics(test[target], guesses[name], threshold)}
            saved_models[f"{target}_{name}"] = {"model": est, "validation_threshold": threshold}
        scores = {}
        for name, score in guesses.items():
            pred[f"{target}_{name}"] = score
            scores[name] = binary_metrics(test[target], score, .5)
        if isinstance(benchmark, float):
            scores["thresholded_rating_model"] = binary_metrics(test[target], pred.rating_player_plus_club, benchmark)
        binary[target] = {"counts": support, "models": scores, "validation_threshold_models": selected}
    suffix = f"return_gap_{gap}"
    frame.to_csv(OUT / f"cases_{suffix}.csv", index=False)
    pred.to_csv(OUT / f"holdout_predictions_{suffix}.csv", index=False)
    if gap == 5:
        joblib.dump(saved_models, OUT / "models_return_gap_5.joblib", compress=3)
    return {"split_sizes": {str(k): int(v) for k, v in frame.split.value_counts().items()},
            "return_cases": int(frame.return_away_apps.notna().sum()),
            "median_days_to_fifth": float((frame.fifth_match - frame.arrival).map(lambda td: td.days).median()),
            "regression": regression, "binary": binary}


def main():
    data = read_gzip("match_observations.json.gz")
    careers = read_gzip("career_spells.json.gz")
    frame, excluded, audit = build_cases(data, careers)
    excluded.to_csv(OUT / "excluded_cases.csv", index=False)
    summary = {"fixture_count": len(data["matches"]), "missing_fixture_ids": data["missing_fixture_ids"],
               "audit": dict(audit), "cases_minimum_three_away": len(frame),
               "at_least_one_substitute_appearance": int(frame.starts_out_of_five.lt(5).sum())}
    write_json(OUT / "label_audit.json", summary)
    print(summary, flush=True)
    summary["return_gap_five"] = run_models(frame, 5)
    summary["return_gap_three"] = run_models(frame, 3)
    write_json(OUT / "metrics.json", summary)
    print({key: summary[key]["split_sizes"] for key in ("return_gap_five", "return_gap_three")}, flush=True)


if __name__ == "__main__":
    main()
