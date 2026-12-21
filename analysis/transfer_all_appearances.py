"""Matched F2 sensitivity using all observable rated destination appearances."""
from pathlib import Path
from statistics import mean
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "code"))

from pipeline_paths import RUNS, TRANSFER_RUN

from run_five_match_transfer import DAY, END, WINDOW, catalogued_matches, parse_day, read_gzip
from transfer_iteration_models import features, predict, score, split

OUT = RUNS / "transfer_all_appearances"
FINAL = TRANSFER_RUN / "final_f2"
SETTINGS = [("Mean-0", "reference"), ("Forest-6", "I1"), ("Ridge-5", "I2"),
            ("Boost-6", "I1"), ("Tree-6", "I2"), ("Boost-1", "I1"), ("Boost-1", "I2")]


def outcomes(cohort):
    schedule, _, details, playing = catalogued_matches(read_gzip("match_observations.json.gz"))
    careers = read_gzip("career_spells.json.gz")["players"]
    result = []
    for move in cohort.itertuples(index=False):
        start = parse_day(move.arrival)
        assert parse_day(move.maturity) == start + WINDOW
        spells = careers[str(move.player_id)]["spells"]
        matching = [spell for spell in spells if parse_day(spell.get("startDate")) == start
                    and int(spell.get("teamId") or 0) == move.destination_club]
        assert matching
        ends = {parse_day(spell.get("endDate")) for spell in matching}
        assert len(ends) == 1
        end = next(iter(ends))
        next_start = min((day for spell in spells
                          if (day := parse_day(spell.get("startDate"))) and day > start), default=END)
        stop = min(start + WINDOW, next_start, end + DAY if end else END)
        observed = {p["fixture"]: p for p in playing[move.player_id] if p["club"] == move.destination_club}
        ratings, fixture_ids = [], []
        unresolved = []
        for when, fixture, _ in schedule[move.destination_club]:
            if not start <= when < stop:
                continue
            side = details.get((move.destination_club, fixture))
            if side is None or len({p["id"] for p in side["players"] if p["starter"]}) != 11:
                unresolved.append(fixture)
                continue
            player = observed.get(fixture)
            if player is None or player["rating"] is None:
                continue
            if not any(p["id"] != move.player_id and p["rating"] is not None for p in side["players"]):
                unresolved.append(fixture)
                continue
            ratings.append(player["rating"])
            fixture_ids.append(fixture)
        assert ",".join(map(str, fixture_ids[:5])) == move.match_ids, move.event_id
        assert np.isclose(mean(ratings[:5]), move.rating, rtol=0, atol=1e-12), move.event_id
        result.append(dict(event_id=move.event_id, window_end_exclusive=stop, rated_appearances=len(ratings),
                           rating_all=mean(ratings), all_match_ids=",".join(map(str,fixture_ids)),
                           unresolved_fixtures=",".join(map(str, unresolved)), unresolved_count=len(unresolved)))
    return pd.DataFrame(result)


def main():
    cohort = pd.read_csv(TRANSFER_RUN / "iteration_2/fallback.csv").query("not extra").copy()
    cohort = cohort.merge(outcomes(cohort), on="event_id", validate="one_to_one")
    cohort["rating_first5"] = cohort.rating
    cohort["rating"] = cohort.rating_all
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"method.json").write_text(json.dumps(dict(
        target="Equal average of every observed, eligible destination league rating inside the original 180-day spell window.",
        cohort="Frozen R1/H2, still requiring five eligible ratings under the original T1 availability rules.",
        coverage="New target skips unresolved fixtures after the fifth rating. The matched complete-window subset is also reported.",
        settings="Frozen F2 validation leaders, training-mean baseline, and both schemes for the predeclared five-leaf boosting anchor. No grid retuning.",
        cutoff=6.5),indent=2),encoding="utf-8")
    cohort[["event_id","player","arrival","maturity","season","rating_first5","rating_all",
            "rated_appearances","match_ids","all_match_ids","window_end_exclusive",
            "unresolved_fixtures","unresolved_count"]].to_csv(OUT/"outcomes.csv",index=False)

    frozen = pd.read_csv(FINAL/"predictions.csv").query("design == 'F2'")
    configs = pd.read_csv(FINAL/"test.csv").set_index(["id","scheme"])
    metrics, predictions, summaries = [], [], []
    for stage in ("validation", "test"):
        train, test = split(cohort,3,stage)
        mat = features(train,test,"F2")
        groups = {"matched": np.ones(len(test), dtype=bool),
                  "fully_verified_window": test.unresolved_count.eq(0).to_numpy()}
        for population, mask in groups.items():
            block=test.iloc[np.flatnonzero(mask)]
            old=block.rating_first5.gt(6.5)
            new=block.rating.gt(6.5)
            summaries.append(dict(stage=stage, population=population, train=len(train), n=len(block),
                median_apps=block.rated_appearances.median(), mean_apps=block.rated_appearances.mean(),
                max_apps=block.rated_appearances.max(), exactly_five=block.rated_appearances.eq(5).sum(),
                incomplete=block.unresolved_count.gt(0).sum(), first5_mean=block.rating_first5.mean(),
                all_mean=block.rating.mean(), first5_sd=block.rating_first5.std(ddof=0), all_sd=block.rating.std(ddof=0),
                first5_pass=old.sum(), all_pass=new.sum(), pass_to_fail=(old & ~new).sum(), fail_to_pass=(~old & new).sum(),
                mean_absolute_target_change=(block.rating_first5-block.rating).abs().mean()))
        for key, scheme in SETTINGS:
            config=configs.loc[(key,scheme)]
            baseline=frozen[(frozen.stage==stage)&(frozen.id==key)&(frozen.scheme==scheme)].set_index("event_id")
            assert len(baseline)==len(test)
            baseline=baseline.loc[test.event_id]
            np.testing.assert_allclose(baseline.rating,test.rating_first5,rtol=0,atol=1e-12)
            fresh=predict(config.family,json.loads(config.parameters),train,test,mat,scheme=="I2")
            reference=baseline.prediction.to_numpy()
            predictions.append(test[["event_id","player","rated_appearances","rating_first5","rating_all",
                                      "unresolved_count"]].assign(stage=stage,id=key,scheme=scheme,
                                      prediction_first5=reference,prediction_all=fresh))
            for population,mask in groups.items():
                for target,actual,pred in [("first5",test.rating_first5,reference),
                                           ("all",test.rating_all,fresh)]:
                    metrics.append(dict(stage=stage,population=population,id=key,scheme=scheme,
                                        target=target,**score(actual.to_numpy()[mask],pred[mask])))
    pd.concat(predictions,ignore_index=True).to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"cohort_summary.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"metrics.csv",index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(metrics).query("stage == 'test' and population == 'matched'")[
          ["id","scheme","target","n","mae","macro_f1","balanced","auc","tn","fp","fn","tp"]].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

