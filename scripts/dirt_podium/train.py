"""Retrain the frozen multi-rank dirt head and replay all serving predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.rolling_surfaces import dirt_podium as study
from scripts.rolling_surfaces import dirt_podium_score as score

from . import model as m

c = study.c
DEFAULT = study.old.AR / "dirt-podium-release-20261221/fit"


def evidence():
    root = study.OUT
    plan = c.sealed(c.read(root / "plan.json"), "plan_sha")
    proof = c.sealed(c.read(root / "fit.json"), "fit_sha")
    result = c.sealed(c.read(root / "scores.json"), "score_sha")
    parent = c.sealed(c.read(study.old.OUT / "dirt.json"), "fit_sha")
    archive = c.sealed(c.read(study.old.OUT / "plan.json"), "plan_sha")
    c.require(
        proof["fit_sha"]
        == "40511143ca9b6d1ac6f6c5c8e48598db59a01682b59cb1923e342d854b19f77a"
        and proof["plan"] == c.file_sha(root / "plan.json")
        and proof["predictions"] == c.file_sha(root / "predictions.npz")
        and proof["odds_invariant"]
        and proof["lock_replay_exact"]
        and plan["source"] == parent["fit_sha"]
        and plan["plan"] == study.PLAN
        and study.old.FORM == m.FEATURES
        and all(c.file_sha(p) == sha for p, sha in plan["code"].items())
        and parent["predictions"] == c.file_sha(study.old.OUT / "dirt.parquet")
        and parent["plan"] == c.file_sha(study.old.OUT / "plan.json")
        and all(c.file_sha(p) == sha for p, sha in archive["sources"].items())
        and result["score_sha"]
        == "7ac52b5876198d99f44fdfcdfac3862e936bb56740433b9175bdf797ffdcdcdf"
        and result["passing_negative"][0] == result["passed"][0] == m.RECIPE
        and result["fit"] == c.file_sha(root / "fit.json")
        and result["code"] == c.file_sha(score.__file__)
        and result["csv"] == c.file_sha(score.DOC)
        and result["prices"] == c.file_sha(study.old.OUT / "prices.json"),
        "DIRT_PODIUM_EVIDENCE",
    )
    return proof, result["score_sha"], parent


def verify(cards, base, expected, params):
    pred = m.correct(cards, base, params)
    np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-10)
    small = cards.field_size.lt(8).to_numpy(bool)
    np.testing.assert_array_equal(pred[small], base[small])
    np.testing.assert_array_equal(
        m.correct(study.probe(cards, 999.9), base, params), pred
    )
    for track in (1, 3):
        np.testing.assert_array_equal(
            m.correct(cards.assign(track_code=track), base, params), base
        )
    sums = pd.DataFrame(pred).groupby(cards.race_id.to_numpy()).sum()
    prior = pd.DataFrame(base).groupby(cards.race_id.to_numpy()).sum()
    np.testing.assert_allclose(sums.to_numpy(), prior.to_numpy(), rtol=0, atol=1e-10)
    return dict(
        races=cards.race_id.nunique(),
        active=cards.loc[~small, "race_id"].nunique(),
        rows=len(cards),
        max_diff=float(np.max(np.abs(pred - expected))),
    )


@threadpool_limits.wrap(limits=1)
def train(folder=DEFAULT, anchor="2026-07-01"):
    proof, decision, parent = evidence()
    stamps = pd.date_range("2024-01-01", "2026-07-01", freq="6MS")
    c.require(
        anchor == str(stamps[-1].date())
        and sorted(proof["folds"]) == [str(t.date()) for t in stamps],
        "DIRT_PODIUM_REQUIRE_UPDATED_WALK_FORWARD",
    )
    # Recompute all six upstream joint fits from archived production CDFs.
    source, folds = study.refit(parent)
    rows = study.old.panel("dirt")
    rows = rows[rows.race_date.ge("2024")].reset_index(drop=True)
    cols = study.K + study.BASE + study.EVENTS
    pd.testing.assert_frame_equal(source[cols], rows[cols], check_exact=True)
    with np.load(study.OUT / "predictions.npz") as data:
        golden = data[m.RECIPE]
    checks = {}
    for day in stamps:
        key = str(day.date())
        start = str((day - pd.DateOffset(years=3)).date())
        cutoff = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        fold = folds[key]
        expected = proof["folds"][key]
        head = fold["model"]
        c.require(
            start <= fold["first"] == expected["first"]
            and fold["last"] == expected["last"] <= cutoff < key
            and head["spec"] == expected["model"]["spec"]
            and head["races"] == expected["model"]["races"],
            "DIRT_PODIUM_FOLD",
        )
        np.testing.assert_allclose(
            head["beta"], expected["model"]["beta"], rtol=0, atol=1e-12
        )
        params = dict(recipe=m.RECIPE, weight=m.WEIGHT, model=head)
        test = rows[rows.race_date.between(key, end, inclusive="left")]
        check = verify(
            test[study.K + ["track_code"] + m.INPUTS],
            test[study.BASE].to_numpy(float),
            golden[test.index],
            params,
        )
        c.require(check["active"] == expected["races"], "DIRT_PODIUM_ACTIVE")
        checks[key] = dict(
            first=fold["first"], last=fold["last"], train_races=head["races"], **check
        )
        print(key, checks[key], flush=True)
    c.require(
        sum(v["rows"] for v in checks.values()) == len(golden) == len(rows),
        "DIRT_PODIUM_COVERAGE",
    )
    fit = c.seal(
        dict(
            **params,
            anchor=anchor,
            valid_until=end,
            train_from=start,
            cutoff=cutoff,
            checks=checks,
            target_market_prices_used=False,
            odds_invariant=True,
            trainer_sha=c.file_sha(__file__),
            model_sha=c.file_sha(m.__file__),
            turf_model_sha=c.file_sha(m.turf.__file__),
            evidence_sha=decision,
            study_sha=proof["fit_sha"],
        ),
        "fit_sha",
    )
    c.write(folder / "fit.json", fit, immutable=True)
    return fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--anchor", default="2026-07-01")
    args = parser.parse_args()
    train(args.folder, args.anchor)
