"""Re-fit the approved turf podium head and verify all six historical folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.rolling_surfaces import flat_podium as study
from scripts.rolling_surfaces import flat_podium_score as score

from . import model as m

c = study.c
DEFAULT = study.AR / "turf-podium-release-20261221/fit"
TAG = "form_shared_12"


def evidence():
    root = study.OUT
    plan = c.sealed(c.read(root / "plan.json"), "plan_sha")
    proof = c.sealed(c.read(root / "turf.json"), "fit_sha")
    result = c.sealed(c.read(root / "scores.json"), "score_sha")
    quote = c.sealed(c.read(root / "prices.json"), "prices_sha")
    c.require(
        proof["fit_sha"]
        == "2ed0692c4624b87d2c04021df89e052ce10517cd6b9162289c9b1aed57ebf71c"
        and proof["plan"] == c.file_sha(root / "plan.json")
        and proof["predictions"] == c.file_sha(root / "turf.parquet")
        and proof["odds_invariant"]
        and study.FORM == m.FEATURES
        and study.PLAN == plan["plan"]
        and all(c.file_sha(p) == sha for p, sha in plan["code"].items())
        and all(c.file_sha(p) == sha for p, sha in plan["sources"].items())
        and ["turf", m.RECIPE] in result["eligible"]
        and result["code"] == c.file_sha(score.__file__)
        and result["csv"] == c.file_sha(score.DOC)
        and result["prices"] == c.file_sha(root / "prices.json")
        and any(
            p["surface"] == "turf" and p["file_sha"] == proof["predictions"]
            for p in quote["sources"]
        ),
        "TURF_PODIUM_EVIDENCE",
    )
    return proof, result["score_sha"]


def refit(train, offset, expected):
    spec = study.joint.h.spec(train, m.FEATURES)
    x = study.joint.n.matrix(train, spec)
    model = study.joint.Podium(train.race_id).fit(
        x,
        offset[train.index],
        train[study.EVENTS].to_numpy(float),
        study.joint.pool.BASIS["shared"][:, :3],
        0.12,
    )
    model["spec"] = spec
    c.require(
        spec == expected["spec"]
        and model["races"] == expected["races"]
        and model["penalty"] == expected["penalty"],
        "TURF_PODIUM_SCALER",
    )
    np.testing.assert_allclose(model["beta"], expected["beta"], rtol=0, atol=1e-10)
    return dict(recipe=m.RECIPE, weight=m.WEIGHT, model=model)


def verify(rows, golden, params):
    ids = study.K
    pd.testing.assert_frame_equal(
        rows[ids].reset_index(drop=True), golden[ids].reset_index(drop=True)
    )
    base = rows[study.BASE].to_numpy(float)
    np.testing.assert_array_equal(base, golden[study.BASE].to_numpy(float))
    frozen = golden[[TAG + "_" + e for e in study.EVENTS]].to_numpy(float)
    expected = base + m.WEIGHT * (frozen - base)
    cards = rows[ids + ["track_code"] + m.INPUTS]
    actual = m.correct(cards, base, params)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    small = cards.field_size.lt(8).to_numpy()
    np.testing.assert_array_equal(actual[small], base[small])
    # Verify the serving path with adversarial prices and non-turf cards.
    probe = cards.assign(odds10_win=999.9, win_odds=99.9, place_odds=1.1)
    np.testing.assert_array_equal(m.correct(probe, base, params), actual)
    for track in (2, 3):
        np.testing.assert_array_equal(
            m.correct(cards.assign(track_code=track), base, params), base
        )
    return dict(
        races=cards.race_id.nunique(),
        active=cards.loc[~small, "race_id"].nunique(),
        rows=len(cards),
        max_diff=float(np.max(np.abs(actual - expected))),
    )


@threadpool_limits.wrap(limits=1)
def train(folder=DEFAULT, anchor="2026-07-01"):
    proof, decision = evidence()
    stamps = pd.date_range("2024-01-01", "2026-07-01", freq="6MS")
    c.require(
        anchor == str(stamps[-1].date())
        and sorted(proof["folds"]) == [str(t.date()) for t in stamps],
        "TURF_PODIUM_REQUIRE_UPDATED_WALK_FORWARD",
    )
    z = study.panel("turf")
    golden = pd.read_parquet(study.OUT / "turf.parquet")
    active = z.loc[z.field_size.ge(8)].reset_index(drop=True)
    offset = np.empty((len(active), 3))
    for _, block in active.groupby(active.groupby("race_id").ngroup() // 300):
        offset[block.index] = study.joint.Podium(block.race_id).anchor(
            block[study.BASE].to_numpy(float)
        )
    checks = {}
    for day in stamps:
        key = str(day.date())
        start = str((day - pd.DateOffset(years=3)).date())
        cutoff = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        fold = proof["folds"][key]
        learn = active[active.race_date.between(start, cutoff)]
        test = z[z.race_date.between(key, end, inclusive="left")]
        ref = golden[golden.race_date.between(key, end, inclusive="left")]
        c.require(
            start <= learn.race_date.min() == fold["first"]
            and learn.race_date.max() == fold["last"] <= cutoff < key
            and learn.race_id.nunique() == fold["train_races"],
            "TURF_PODIUM_DATES",
        )
        params = refit(learn, offset, fold["fits"][TAG])
        check = verify(test, ref, params)
        checks[key] = dict(
            first=fold["first"],
            last=fold["last"],
            train_races=fold["train_races"],
            **check,
        )
        print(key, checks[key], flush=True)
    c.require(
        sum(v["rows"] for v in checks.values())
        == len(golden)
        == z.race_date.ge("2024").sum(),
        "TURF_PODIUM_COVERAGE",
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
