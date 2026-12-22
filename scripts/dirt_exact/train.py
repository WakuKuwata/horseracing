"""Assemble the validated heads and check end-to-end parity on six half-years."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.rolling_surfaces import dirt_direct as direct, dirt_stability as stability
from . import model as m, features

c = direct.c
DEFAULT = direct.OUT.parent / "dirt-exact-release-20261222/fit"
K = m.KEYS


def evidence():
    scores = c.sealed(c.read(stability.OUT / "scores.json"), "score_sha")
    audit = c.sealed(c.read(stability.OUT / "audit.json"), "audit_sha")
    proof = c.sealed(c.read(direct.OUT / "fits.json"), "fit_sha")
    stage = c.sealed(c.read(direct.OUT / "stage.json"), "stage_sha")
    recipe = c.sealed(c.read(direct.prior.OUT / "fits.json"), "fit_sha")
    c.require(
        scores["score_sha"]
        == "4d9e8ffc92f203563d13e2f0bcb7982548e453e5089f1ad68fbf2d3a8229eecb"
        and scores["eligible"] == audit["decision"]["eligible"] == [m.RECIPE]
        and audit["scores"] == scores["score_sha"]
        and scores["inputs"]["direct"]
        == proof["sha"]
        == c.file_sha(direct.OUT / "predictions.parquet")
        and proof["fit_sha"]
        == "28c8e745793ad43765757cb6191aa9da28a3670cd58f470f0561cb22050f901f"
        and proof["stage"] == c.file_sha(direct.OUT / "stage.json")
        and stage["plan"] == c.file_sha(direct.OUT / "plan.json")
        and stage["features"] == m.NUMERIC + m.CATEGORICAL
        and recipe["fit_sha"] == c.read(direct.OUT / "plan.json")["prior"]
        and recipe["sha"] == c.file_sha(direct.prior.OUT / "predictions.parquet")
        and proof["odds_invariant"]
        and stage["odds_invariant"]
        and recipe["odds_invariant"]
        and proof["baseline_parity"],
        "DIRT_EXACT_EVIDENCE",
    )
    return scores, stage, recipe


def assemble(key, stage, fold):
    root = {}
    for rank in ("2", "3"):
        head = stage["heads"][rank]
        path = direct.OUT / f"{key}-p{rank}.txt"
        meta = path.with_suffix(".json")
        c.require(
            head["model"] == c.file_sha(path) and head["spec"] == c.file_sha(meta),
            "DIRT_EXACT_TREE_HASH",
        )
        root[rank] = dict(trees=path.read_text(), spec=c.read(meta))
    return dict(
        recipe=m.RECIPE,
        weight=m.WEIGHT,
        model={"2": fold["second"], "3": fold["outside"]},
        root=root,
    )


def panel():
    prior = direct.prior
    extra = [x for x in m.EXTRA if x not in m.NUMERIC]
    root_columns = K + m.NUMERIC + m.CATEGORICAL
    frames = []
    for path, start, end in [
        (direct.root.out / "projected.parquet", "2024", "2026"),
        (direct.root.OUT / "test.parquet", "2026", "2027"),
    ]:
        frames.append(
            pd.read_parquet(
                path,
                columns=root_columns,
                filters=[
                    ("race_date", ">=", start),
                    ("race_date", "<", end),
                    ("track_code", "=", 2),
                ],
            )
        )
    source = pd.concat(frames, ignore_index=True)
    ref = pd.read_parquet(
        prior.OUT / "predictions.parquet",
        columns=K + extra + prior.old.V30 + prior.old.V32,
    )
    gold = pd.read_parquet(
        direct.OUT / "predictions.parquet", columns=K + direct.cols(m.RECIPE)
    )
    z = ref.merge(source, on=K, validate="one_to_one").merge(
        gold, on=K, validate="one_to_one"
    )
    c.require(
        len(z) == len(gold) == len(ref) == 62636 and z[K].equals(ref[K]),
        "DIRT_EXACT_COVERAGE",
    )
    return z


def verify(z, fit):
    cards = z[K + m.INPUTS]
    p = z[direct.prior.old.V30].to_numpy(float)
    q = z[direct.prior.old.V32].to_numpy(float)
    y = z[direct.cols(m.RECIPE)].to_numpy(float)
    result = m.correct(cards, p, q, fit)
    np.testing.assert_allclose(result, y, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result[:, 0], q[:, 0])
    for value in [1.1, 999.9]:
        perturbed = cards.assign(
            **{
                k: value
                for k in set(direct.root.f.parent.ODDS_PROBES)
                | {"odds10_place", "win_odds", "place_odds"}
            }
        )
        np.testing.assert_array_equal(result, m.correct(perturbed, p, q, fit))
    small = cards.field_size.lt(8)
    np.testing.assert_array_equal(result[small], q[small])
    for track in [1, 3]:
        np.testing.assert_array_equal(
            m.correct(cards.assign(track_code=track), p, q, fit), q
        )
    return dict(
        rows=len(z),
        races=z.race_id.nunique(),
        active=z[~small].race_id.nunique(),
        max_diff=float(abs(result - y).max()),
    )


@threadpool_limits.wrap(limits=1)
def train(folder=DEFAULT, anchor="2026-07-01"):
    scores, stage, recipe = evidence()
    z = panel()
    checks = {}
    stamps = pd.date_range("2024-01-01", "2026-07-01", freq="6MS")
    c.require(
        anchor == str(stamps[-1].date())
        and sorted(stage["folds"]) == [str(d.date()) for d in stamps],
        "DIRT_EXACT_NEED_NEW_FOLDS",
    )
    for day in stamps:
        key = str(day.date())
        start = str((day - pd.DateOffset(years=3)).date())
        cutoff = str((day - pd.Timedelta(days=8)).date())
        end = str((day + pd.DateOffset(months=6)).date())
        raw = stage["folds"][key]
        fold = recipe["folds"][key]
        c.require(
            raw["bounds"]["results_through"] == cutoff
            and raw["bounds"]["next_anchor"] == end
            and raw["last"] <= cutoff < key <= raw["evaluation"]
            and start <= fold["first"] <= fold["last"] <= cutoff,
            "DIRT_EXACT_TRAIN_BOUNDARY",
        )
        params = assemble(key, raw, fold)
        test = z[z.race_date.between(key, end, inclusive="left")]
        counts = verify(test, params)
        c.require(
            counts["races"] == raw["races"] == fold["test"], "DIRT_EXACT_TEST_COUNT"
        )
        checks[key] = dict(
            first=fold["first"], last=fold["last"], train_races=fold["races"], **counts
        )
        print(key, counts, flush=True)
    fit = c.seal(
        dict(
            **params,
            anchor=anchor,
            valid_until=end,
            train_from=start,
            cutoff=cutoff,
            checks=checks,
            root_training=raw,
            target_market_prices_used=False,
            odds_invariant=True,
            trainer_sha=c.file_sha(__file__),
            model_sha=c.file_sha(m.__file__),
            features_sha=c.file_sha(features.__file__),
            evidence_sha=scores["score_sha"],
            study_sha=stage["stage_sha"],
            third30_sha=recipe["fit_sha"],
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
