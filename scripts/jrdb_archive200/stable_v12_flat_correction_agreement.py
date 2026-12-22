"""Test whether fixed JRDB corrections improve predictions when they agree."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v12_flat_surface_pooling as pooling
from . import stable_v12_runner_reliability as reliability

p, c, scores = pooling.p, pooling.c, pooling.scores
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SURFACES = pooling.SURFACES
DIRS = {
    "pooling": p.ROOT / "stable-v12-flat-surface-pooling-20261202-v1",
    "reliability": p.ROOT / "stable-v12-runner-reliability-20261202-v1",
}
POOLED = {"turf": "44197631", "dirt": "1dd9a764"}
FAMILIES = ("arithmetic", "geometric", "discount_disagreement", "drop_disagreement")


def _mass(probability):
    return np.diff(
        np.column_stack(
            [np.zeros(len(probability)), probability, np.ones(len(probability))]
        ),
        axis=1,
    )


def _residual_shift(panel, forecast):
    return np.log(np.maximum(_mass(forecast), 1e-14)) - np.log(
        np.maximum(panel.mass, 1e-14)
    )


def _predict(panel, first, second, recipes):
    delta_first, delta_second = (_residual_shift(panel, q) for q in (first, second))
    agrees = delta_first * delta_second >= 0
    cache = {}
    for key, row in recipes.items():
        method, weight, share = (row[k] for k in ("family", "weight", "share"))
        combination = method, weight
        if combination not in cache:
            if method == "arithmetic":
                cache[combination] = weight * first + (1.0 - weight) * second
            else:
                shift = weight * delta_first + (1.0 - weight) * delta_second
                dissension = {
                    "geometric": 1.0,
                    "discount_disagreement": 0.5,
                    "drop_disagreement": 0.0,
                }
                factor = dissension[method]
                cache[combination] = panel._balanced(
                    shift * np.where(agrees, 1.0, factor)
                )
        probability = panel.p + share * (cache[combination] - panel.p)
        panel.check(probability)
        yield key, probability


def _source(label, surface, pins):
    folder = DIRS[label]
    audit = pooling.base.audit
    report = audit._sealed(folder / "report.json", "report_sha", pins)
    choice = audit._sealed(folder / f"{surface}-selection.json", "selection_sha", pins)
    result = report["results"][surface]
    c.require(
        choice["selection_sha"] == result["selection_sha"]
        and report["same_day_odds_used"] is False,
        "FLAT_AGREEMENT_SOURCE_SELECTION",
    )
    vector_sha = result.get("morning_vectors_sha", result.get("morning_prediction_sha"))
    vectors = audit._table(
        folder / f"{surface}-morning-vectors.parquet", vector_sha, pins
    )
    return report, choice, result, vectors


def _verify(panel, values, expected, later):
    row = expected.loc[expected.candidate.eq(later)]
    np.testing.assert_array_equal(
        row[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object)
    )
    prefix = "base" if "base_win_probability" in row else "v12"
    np.testing.assert_array_equal(pooling.base._p(row, prefix), panel.p)
    np.testing.assert_allclose(
        pooling.base._p(row, "candidate"), values, atol=1e-12, rtol=0
    )


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, pooling.__file__, reliability.__file__)
    }
    active, periods = reliability._inputs(pins)
    archive, saved = pooling._sources(pins)
    flat = {
        surface: {name: parts[0] for name, parts in by_year.items()}
        for surface, by_year in periods.items()
    }
    all_24 = pooling._combined(flat, "2024")
    learn = pooling._cut(all_24, all_24.days < pooling.CUTOFF)
    design, track, trip = pooling._features(learn, archive)
    ratio = {code: float(np.mean(track == code)) for code in p.SURFACES.values()}
    matches = pooling.base.audit._sealed(
        p.ROOT / "stable-morning-matched-diagnostics-20261202-v2/report.json",
        "report_sha",
        pins,
    )
    location = (
        p.ROOT / "stable-morning-matched-diagnostics-20261202-v2/matched-fields.parquet"
    )
    match_table = pooling.base.audit._table(location, matches["match_pairs_sha"], pins)
    match_table = match_table.loc[match_table.stage.eq("input_coverage")]
    candidate_book = {}
    inputs = {}
    results = {}
    rules = {
        c.digest(row): row
        for row in (
            dict(family=family, weight=weight, share=share)
            for family, weight, share in product(
                FAMILIES, (0.25, 0.5, 0.75), (0.5, 1.0)
            )
        )
    }
    for surface in SURFACES:
        report, choice, menu, vectors_pool = _source("pooling", surface, pins)
        rel_report, rel_choice, rel_menu, vectors_rel = _source(
            "reliability", surface, pins
        )
        c.require(
            report["v12_release_sha"]
            == rel_report["release_sha"]
            == active["release_sha"],
            "FLAT_AGREEMENT_ACTIVE_RELEASE",
        )
        (pool_key,) = (key for key in menu["fixed"] if key.startswith(POOLED[surface]))
        (rel_key,) = (
            key
            for key, row in rel_menu["fixed"].items()
            if row["trust"] == "runner_support"
        )
        pool_rule = choice["fixed"][pool_key]
        rel_rule = rel_menu["fixed"][rel_key]
        assert choice["fitting_surface_share"] == {
            str(code): v for code, v in ratio.items()
        }
        family, model, penalty = (
            pool_rule[key] for key in ("family", "model", "penalty")
        )
        pool_coef = pooling.residual._fit(
            learn,
            pooling._model_matrix(design[family], track, trip, model, ratio),
            penalty,
        )
        rel_coefficients = {
            key: np.asarray(value) for key, value in rel_choice["coefficients"].items()
        }
        candidate_book[surface] = {"pooling": pool_key, "runner_reliability": rel_key}
        cards = {}
        for name, period in periods[surface].items():
            pane = period[0]
            form = pooling._features(pane, saved if name == "morning" else archive)
            _, first = next(
                pooling._forecast(
                    pane,
                    form,
                    {pool_key: pool_rule},
                    {(family, model, penalty): pool_coef},
                    ratio,
                )
            )
            _, second = next(
                reliability._forecasts(period, rel_coefficients, {rel_key: rel_rule})
            )
            if name == "morning":
                _verify(pane, first, vectors_pool, pool_key)
                _verify(pane, second, vectors_rel, rel_key)
            cards[name] = pane, first, second, period[-1]
        inputs[surface] = cards
    protocol = c.seal(
        {
            "v12_release_sha": active["release_sha"],
            "source_sha": pins,
            "rules": rules,
            "comparison_candidates": candidate_book,
            "selection": "2024-H2 only; fixed 2024-H1 upstream coefficients",
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", protocol)
    for surface, cards in inputs.items():
        pane, first, second, _ = cards["2024"]
        dev = pane.days >= pooling.CUTOFF
        board = {
            k: scores._score(pane, v, dev)
            for k, v in _predict(pane, first, second, rules)
        }
        locked = {
            min(
                (key for key, row in rules.items() if row["family"] == family),
                key=lambda key: (board[key]["worst_relative"], key),
            )
            for family in FAMILIES
        }
        selected = {key: rules[key] for key in sorted(locked)}
        choice = c.seal(
            {
                "registration_sha": protocol["registration_sha"],
                "fixed": selected,
                "development": board,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", choice)
        outcomes, saved_vectors = {}, []
        for span in ("2025", "2026", "morning"):
            pane, first, second, extra = cards[span]
            flags = {span: np.ones(len(pane.sizes), bool)}
            if span == "morning":
                flags.update({"morning_original": ~extra, "morning_additional": extra})
            else:
                target = match_table.loc[
                    match_table.surface.eq(surface)
                    & match_table.historical_date.str.startswith(span)
                ]
                mask = (
                    pane.rows.race_id.iloc[pane.starts]
                    .isin(target.historical_race_id)
                    .to_numpy(bool)
                )
                assert mask.sum() == target.historical_race_id.nunique()
                flags[f"{span}_matched"] = mask
            for key, val in (
                ("pooling", first),
                ("runner_reliability", second),
                *_predict(pane, first, second, selected),
            ):
                for leg, mask in flags.items():
                    outcomes.setdefault(leg, {})[key] = scores._score(
                        pane, val, mask, detail=True
                    )
                if span == "morning":
                    vector = pane.rows[KEYS].assign(candidate=key)
                    for tag, source in (("v12", pane.p), ("candidate", val)):
                        for index, h in enumerate(HEADS):
                            vector[f"{tag}_{h}"] = source[:, index]
                    saved_vectors.append(vector)
        path = store.write_parquet(
            f"{surface}-morning-vectors.parquet",
            pd.concat(saved_vectors, ignore_index=True),
        )
        passed = [
            key
            for key in selected
            if all(max(v[key]["delta"].values()) < 0 for v in outcomes.values())
        ]
        results[surface] = {
            "screened": len(rules),
            "fixed": selected,
            "outcomes": outcomes,
            "passes_three": passed,
            "morning_vectors_sha": c.file_sha(path),
        }
        print(surface, len(rules), len(selected), passed, flush=True)
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "v12_release_sha": active["release_sha"],
                    "registration_sha": protocol["registration_sha"],
                    "results": results,
                    "source_sha": pins,
                    "same_day_odds_used": False,
                    "source_morning_vectors_reproduced_atol": 1e-12,
                    "limits": "Known saved mornings and archive holdouts are reused; no prospective cohort.",
                },
                "report_sha",
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
