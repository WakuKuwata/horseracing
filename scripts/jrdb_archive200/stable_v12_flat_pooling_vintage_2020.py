"""Replay the frozen dirt partial-pooling recipe on a separate chronological vintage."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v11_dirt_rank_older as dirt
from . import stable_v12_flat_surface_pooling as pooling
from . import stable_v12_turf_juvenile_lineage as turf
from . import stable_v7_reliability_2022 as vintage

p, c, audit = pooling.p, pooling.c, pooling.base.audit
FIT, CHECK = "2019", "2020"
CANDIDATE = "1dd9a764"
REFERENCE = p.ROOT / "stable-v12-flat-surface-pooling-20261202-v1"


def _dirt_anchors(train, check, archive, pins):
    product = pooling.base.v11
    release = audit._sealed(
        product.release_path(pooling.base.ROOT), "release_sha", pins
    )
    _, _, ledger_path, _ = product.verify_release(pooling.base.ROOT, release)
    pins[str(ledger_path)] = release["files"][ledger_path.name]
    ledger = pd.read_parquet(ledger_path)
    train_card, draw_design, pace_design = dirt.parents._project(train, archive)
    check_card, _, _ = dirt.parents._project(check, archive)
    residual = pooling.residual
    draw = residual._fit(train, draw_design, dirt.parents.draw_study.PENALTY)
    train_draw = dirt.parents._draw(train_card, train, draw)
    check_draw = dirt.parents._draw(check_card, check, draw)
    pace = residual._fit(dirt.parents._panel(train, train_draw), pace_design, 0.04)
    train_base = dirt._pace(train, train_card, train_draw, pace)
    check_base = dirt._pace(check, check_card, check_draw, pace)
    family = product.RECIPE["family"]

    def terms(panel, card):
        causal = product.research._project(card, ledger)
        return product.research._design(panel, card, causal)[0][family]

    design = terms(train_base, train_card)
    estimate = residual._fit(train_base, design, product.RECIPE["penalty"])
    weight = pooling.base.v12.RECIPE["weight"]

    def blend(panel, x):
        adjusted = panel.p + weight * (panel._balanced(x @ estimate) - panel.p)
        panel.check(adjusted)
        return dirt.parents._panel(panel, adjusted)

    return blend(train_base, design), blend(check_base, terms(check_base, check_card))


def _turf_anchor(panel, archive, pins):
    active, _, _, _, _, _, _, clocks, _, _ = turf._inputs(pins)
    card = panel.rows[p.KEYS].merge(archive, on=p.KEYS, validate="one_to_one")
    design = turf.H._design(panel, card, clocks)[0][turf.v10.RECIPE["family"]]
    coef = pooling.residual._fit(panel, design, turf.v10.RECIPE["penalty"])
    return turf.replay._incumbent(panel, design, coef), active


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (__file__, pooling.__file__, dirt.__file__, vintage.__file__)
    }
    reference = audit._sealed(REFERENCE / "report.json", "report_sha", pins)
    selection = audit._sealed(REFERENCE / "dirt-selection.json", "selection_sha", pins)
    c.require(
        selection["selection_sha"] == reference["results"]["dirt"]["selection_sha"],
        "FLAT_POOL_2020_CANDIDATE_SOURCE",
    )
    (candidate,) = (k for k in selection["fixed"] if k.startswith(CANDIDATE))
    recipe = selection["fixed"][candidate]
    c.require(c.digest(recipe) == candidate, "FLAT_POOL_2020_FROZEN_RULE")
    registration = c.seal(
        {
            "candidate": candidate,
            "frozen_recipe": recipe,
            "prior_selection_sha": selection["selection_sha"],
            "active_reference_sha": reference["v12_release_sha"],
            "fit_year": FIT,
            "evaluation_year": CHECK,
            "same_day_odds_used": False,
            "note": "No selection on the 2020 scores. Both surfaces are rebuilt for the 2019 fit.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    old, old_digests, feature_sha = dirt.parents.vintage._older_panels()
    for surface, (path, _) in dirt.parents.vintage.older.SOURCES.items():
        evidence = audit._sealed(path / "report.json", "report_sha", pins)
        c.require(
            evidence["report_sha"] == old_digests[surface],
            "FLAT_POOL_2020_ARCHIVE_ANCHOR",
        )
        source = p.roi._pinned(path, evidence, f"{CHECK}/predictions.parquet")
        pins[str(source)] = c.file_sha(source)

    print("Rebuilding both 2019 v7 recipes", flush=True)
    original_year = vintage.YEAR
    try:
        vintage.YEAR = int(FIT)
        train, chronology = vintage._vintage(ArtifactStore(store.root / FIT), pins)
    finally:
        vintage.YEAR = original_year
    check = old["dirt", CHECK]
    c.require(
        (
            date.fromisoformat(check.days.min())
            - date.fromisoformat(train["dirt"].days.max())
        ).days
        >= 8
        and all(
            q.days.min().startswith(FIT) and q.days.max().startswith(FIT)
            for q in train.values()
        ),
        "FLAT_POOL_2020_CHRONOLOGY",
    )
    source = p.forecast.dirt.t.HISTORY
    c.require(c.file_sha(source) == feature_sha, "FLAT_POOL_2020_FEATURES")
    pins[str(source)] = feature_sha
    columns = list(
        dict.fromkeys(
            [
                *p.KEYS,
                "track_code",
                "distance",
                *pooling.BASE_COLUMNS,
                *pooling.base.v11.research.pace.RAW_FEATURES,
                *turf.CARD,
            ]
        )
    )
    archive = pd.read_parquet(
        source,
        columns=columns,
        filters=[("race_date", ">=", f"{FIT}-01-01"), ("race_date", "<", "2021-01-01")],
    )
    turf_train, active = _turf_anchor(train["turf"], archive, pins)
    c.require(
        active["release_sha"] == reference["v12_release_sha"],
        "FLAT_POOL_2020_ACTIVE_ANCHOR",
    )
    dirt_train, dirt_check = _dirt_anchors(train["dirt"], check, archive, pins)
    combined = p.Panel(pd.concat([turf_train.rows, dirt_train.rows], ignore_index=True))
    design, track, trip = pooling._features(combined, archive)
    shares = {code: float(np.mean(track == code)) for code in p.SURFACES.values()}
    family, model, penalty = (recipe[k] for k in ("family", "model", "penalty"))
    fit = pooling.residual._fit(
        combined,
        pooling._model_matrix(design[family], track, trip, model, shares),
        penalty,
    )
    shape = pooling._features(dirt_check, archive)
    revised = next(
        pooling._forecast(
            dirt_check,
            shape,
            {candidate: recipe},
            {(family, model, penalty): fit},
            shares,
        )
    )[1]
    paid_layout = dirt_check.labels
    scored = pooling.scores._score(
        dirt_check,
        revised,
        np.ones(len(dirt_check.sizes), bool),
        detail=True,
    )
    labels = [col for col in p.forecast.LABELS if col in dirt_check.rows]
    vector = store.write_parquet(
        "dirt-2020-predictions.parquet",
        dirt_check.rows[[*p.KEYS, *labels, *p.HEADS]].assign(
            **{f"candidate_{head}": revised[:, idx] for idx, head in enumerate(p.HEADS)}
        ),
    )
    use = np.arange(len(dirt_check.p))
    win = dirt_check.rows.win.to_numpy(bool)
    difference = np.square(revised[use, 0] - win) - np.square(
        dirt_check.p[use, 0] - win
    )
    grouped, ordinal = np.unique(dirt_check.days[dirt_check.races], return_inverse=True)
    deltas = np.bincount(ordinal, weights=difference, minlength=len(grouped))
    denominators = np.bincount(ordinal, minlength=len(grouped))
    picks = np.random.default_rng(20261202).integers(
        len(grouped), size=(8000, len(grouped))
    )
    interval = np.quantile(
        deltas[picks].sum(axis=1) / denominators[picks].sum(axis=1), [0.025, 0.975]
    )
    c.require(
        abs(difference.mean() - scored["runner_win_brier_delta"]) <= 1e-12,
        "FLAT_POOL_2020_BRIER_PARITY",
    )
    print(
        store.write_json(
            "report.json",
            c.seal(
                {
                    "registration_sha": registration["registration_sha"],
                    "candidate": candidate,
                    "prior_selection_sha": selection["selection_sha"],
                    "v12_release_sha": active["release_sha"],
                    "fit_year": FIT,
                    "fit_last_day": str(combined.days.max()),
                    "evaluation_year": CHECK,
                    "evaluation_first_day": str(dirt_check.days.min()),
                    "evaluation_last_day": str(dirt_check.days.max()),
                    "base_recipe_chronology": chronology,
                    "outcome": scored,
                    "runner_win_brier_paired_day95": interval.tolist(),
                    "train_races_by_surface": {
                        "turf": len(turf_train.sizes),
                        "dirt": len(dirt_train.sizes),
                    },
                    "checked_official_paid_rows": len(paid_layout[4]),
                    "prediction_file_sha": c.file_sha(vector),
                    "same_day_odds_used": False,
                    "source_sha": pins,
                    "limits": [
                        "Historical reconstruction with 2019 refits of the stable overlay recipes.",
                        "Approximates the registered v12 model structure using vintage-specific weights.",
                        "The 2020 v7 probabilities are taken from their sealed original archive bundle.",
                        "No unreused original morning data in this experiment.",
                    ],
                },
                "report_sha",
            ),
        ),
        flush=True,
    )
    print(scored, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
