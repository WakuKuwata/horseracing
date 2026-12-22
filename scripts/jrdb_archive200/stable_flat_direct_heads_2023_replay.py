"""Replay the selected flat 75/25 base ensemble on its first unseen study year."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_direct_heads_blend as blended
from . import stable_flat_direct_heads_walkforward as full

c, flat, p, policy = full.c, full.flat, full.p, full.policy
OUT = flat.production.ROOT / "stable-flat-direct-heads-2023-20261203-v1"
CANDIDATE = "ordinal_cal_25"
SHARE = 0.25


@threadpool_limits.wrap(limits=1)
def replay(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    active, controls = flat.production.load(pins)
    evidence = flat.production._doc(blended.OUT / "report.json", "report_sha", pins)
    choice = flat.production._doc(
        blended.OUT / "registration.json", "registration_sha", pins
    )
    c.require(
        evidence["registration_sha"] == choice["registration_sha"]
        and evidence["confirmed"] == [CANDIDATE]
        and choice["arms"][CANDIDATE] == ["ordinal_cal", SHARE],
        "DIRECT_HEADS_2023_FIXED_CHOICE",
    )
    rows, _, forms, _, _, numeric, categories, limit = flat._inputs(pins)
    contract = policy._contracts(pins)["flat"]
    c.require(
        contract["numeric"] == numeric + flat.CLOCK
        and contract["categorical"] == categories,
        "DIRECT_HEADS_2023_RECIPE",
    )
    config = policy.policy()
    anchors = (date(2023, 1, 1), date(2023, 7, 1))
    for source in (
        __file__,
        full.__file__,
        blended.__file__,
        flat.__file__,
        policy.__file__,
    ):
        pins[source] = c.file_sha(source)
    registered = c.seal(
        {
            "sources": pins,
            "production": active,
            "contract": contract,
            "fixed_mix": [CANDIDATE, SHARE],
            "time_splits": [policy.period(day, config) for day in anchors],
            "same_day_jra_odds_in_input": False,
            "retrospective_input_limit": limit,
            "holdout_scope": "2023 was not scored in direct/ensemble selection; used in other prior unrelated flat research.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registered)
    rows = rows.assign(
        **dict(zip(flat.CLOCK, flat._clock_history(rows, forms).T, strict=True))
    )
    tape, fits = [], []
    for anchor in anchors:
        rules = policy.period(anchor, config)
        first, last = rules["anchor"], rules["next_anchor"]
        train, tune = policy._split(rows, "flat", rules, config, rows.race_date.max())
        test = rows.loc[rows.race_date.ge(first) & rows.race_date.lt(last)].reset_index(
            drop=True
        )
        booster, spec = policy._fit_flat(train, tune, contract, anchor)
        folder = Path(first)
        pl_path = store.write_bytes(
            folder / "halfyear-pl.txt", booster.model_to_string().encode()
        )
        spec_path = store.write_json(folder / "halfyear-pl.json", spec)
        base = lgb.Booster(model_file=str(pl_path))
        ranks = np.minimum(
            train.finish_order.to_numpy(dtype=float, na_value=4), 4
        ).astype(np.int8)
        fitted = full._fit_direct(
            np.asfortranarray(design_matrix(train, spec)), ranks, contract, "ordinal"
        )[0]
        ordinal_path = store.write_bytes(
            folder / "ordinal.txt", fitted.model_to_string().encode()
        )
        model = [lgb.Booster(model_file=str(ordinal_path))]
        scale = full._scale(
            full._raw(model, design_matrix(tune, spec), "ordinal"), tune
        )
        scale_path = store.write_json(folder / "ordinal-scale.json", {"scale": scale})
        predicted = flat._predict(base, test, spec)[full.HEADS].to_numpy(float)
        ordinal = full._project(
            full._raw(model, design_matrix(test, spec), "ordinal"),
            full._sizes(test),
            scale,
        )
        np.testing.assert_array_equal(
            ordinal,
            full._project(
                full._raw(
                    model, design_matrix(test.assign(**full.ODDS), spec), "ordinal"
                ),
                full._sizes(test),
                scale,
            ),
        )
        mixed = (1 - SHARE) * predicted + SHARE * ordinal
        tape.append(
            test[full.KEYS].assign(
                **{
                    **{
                        f"base_{head}": predicted[:, i]
                        for i, head in enumerate(full.HEADS)
                    },
                    **{f"mix_{head}": mixed[:, i] for i, head in enumerate(full.HEADS)},
                }
            )
        )
        fits.append(
            {
                "anchor": first,
                "train_rows": len(train),
                "calibration_rows": len(tune),
                "train_through": train.race_date.max(),
                "calibrated_through": tune.race_date.max(),
                "hashes": {
                    str(path.relative_to(store.root)): c.file_sha(path)
                    for path in (pl_path, ordinal_path, spec_path, scale_path)
                },
            }
        )
        print(first, "retrained two frozen recipes", flush=True)
    predictions = pd.concat(tape, ignore_index=True)
    file = store.write_parquet("predictions.parquet", predictions)
    tests = {}
    for surface, (archive, _) in controls.items():
        panel = p.Panel(archive.loc[archive.race_date.str.startswith("2023")])
        columns = [
            f"{prefix}_{head}" for prefix in ("base", "mix") for head in full.HEADS
        ]
        aligned = flat._join(panel.rows[full.KEYS], predictions, columns)
        values = [
            aligned[[f"{prefix}_{head}" for head in full.HEADS]].to_numpy(float)
            for prefix in ("base", "mix")
        ]
        for value in values:
            panel.check(value)
        standard, upgraded = [
            flat.comparison._vector_scores(panel, value) for value in values
        ]
        tests[surface] = {
            label: flat.comparison._summary(
                {"2023": (reference, upgraded, panel.days)}, ["2023"]
            )
            for label, reference in (
                ("vs_v16", panel.base),
                ("vs_halfyear_pl", standard),
            )
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "fixed_choice_report_sha": evidence["report_sha"],
                "fits": fits,
                "same_day_jra_odds_in_input": False,
                "prediction_sha": c.file_sha(file),
                "2023": tests,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(replay(parser.parse_args().output), flush=True)
