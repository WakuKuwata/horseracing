"""Freeze old JRDB rival inputs for the real turf v4 training graph."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_rival_2023_confirmation as early
from . import stable_flat_rival_base_study as rivals
from . import stable_goal_flat_long_window_inputs as old
from . import stable_turf_v4_entropic_cycles as latest

c, flat, v4 = old.c, old.flat, latest.v4
v3, v2, study = v4.v3, v4.v3.original, v4.study
KEYS, HEADS, LABELS = v4.KEYS, v4.HEADS, v4.LABELS
OUT = old.OUT.with_name("stable-goal-turf-v4-long-history-20261205-v1")
ARMS = ("registered_2016", "v4_trunk_2007")
PAST_WINDOW = 600


def _parts(pins, anchors):
    """Recover date-specific approved variants, including the early 2023 vintage."""
    read = flat.production._doc
    nearest = read(rivals.OUT / "report.json", "report_sha", pins)
    first = read(early.OUT / "report.json", "report_sha", pins)
    upstream = {stream: {} for stream in v2.STREAMS}
    for anchor in anchors:
        base = early.OUT if anchor.startswith("2023") else rivals.OUT
        links = (
            first["fits"][int(anchor.endswith("07-01"))]
            if anchor.startswith("2023")
            else nearest["fits"][anchor]
        )
        for name in v2.STREAMS:
            protected = {
                Path(path).name: flat._checked_file(base / path, digest, pins)
                for path, digest in links[name].items()
            }
            upstream[name][anchor] = {key: str(p) for key, p in protected.items()}

    signed, recipes = {}, {}
    _, third = study.prior._adopted(pins)
    _, _, v3_path = v3._proof(pins, v3.policy())
    c.require(len(v3_path) == 1, "V4_LONG_GRAPH_REGISTERED_TRANSPORT")
    config = v3_path[0][0]
    signature = f"{config['feature_family']}-{config['ridge']}"
    signed = {
        anchor: [
            {
                **config,
                "weights": third["anchor_fits"][anchor][signature],
                "trained_through": third["anchor_fits"][anchor]["through"],
            }
        ]
        for anchor in anchors
    }
    _, _, fourth, _ = v4._evidence(pins)
    recipes = {anchor: [] for anchor in anchors}
    for layer, _ in fourth:
        path = study.OUT / f"round-{layer['round']:03d}"
        roll = read(path / "report.json", "report_sha", pins)
        weights = c.read(
            flat._checked_file(path / "models.json", roll["model_sha"], pins)
        )
        c.require(
            list(layer["option"]) == weights["selection"], "V4_LONG_GRAPH_OPTION_DRIFT"
        )
        for anchor in anchors:
            recipes[anchor].append({**layer, "fit": weights["parameters"][anchor]})
    c.require(
        all(len(values) == len(v4.policy()["rounds"]) for values in recipes.values())
        and set(upstream) == set(v2.STREAMS),
        "V4_LONG_GRAPH_COEFFICIENT_ROSTER",
    )
    return upstream, signed, recipes


def _fit_input(rows, raw):
    batches = []
    for year, target in rows.groupby(rows.race_date.str[:4], sort=True):
        beginning = date.fromisoformat(target.race_date.min()) - timedelta(
            days=PAST_WINDOW
        )
        ending = date.fromisoformat(target.race_date.max()) - timedelta(days=rivals.LAG)
        prior = raw.loc[
            raw.race_date.between(beginning.isoformat(), ending.isoformat())
        ]
        piece = rivals._project(target.reset_index(drop=True), prior)
        batches.append(piece)
        print(year, "projected", len(piece), "signed no-future rival rows", flush=True)
    return flat._order(pd.concat(batches, ignore_index=True))


def _registered_inputs(pins):
    read = flat.production._doc
    frozen = read(old.OUT / "older-inputs.json", "input_sha", pins)
    modern = read(old.recent.OUT / "inputs.json", "inputs_sha", pins)
    base_proof = read(old.OUT / "registration.json", "registration_sha", pins)
    c.require(
        frozen["registration_sha"] == base_proof["registration_sha"]
        and not frozen["verified_2016_parity"]["columns_with_changes"]
        and base_proof["candidate_prepared_morning_source"] == modern["inputs_sha"],
        "V4_LONG_GRAPH_ARCHIVE_EVIDENCE",
    )
    mode = old.recent.parent.train.policy()
    foundation = old.recent.parent.train._contracts(
        pins, flat_recipe=mode["flat_recipe"]
    )["flat"]
    contract = {
        name: {**foundation, "numeric": [*foundation["numeric"], *rivals.ARMS[name]]}
        for name in v2.STREAMS
    }
    c.require(
        set(rivals.ARMS[v2.OTHER]) <= set(rivals.ARMS[v2.MAIN]),
        "V4_LONG_GRAPH_RIVAL_PROJECTION_SCOPE",
    )
    raw_path = old.recent.backfill.RELEASE
    proof = read(raw_path, "release_sha", pins)
    form = flat._checked_file(
        raw_path.with_name("form.parquet"), proof["files"]["form.parquet"], pins
    )
    anchors = [fold["anchor"] for fold in base_proof["folds"]]
    coefficients = _parts(pins, anchors)
    for name, per_anchor in coefficients[0].items():
        for anchor, replica in per_anchor.items():
            spec = c.read(replica["model-inputs.json"])
            deep = lgb.Booster(model_file=replica["model.txt"])
            keys = contract[name]["numeric"] + contract[name]["categorical"]
            c.require(
                spec["numeric"] + spec["categorical"] == keys
                and deep.feature_name() == keys
                and deep.num_trees() == contract[name]["recipe"]["trees"],
                f"V4_LONG_GRAPH_PREVIOUS_MODEL_SCHEMA {anchor} {name}",
            )
    roster = read(study.inputs.OUT / "report.json", "report_sha", pins)
    extended = flat._checked_file(
        study.inputs.OUT / "all-targets.parquet",
        roster["files"]["all-targets.parquet"],
        pins,
    )
    return frozen, modern, base_proof, form, contract, coefficients, extended


@threadpool_limits.wrap(limits=1)
def build(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f).resolve()): c.file_sha(f)
        for f in (
            __file__,
            old.__file__,
            rivals.__file__,
            rivals.style.__file__,
            v4.__file__,
            v3.__file__,
            v2.__file__,
        )
    }
    frozen, modern, base_proof, form, contract, (vintage, third, fourth), extended = (
        _registered_inputs(pins)
    )
    folds = base_proof["folds"]
    for fold in folds:
        place = fold["anchor"]
        c.require(
            all(
                layer["trained_through"] <= fold["results_through"]
                for layer in third[place]
            )
            and all(
                layer["fit"]["through"] <= fold["results_through"]
                for layer in fourth[place]
            ),
            "V4_LONG_GRAPH_UPPER_LAYER_AS_OF",
        )
    register = c.seal(
        {
            "hypothesis": "Adding 2007–2015 data to both actual v2 trunk components improves adopted turf v4 performance. Keep dated v3 and v4 layer weights and v2 composition frozen.",
            "comparison": list(ARMS),
            "candidate_training_start": "2007-01-01",
            "control_training_start": "2016-01-01",
            "folds": folds,
            "components": list(v2.STREAMS),
            "composition": v2.WEIGHTS,
            "architecture": contract,
            "older_input_sha": frozen["input_sha"],
            "current_input_sha": modern["inputs_sha"],
            "revised_suffix": "Identical official starter rosters and feature tape for each pair. Prior research used all historic dates; scores are retrospective.",
            "external_odds": "JRA target win/place forbidden, fields are exact odds-free JRDB contract",
            "declared_clock_window": {
                "maximum_days": PAST_WINDOW,
                "minimum_days": rivals.LAG,
            },
            "fixed_source_files": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    args_out = store.write_json(
        "registered-vintages.json", {"models": vintage, "v3": third, "v4": fourth}
    )

    old_data = old.recent._checked(
        old.OUT,
        "older-training.parquet",
        frozen["paths"]["older-training.parquet"],
        pins,
    )
    current = old.recent._checked(
        old.recent.OUT,
        "training_full.parquet",
        modern["files"]["training_full.parquet"],
        pins,
    )
    training = flat._order(pd.concat([old_data, current], ignore_index=True))
    columns = list(dict.fromkeys([*KEYS, *rivals.style.RAW]))
    raw = pd.read_parquet(form, columns=columns)
    full = _fit_input(training, raw)
    pd.testing.assert_frame_equal(full[KEYS], training[KEYS], check_dtype=False)
    features = rivals.ARMS[v2.MAIN]
    # Validate the chunked feature computation versus the original unchunked
    # rival projection on a modern evaluation month using the entire raw ledger.
    sample = training.loc[training.race_date.str.startswith("2025-10")].reset_index(
        drop=True
    )
    old_projection = rivals._project(sample, raw)
    month = flat._join(sample[KEYS], full, features)
    pd.testing.assert_frame_equal(
        old_projection[features], month[features], check_exact=True, check_dtype=False
    )
    projected = store.write_parquet("long-rival-training.parquet", full)

    native = old.recent._checked(
        old.recent.OUT,
        "turf_archive_full.parquet",
        modern["files"]["turf_archive_full.parquet"],
        pins,
    )
    native = _fit_input(native, raw)
    upper = list(
        dict.fromkeys(
            [
                "distance",
                "course_surface_count",
                *v3.study.HYPOTHESES["course_and_distance"],
                *study.CARD,
            ]
        )
    )
    trusted = pd.read_parquet(
        extended, columns=[*KEYS, *upper, *HEADS, "source"]
    ).rename(columns={name: f"registered_v3_{name}" for name in HEADS})
    # Preserve the signed upper-layer feature values on the corresponding same-race
    # runner IDs, regardless of revised-vs-morning role on previous evaluation.
    needed = [name for name in upper if name not in native]
    needed.extend([*(f"registered_v3_{name}" for name in HEADS), "source"])
    native = flat._join(native, trusted, needed)
    native = flat._order(native)
    evaluation = store.write_parquet("turf-archive-paired-inputs.parquet", native)
    return store.write_json(
        "inputs.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "training_rows": len(full),
                "training_races": int(full.race_id.nunique()),
                "pre_2016_races": int(
                    full.loc[full.race_date.lt("2016-01-01"), "race_id"].nunique()
                ),
                "archive_races": int(native.race_id.nunique()),
                "full_rival_feature_parity": {
                    "races": int(sample.race_id.nunique()),
                    "rows": len(sample),
                    "columns": len(features),
                    "matched_bitwise": True,
                },
                "files": {
                    f.name: c.file_sha(f) for f in (args_out, projected, evaluation)
                },
                "archived_inputs_have_time_lag_not_true_09_receipts": True,
                "same_day_jra_odds_predictor": False,
            },
            "input_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(build(parser.parse_args().output), flush=True)
