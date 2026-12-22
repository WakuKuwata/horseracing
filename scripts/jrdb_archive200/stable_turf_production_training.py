"""Register and train the turf-only candidate on the common half-year cadence."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_flat_rival_2023_confirmation as earlier
from . import stable_flat_rival_base_study as research

train, flat, c = research.train, research.flat, research.c
CONFIG = train.ROOT / "config/stable-turf-training.json"
FIRST_ANCHOR = "2026-07-01"


def policy():
    selected = c.read(CONFIG)
    c.require(
        selected
        == {
            "schema": "stable-turf-training-v1",
            "id": "rival-context-v1",
            "foundation": "small-leaves-v1",
            "arm": "all_rival_and_pace",
            "track_code": 1,
        },
        "STABLE_TURF_TRAINING_POLICY",
    )
    return selected


def _proof(selection, pins):
    read = flat.production._doc
    source = read(research.OUT / "report.json", "report_sha", pins)
    registration = read(research.OUT / "registration.json", "registration_sha", pins)
    replay = read(earlier.OUT / "report.json", "report_sha", pins)
    earlier_inputs = read(earlier.OUT / "registration.json", "registration_sha", pins)
    arm = selection["arm"]
    key = "vs_halfyear_foundation"
    c.require(
        registration["registration_sha"] == source["registration_sha"]
        and replay["registration_sha"] == earlier_inputs["registration_sha"]
        and replay["source_study_sha"] == source["report_sha"]
        and registration["agenda"] == train.FLAT_RECIPE
        and registration["arms"][arm] == research.ARMS[arm]
        and not registration["same_day_jra_odds_used"]
        and source["same_day_odds_mutation_invariance"] is True
        and all(
            source["development"]["turf"][arm][key][year]["all_three_improved"]
            for year in ("2024", "2025")
        )
        and all(
            source["confirmation"]["turf"][arm][key][role]["all_three_improved"]
            for role in ("2026", "morning")
        ),
        "STABLE_TURF_TRAINING_EVIDENCE",
    )
    return source, replay["2023"]["turf"][arm][key]


def _training_rows(packet, contracts, extra, pins, rules):
    rows, through = train._load_input_packet(packet, contracts, pins, rules)
    specification = flat.production._doc(packet, "projection_sha", pins)[
        "turf_projection"
    ]
    c.require(
        specification["columns"] == extra
        and specification["source"] == "JRDB"
        and specification["history_lag_days"] == research.LAG,
        "STABLE_TURF_TRAINING_INPUT_CONTRACT",
    )
    path = flat._checked_file(
        packet.parent / specification["path"], specification["sha256"], pins
    )
    extended = pd.read_parquet(path, columns=[*flat.KEYS, *extra])
    shared = rows["flat"]
    c.require(
        len(extended) == len(shared) and np.isfinite(extended[extra]).all().all(),
        "STABLE_TURF_TRAINING_INPUT_ROSTER",
    )
    joined = flat._join(shared, extended, extra)
    return train._split(joined, "flat", rules, train.policy(), through["flat"])


@threadpool_limits.wrap(limits=1)
def run(day, output, packet=None):
    config = train.policy()
    selected = policy()
    rules = train.period(day, config)
    c.require(
        selected["foundation"] == config["flat_recipe"]["id"],
        "STABLE_TURF_TRAINING_FOUNDATION",
    )
    anchor = date.fromisoformat(rules["anchor"])
    c.require(
        anchor <= datetime.now(ZoneInfo(config["timezone"])).date(),
        "STABLE_TURF_TRAINING_FUTURE",
    )
    c.require(
        packet is not None or rules["anchor"] == FIRST_ANCHOR,
        "STABLE_TURF_TRAINING_JRDB_INPUT_REQUIRED",
    )
    paths = (
        __file__,
        CONFIG,
        train.CONFIG,
        train.__file__,
        research.__file__,
        research.style.__file__,
    )
    pins = {str(Path(path).resolve()): c.file_sha(path) for path in paths}
    source, early = _proof(selected, pins)
    contracts = train._contracts(pins, flat_recipe=config["flat_recipe"])
    extra = research.ARMS[selected["arm"]]
    contract = {**contracts["flat"], "numeric": [*contracts["flat"]["numeric"], *extra]}
    if packet is None:
        pinned = source["fits"][FIRST_ANCHOR][selected["arm"]]
        files = {
            Path(path).name: flat._checked_file(research.OUT / path, checksum, pins)
            for path, checksum in pinned.items()
        }
        model, spec = (
            lgb.Booster(model_file=str(files["model.txt"])),
            c.read(files["model-inputs.json"]),
        )
        model_bytes = files["model.txt"].read_bytes()
        fit = {"method": "registered verified trained model", "files": pinned}
    else:
        learn, tune = _training_rows(packet, contracts, extra, pins, rules)
        model, spec = train._fit_flat(learn, tune, contract, anchor)
        model_bytes = model.model_to_string().encode()
        fit = {
            "method": "retrained",
            "trained_through": learn.race_date.max(),
            "calibrated_through": tune.race_date.max(),
            "training_races": learn.race_id.nunique(),
        }
    c.require(
        model.current_iteration() == contract["recipe"]["trees"]
        and spec["numeric"] == contract["numeric"]
        and spec["categorical"] == contract["categorical"]
        and model.feature_name() == contract["numeric"] + contract["categorical"],
        "STABLE_TURF_TRAINING_MODEL_CONTRACT",
    )
    store = ArtifactStore(output.resolve())
    registration = c.seal(
        {
            "period": rules,
            "policy": selected,
            "training_population": "all flat races",
            "inputs": pins,
            "contract": contract,
            "source_study_sha": source["report_sha"],
            "earlier_2023": early,
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    model_file = store.write_bytes("model.txt", model_bytes)
    spec_file = store.write_json("model-inputs.json", spec)
    checksums = {p.name: c.file_sha(p) for p in (model_file, spec_file)}
    if packet is None:
        c.require(
            checksums == {Path(p).name: v for p, v in pinned.items()},
            "STABLE_TURF_TRAINING_ARTIFACT_PARITY",
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_track_code": selected["track_code"],
                "recipe": selected["id"],
                "status": "training_recipe_adopted",
                "fit": fit,
                "files": checksums,
                "serving_activation": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    config = train.policy()
    selected = policy()
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo(config["timezone"])).date(),
    )
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rules = train.period(args.date, config)
    output = args.output or train.OUTPUT / rules["anchor"] / selected["id"]
    if args.command == "plan":
        print(
            json.dumps({**rules, **selected, "output": str(output)}, ensure_ascii=False)
        )
    else:
        print(run(args.date, output, args.inputs), flush=True)


if __name__ == "__main__":
    main()
