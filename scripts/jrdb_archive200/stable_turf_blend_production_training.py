"""Register the adopted two-component turf candidate on each half-year anchor."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_production_training as origin

c, flat, train = origin.c, origin.flat, origin.train
CONFIG = train.ROOT / "config/stable-turf-blend-training.json"
STUDY = flat.production.ROOT / "stable-turf-rival-meta-20261203-v1"
MAIN, OTHER = "all_rival_and_pace", "both_rival_sources"
STREAMS = (MAIN, OTHER)
WEIGHTS = {MAIN: 0.75, OTHER: 0.25}
CASE = "plain_25"


def policy():
    selected = c.read(CONFIG)
    c.require(
        selected
        == {
            "schema": "stable-turf-blend-training-v1",
            "id": "rival-context-blend-v2",
            "track_code": 1,
            "components": WEIGHTS,
        },
        "STABLE_TURF_BLEND_POLICY",
    )
    return selected


def _proof(pins):
    read = flat.production._doc
    rival, _ = origin._proof(origin.policy(), pins)
    previous = train.OUTPUT / origin.FIRST_ANCHOR / origin.policy()["id"]
    foundation = read(previous / "report.json", "report_sha", pins)
    design = read(STUDY / "registration.json", "registration_sha", pins)
    shortlist = read(STUDY / "selection.json", "selection_sha", pins)
    report = read(STUDY / "report.json", "report_sha", pins)
    additional = read(STUDY / "fixed-2023-replay.json", "report_sha", pins)
    c.require(
        design["study_sha"] == rival["report_sha"]
        and design["adopted_training_sha"] == foundation["report_sha"]
        and design["fixed"][CASE] == [WEIGHTS[OTHER], 0, 0]
        and tuple(design["streams"][:2]) == STREAMS
        and design["same_day_jra_odds_in_input"] is False
        and design["registration_sha"]
        == shortlist["registration_sha"]
        == report["registration_sha"]
        and shortlist["selection_sha"] == report["selection_sha"]
        and CASE in shortlist["finalists"]
        and CASE in report["confirmed"]
        and additional["source_report_sha"] == report["report_sha"]
        and additional["same_day_jra_odds_in_input"] is False
        and additional["scores"][CASE]["all_three_improved"]
        and report["development"][CASE]["2024-25"]["vs_adopted_turf"][
            "all_three_improved"
        ]
        and all(
            report["confirmation"][CASE][role]["vs_adopted_turf"]["all_three_improved"]
            for role in ("2026", "morning")
        ),
        "STABLE_TURF_BLEND_EVIDENCE",
    )
    return rival, foundation, report, additional, previous


def _compose(primary, secondary):
    return primary + WEIGHTS[OTHER] * (secondary - primary)


def predict(rows, bundle):
    """Return candidate probabilities for complete turf fields from a trained bundle."""
    bundle = Path(bundle)
    report = flat.production._doc(bundle / "report.json", "report_sha", {})
    registration = flat.production._doc(
        bundle / "registration.json", "registration_sha", {}
    )
    selected = policy()
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["recipe"] == selected["id"]
        and registration["policy"] == selected
        and not rows.empty
        and rows.track_code.eq(selected["track_code"]).all()
        and not rows.duplicated(flat.KEYS).any(),
        "STABLE_TURF_BLEND_PREDICTION_CONTRACT",
    )
    order = flat._order(rows)
    sizes = flat.refinement.odds.sizes_from_ids(order.race_id.to_numpy())
    c.require(
        np.array_equal(order.field_size.to_numpy(), np.repeat(sizes, sizes)),
        "STABLE_TURF_BLEND_FIELD_INCOMPLETE",
    )
    values = []
    for name in STREAMS:
        weights = bundle / name / "model.txt"
        inputs = bundle / name / "model-inputs.json"
        for file in (weights, inputs):
            flat._checked_file(file, report["files"][str(file.relative_to(bundle))], {})
        spec = c.read(inputs)
        model = lgb.Booster(model_file=str(weights))
        values.append(flat._predict(model, order, spec)[flat.HEADS].to_numpy(float))
    blend = _compose(*values)
    c.require(
        np.isfinite(blend).all()
        and (blend >= 0).all()
        and (blend <= 1).all()
        and (np.diff(blend, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(blend, np.r_[0, sizes.cumsum()[:-1]], axis=0),
            [1, 2, 3],
            atol=1e-9,
            rtol=0,
        ),
        "STABLE_TURF_BLEND_PROBABILITY_INVARIANT",
    )
    return order[flat.KEYS].assign(**dict(zip(flat.HEADS, blend.T, strict=True)))


@threadpool_limits.wrap(limits=1)
def run(day, output, packet=None):
    schedule = train.policy()
    selected = policy()
    rules = train.period(day, schedule)
    anchor = date.fromisoformat(rules["anchor"])
    c.require(
        anchor <= datetime.now(ZoneInfo(schedule["timezone"])).date(),
        "STABLE_TURF_BLEND_FUTURE",
    )
    c.require(
        packet is not None or rules["anchor"] == origin.FIRST_ANCHOR,
        "STABLE_TURF_BLEND_JRDB_INPUT_REQUIRED",
    )
    c.require(
        set(origin.research.ARMS[OTHER]) <= set(origin.research.ARMS[MAIN]),
        "STABLE_TURF_BLEND_FEATURE_SOURCE",
    )
    paths = (
        __file__,
        CONFIG,
        origin.CONFIG,
        origin.__file__,
        train.CONFIG,
        train.__file__,
        origin.research.__file__,
    )
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in paths}
    rival, previous, study, earlier, previous_root = _proof(pins)
    contracts = train._contracts(pins, flat_recipe=schedule["flat_recipe"])
    common = contracts["flat"]
    learned = {}
    details = {}
    if packet is not None:
        learn, tune = origin._training_rows(
            packet, contracts, origin.research.ARMS[MAIN], pins, rules
        )
    for name in STREAMS:
        contract = {
            **common,
            "numeric": [*common["numeric"], *origin.research.ARMS[name]],
        }
        reference = rival["fits"][origin.FIRST_ANCHOR][name]
        if packet is None:
            files = {
                Path(k).name: flat._checked_file(origin.research.OUT / k, v, pins)
                for k, v in reference.items()
            }
            if name == MAIN:
                for file, path in files.items():
                    old = flat._checked_file(
                        previous_root / file, previous["files"][file], pins
                    )
                    c.require(
                        c.file_sha(old) == c.file_sha(path),
                        "STABLE_TURF_BLEND_PRIOR_MODEL_PARITY",
                    )
            model, spec = (
                lgb.Booster(model_file=str(files["model.txt"])),
                c.read(files["model-inputs.json"]),
            )
            raw = files["model.txt"].read_bytes()
            details[name] = {"method": "verified semester fit", "source_sha": reference}
        else:
            model, spec = train._fit_flat(learn, tune, contract, anchor)
            raw = model.model_to_string().encode()
            details[name] = {
                "method": "retrained independently",
                "training_races": learn.race_id.nunique(),
                "trained_through": learn.race_date.max(),
                "calibrated_through": tune.race_date.max(),
            }
        c.require(
            model.current_iteration() == contract["recipe"]["trees"]
            and spec["numeric"] == contract["numeric"]
            and spec["categorical"] == contract["categorical"]
            and model.feature_name() == contract["numeric"] + contract["categorical"],
            "STABLE_TURF_BLEND_MODEL_CONTRACT",
        )
        learned[name] = (raw, spec, contract)
    store = ArtifactStore(output.resolve())
    registration = c.seal(
        {
            "period": rules,
            "policy": selected,
            "inputs": pins,
            "component_order": STREAMS,
            "composition": "primary + 0.25 * (companion - primary), after component calibration",
            "contracts": {k: v[2] for k, v in learned.items()},
            "training_population": "all flat races",
            "prior_candidate_sha": previous["report_sha"],
            "study_sha": study["report_sha"],
            "earlier_confirmation_sha": earlier["report_sha"],
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    files = {}
    for name, (raw, spec, _) in learned.items():
        model_path = store.write_bytes(f"{name}/model.txt", raw)
        input_path = store.write_json(f"{name}/model-inputs.json", spec)
        checksums = {p.name: c.file_sha(p) for p in (model_path, input_path)}
        if packet is None:
            c.require(
                checksums
                == {Path(k).name: v for k, v in details[name]["source_sha"].items()},
                "STABLE_TURF_BLEND_REGISTERED_MODEL_PARITY",
            )
        files.update({f"{name}/{key}": v for key, v in checksums.items()})
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "candidate_track_code": selected["track_code"],
                "recipe": selected["id"],
                "status": "training_recipe_adopted",
                "component_fits": details,
                "files": files,
                "serving_activation": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    schedule, selected = train.policy(), policy()
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo(schedule["timezone"])).date(),
    )
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rules = train.period(args.date, schedule)
    output = args.output or train.OUTPUT / rules["anchor"] / selected["id"]
    if args.command == "plan":
        print(
            json.dumps({**rules, **selected, "output": str(output)}, ensure_ascii=False)
        )
    else:
        print(run(args.date, output, args.inputs), flush=True)


if __name__ == "__main__":
    main()
