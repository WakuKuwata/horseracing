"""Train the adopted dirt probability blend at each half-year anchor."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_finish_margin_2023_replay as earlier
from . import stable_dirt_finish_margin_study as study

c, flat, train = study.c, study.flat, study.train
CONFIG = train.ROOT / "config/stable-dirt-training.json"
FIRST = "2026-07-01"
CONTROL = "control"
MARGIN = "decisive_result_weight"
CASE = "decisive_result_weight_half"
WEIGHTS = {CONTROL: 0.5, MARGIN: 0.5}
COMPONENTS = tuple(WEIGHTS)


def policy():
    result = c.read(CONFIG)
    c.require(
        result
        == {
            "schema": "stable-dirt-training-v1",
            "id": "dirt-finish-margin-blend-v1",
            "track_code": 2,
            "foundation": train.FLAT_RECIPE["id"],
            "components": WEIGHTS,
        },
        "STABLE_DIRT_TRAINING_POLICY",
    )
    return result


def _proof(pins, schedule):
    read = flat.production._doc
    design = read(study.OUT / "registration.json", "registration_sha", pins)
    report = read(study.OUT / "report.json", "report_sha", pins)
    selection = read(study.OUT / "selection.json", "selection_sha", pins)
    early = read(earlier.OUT / "report.json", "report_sha", pins)
    early_design = read(earlier.OUT / "registration.json", "registration_sha", pins)
    reference = "vs_halfyear_foundation"
    c.require(
        design["registration_sha"]
        == report["registration_sha"]
        == selection["registration_sha"]
        and report["selection_sha"] == selection["selection_sha"]
        and early["registration_sha"] == early_design["registration_sha"]
        and early["parent_report_sha"] == report["report_sha"]
        and design["reference"] == schedule["flat_recipe"]["id"]
        and design["mixes"][CASE] == early_design["recipes"][CASE] == WEIGHTS
        and c.canonical(design["arms"][MARGIN]) == c.canonical(study.ARMS[MARGIN])
        and design["training_outcomes_only"] == study.TEACHER
        and design["same_day_jra_odds_predictor"] is False
        and early_design["same_day_jra_odds"] is False
        and report["same_day_odds_mutation_invariance"] is True
        and CASE in selection["selected"]
        and CASE in report["qualified"]
        and early["scores"]["dirt"][CASE][reference]["2023"]["all_three_improved"]
        and all(
            report["development"]["dirt"][CASE][reference][y]["all_three_improved"]
            for y in ("2024", "2025")
        )
        and all(
            report["confirmation"]["dirt"][CASE][reference][p]["all_three_improved"]
            for p in ("2026", "morning")
        )
        and design["source_files"][str(Path(study.__file__).resolve())]
        == c.file_sha(study.__file__),
        "STABLE_DIRT_TRAINING_EVIDENCE",
    )
    for root, mapping, filename in (
        (study.OUT, report["prediction_sha"], f"predictions/{CASE}-archive.parquet"),
        (study.OUT, report["prediction_sha"], f"predictions/{CASE}-morning.parquet"),
        (earlier.OUT, early["predictions_sha"], f"{CASE}.parquet"),
    ):
        flat._checked_file(root / filename, mapping[filename], pins)
    return report, early


def _packet_teacher(path, learn, pins):
    packet = flat.production._doc(path, "projection_sha", pins)
    item = packet.get("flat_result_teacher", {})
    c.require(
        item.get("source") == "JRDB"
        and item.get("fields") == ["finish_time", "abnormal_code"],
        "STABLE_DIRT_JRDB_RESULT_TEACHER_REQUIRED",
    )
    tape = flat._checked_file(path.parent / item["path"], item["sha256"], pins)
    raw = pd.read_parquet(tape, columns=[*flat.KEYS, *item["fields"]])
    c.require(not raw.duplicated(flat.KEYS).any(), "STABLE_DIRT_DUPLICATE_TEACHER")
    raw = raw.rename(columns=dict(zip(item["fields"], study.TEACHER, strict=True)))
    joined = learn.merge(
        raw, on=flat.KEYS, how="left", validate="one_to_one", indicator=True
    )
    c.require(
        joined["_merge"].eq("both").all() and joined[study.TEACHER[0]].notna().any(),
        "STABLE_DIRT_RESULT_TEACHER_COVERAGE",
    )
    pd.testing.assert_frame_equal(
        learn[flat.KEYS].reset_index(drop=True), joined[flat.KEYS]
    )
    return joined.drop(columns="_merge")


def _predict_blend(rows, models, track_code):
    c.require(
        not rows.empty
        and rows.track_code.eq(track_code).all()
        and not rows.duplicated(flat.KEYS).any(),
        "STABLE_DIRT_PREDICTION_CONTRACT",
    )
    order = flat._order(rows)
    sizes = flat.refinement.odds.sizes_from_ids(order.race_id.to_numpy())
    c.require(
        np.array_equal(order.field_size.to_numpy(), np.repeat(sizes, sizes)),
        "STABLE_DIRT_FIELD_INCOMPLETE",
    )
    blend = sum(
        WEIGHTS[name] * flat._predict(model, order, spec)[flat.HEADS].to_numpy(float)
        for name, (model, spec) in models.items()
    )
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
        "STABLE_DIRT_PROBABILITY_INVARIANT",
    )
    return order[flat.KEYS].assign(**dict(zip(flat.HEADS, blend.T, strict=True)))


def predict(rows, bundle):
    """Predict from a registered dirt bundle for complete dirt fields in its half-year."""
    bundle = Path(bundle)
    read = flat.production._doc
    report = read(bundle / "report.json", "report_sha", {})
    registration = read(bundle / "registration.json", "registration_sha", {})
    selected = policy()
    bounds = registration["period"]
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and registration["policy"] == selected
        and report["recipe"] == selected["id"]
        and report["serving_activation"] is False
        and rows.race_date.ge(bounds["anchor"]).all()
        and rows.race_date.lt(bounds["next_anchor"]).all(),
        "STABLE_DIRT_BUNDLE_CONTRACT",
    )
    models = {}
    for name in COMPONENTS:
        paths = {
            f: flat._checked_file(bundle / name / f, report["files"][f"{name}/{f}"], {})
            for f in ("model.txt", "model-inputs.json")
        }
        models[name] = (
            lgb.Booster(model_file=str(paths["model.txt"])),
            c.read(paths["model-inputs.json"]),
        )
    return _predict_blend(rows, models, selected["track_code"])


@threadpool_limits.wrap(limits=1)
def run(day, output, packet=None):
    schedule, selected = train.policy(), policy()
    rules = train.period(day, schedule)
    anchor = date.fromisoformat(rules["anchor"])
    c.require(
        anchor <= datetime.now(ZoneInfo(schedule["timezone"])).date(),
        "STABLE_DIRT_TRAINING_FUTURE",
    )
    c.require(
        packet is not None or rules["anchor"] == FIRST,
        "STABLE_DIRT_TRAINING_JRDB_INPUT_REQUIRED",
    )
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, CONFIG, train.CONFIG, train.__file__, study.__file__)
    }
    report, early = _proof(pins, schedule)
    contracts = train._contracts(pins, flat_recipe=schedule["flat_recipe"])
    contract = contracts["flat"]
    c.require(
        not set(study.TEACHER).intersection(
            contract["numeric"] + contract["categorical"]
        ),
        "STABLE_DIRT_TEACHER_IN_PREDICTORS",
    )
    saved = None
    if packet is None:
        rows, saved, numeric, cats, _, _, _, _ = study.prior._source(pins)
        c.require(
            numeric == contract["numeric"] and cats == contract["categorical"],
            "STABLE_DIRT_TRAINING_FEATURES",
        )
        learn, tune = train._split(rows, "flat", rules, schedule, rows.race_date.max())
        teacher = study._join_teacher(learn, pins)
        saved = saved.loc[
            saved.track_code.eq(selected["track_code"])
            & saved.race_date.ge(rules["anchor"])
            & saved.race_date.lt(rules["next_anchor"])
        ]
    else:
        rows, through = train._load_input_packet(packet, contracts, pins, rules)
        learn, tune = train._split(
            rows["flat"], "flat", rules, schedule, through["flat"]
        )
        teacher = _packet_teacher(packet, learn, pins)
    models = {
        CONTROL: train._fit_flat(learn, tune, contract, anchor),
        MARGIN: train._fit_flat(
            teacher,
            tune,
            contract,
            anchor,
            objective=study._objective(teacher, study.ARMS[MARGIN]),
        ),
    }
    expected_features = contract["numeric"] + contract["categorical"]
    for model, spec in models.values():
        c.require(
            model.current_iteration() == contract["recipe"]["trees"]
            and model.feature_name() == expected_features
            and spec["numeric"] + spec["categorical"] == expected_features,
            "STABLE_DIRT_MODEL_CONTRACT",
        )
    store = ArtifactStore(output.resolve())
    payload = {
        f"{k}/model.txt": model.model_to_string().encode()
        for k, (model, _) in models.items()
    }
    if saved is not None:
        reference = train._flat_adoption(schedule, pins)
        for name, source in (
            (CONTROL, reference["reference_model_files"]),
            (
                MARGIN,
                {Path(k).name: v for k, v in report["fits"][FIRST][MARGIN].items()},
            ),
        ):
            c.require(
                hashlib.sha256(payload[f"{name}/model.txt"]).hexdigest()
                == source["model.txt"]
                and hashlib.sha256(canonical_json(models[name][1]) + b"\n").hexdigest()
                == source["model-inputs.json"],
                "STABLE_DIRT_FIRST_FIT_PARITY",
            )
        observed = _predict_blend(saved, models, selected["track_code"])
        frozen = pd.read_parquet(study.OUT / f"predictions/{CASE}-morning.parquet")
        pd.testing.assert_frame_equal(
            observed[flat.HEADS],
            flat._join(observed[flat.KEYS], frozen, flat.HEADS)[flat.HEADS],
            check_exact=True,
        )
        changes = {
            **train.hurdle.baseline.deployed.PRICE_MUTATION,
            study.TEACHER[0]: -1,
            study.TEACHER[1]: 999,
        }
        pd.testing.assert_frame_equal(
            observed,
            _predict_blend(saved.assign(**changes), models, selected["track_code"]),
            check_exact=True,
        )
    registration = c.seal(
        {
            "policy": selected,
            "period": rules,
            "inputs": pins,
            "contract": contract,
            "training_outcomes_only": study.TEACHER,
            "same_day_jra_odds_in_predictors": False,
            "training_population": "all flat races",
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "study_report_sha": report["report_sha"],
            "earlier_confirmation_sha": early["report_sha"],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    files = {}
    for name, (_, spec) in models.items():
        path = store.write_bytes(f"{name}/model.txt", payload[f"{name}/model.txt"])
        spec_path = store.write_json(f"{name}/model-inputs.json", spec)
        files.update(
            {str(p.relative_to(store.root)): c.file_sha(p) for p in (path, spec_path)}
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "recipe": selected["id"],
                "registration_sha": registration["registration_sha"],
                "files": files,
                "status": "training_recipe_adopted",
                "serving_activation": False,
                "saved_morning_exact_replay_races": int(saved.race_id.nunique())
                if saved is not None
                else 0,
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
