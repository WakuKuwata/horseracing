"""Register and refit the admitted goal-study turf course and distance model."""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_blend_production_training as original
from . import stable_turf_goal_cycles as study

flat, c, train = study.flat, study.c, original.train
KEYS, HEADS = study.KEYS, study.HEADS
CONFIG = train.ROOT / "config/stable-turf-transport-training.json"
FIRST = "2026-07-01"


def policy():
    configured = c.read(CONFIG)
    c.require(
        configured
        == {
            "schema": "stable-turf-transport-training-v1",
            "id": "rival-context-course-transport-v3",
            "foundation": original.policy()["id"],
            "track_code": 1,
            "rounds": ["course_and_distance"],
        },
        "TURF_TRANSPORT_TRAINING_POLICY",
    )
    return configured


def _proof(pins, config):
    root = study.OUT
    read = flat.production._doc
    report = read(root / "report.json", "report_sha", pins)
    registration = read(root / "registration.json", "registration_sha", pins)
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and registration["same_day_jra_odds_in_input"] is False
        and registration["target_price_mutation_invariant"] is True
        and registration["sources"][str(Path(study.__file__).resolve())]
        == c.file_sha(study.__file__)
        and len(report["rounds"]) == len(study.HYPOTHESES),
        "TURF_TRANSPORT_TRAINING_STUDY",
    )
    parent = registration["source_training_sha"]
    layers = []
    for row in report["rounds"]:
        folder = root / f"round-{row['round']:02d}"
        result = read(folder / "report.json", "report_sha", pins)
        design = read(folder / "registration.json", "round_sha", pins)
        selected = read(folder / "selection.json", "selection_sha", pins)
        c.require(
            row["report_sha"] == result["report_sha"]
            and parent == row["prior_training_sha"] == design["initial_reference_sha"]
            and result["round_sha"] == design["round_sha"] == selected["round_sha"]
            and result["selection_sha"] == selected["selection_sha"],
            "TURF_TRANSPORT_TRAINING_ROUND_CHAIN",
        )
        flat._checked_file(
            folder / "predictions.parquet", result["predictions_sha"], pins
        )
        label = row["adopted_research_recipe"]
        if label is None:
            continue
        c.require(
            label == result["adopted_research_recipe"]
            and selected["nominees"] == [label]
            and all(
                s["all_three_improved"] for s in result["development"][label].values()
            )
            and all(
                s["all_three_improved"] for s in result["confirmation"][label].values()
            ),
            "TURF_TRANSPORT_TRAINING_ADMISSION",
        )
        parent = result["report_sha"]
        family, ridge, share = label.split("-")
        index = int(family == "interactions")
        layers.append(
            (
                {
                    "hypothesis": row["hypothesis"],
                    "feature_family": index,
                    "ridge": float(ridge),
                    "share": float(share),
                    "missing_indicators": design["missing_indicators"],
                    "model_report_sha": parent,
                    "trained_through": result["anchor_fits"][FIRST]["through"],
                    "weights": result["anchor_fits"][FIRST][f"{index}-{float(ridge)}"],
                },
                folder / "predictions.parquet",
                label,
            )
        )
    c.require(
        [layer[0]["hypothesis"] for layer in layers] == config["rounds"]
        and parent == report["logical_last_training_sha"],
        "TURF_TRANSPORT_TRAINING_PROMOTED_CHAIN",
    )
    return registration, report, layers


def _layout(rows):
    sizes = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    c.require(
        np.array_equal(rows.field_size.to_numpy(), np.repeat(sizes, sizes)),
        "TURF_TRANSPORT_TRAINING_INCOMPLETE_FIELD",
    )
    return SimpleNamespace(
        sizes=sizes,
        starts=starts,
        races=np.repeat(np.arange(len(sizes)), sizes),
        rows_by_size={
            n: starts[sizes == n, None] + np.arange(n) for n in np.unique(sizes)
        },
    )


def _features(rows, layout, base, layer):
    names = ("distance", "course_surface_count", *study.HYPOTHESES[layer["hypothesis"]])
    c.require(set(names) <= set(rows.columns), "TURF_TRANSPORT_TRAINING_CARD_SCHEMA")
    values = study._feature(
        rows, layout, layer["hypothesis"], base, layer["missing_indicators"]
    )[layer["feature_family"]]
    return study._swaps(layout, base, values)


def _apply(rows, probability, layers):
    layout = _layout(rows)
    for layer in layers:
        basis = _features(rows, layout, probability, layer)
        weights = np.asarray(layer["weights"], dtype=float)
        c.require(
            weights.shape == (basis.shape[2],)
            and np.isfinite(weights).all()
            and np.abs(weights).sum() <= study.L1_LIMIT + 1e-12,
            "TURF_TRANSPORT_TRAINING_COEFFICIENTS",
        )
        probability = probability + layer["share"] * np.einsum(
            "nkd,d->nk", basis, weights
        )
    c.require(
        np.isfinite(probability).all()
        and (probability >= -1e-12).all()
        and (probability <= 1 + 1e-12).all()
        and (np.diff(probability, axis=1) >= -1e-12).all()
        and np.allclose(
            np.add.reduceat(probability, layout.starts, axis=0),
            [1, 2, 3],
            atol=1e-9,
            rtol=0,
        ),
        "TURF_TRANSPORT_TRAINING_PROBABILITIES",
    )
    return probability


def predict(rows, bundle, foundation_bundle=None):
    """Predict complete turf fields using the signed half-year model pair and transport layer."""
    selected = policy()
    bundle = Path(bundle)
    read = flat.production._doc
    report = read(bundle / "report.json", "report_sha", {})
    reg = read(bundle / "registration.json", "registration_sha", {})
    source = (
        Path(foundation_bundle)
        if foundation_bundle
        else bundle.parent / selected["foundation"]
    )
    parent = read(source / "report.json", "report_sha", {})
    c.require(
        report["registration_sha"] == reg["registration_sha"]
        and reg["policy"] == selected
        and parent["report_sha"] == reg["foundation_report_sha"]
        and not rows.empty
        and rows.track_code.eq(selected["track_code"]).all()
        and rows.race_date.ge(reg["period"]["anchor"]).all()
        and rows.race_date.lt(reg["period"]["next_anchor"]).all(),
        "TURF_TRANSPORT_TRAINING_INFERENCE_CONTRACT",
    )
    coefficients = flat._checked_file(
        bundle / "transport.json", report["coefficients_sha"], {}
    )
    order = flat._order(rows)
    baseline = original.predict(order, source)
    pd.testing.assert_frame_equal(order[KEYS], baseline[KEYS])
    values = _apply(
        order, baseline[HEADS].to_numpy(float), c.read(coefficients)["layers"]
    )
    return order[KEYS].assign(**dict(zip(HEADS, values.T, strict=True)))


def _first_saved(pins):
    rival = study.warmup.rival
    rows, saved, form, archive, manifest, _, _, _ = flat._inputs(pins)
    del rows
    _, controls = flat.production.load(pins)
    saved, references = flat._clock_morning(saved, controls, form, archive, manifest)
    saved = saved.loc[saved.track_code.eq(1)]
    day = date.fromisoformat(saved.race_date.min()) - timedelta(days=600)
    columns = list(dict.fromkeys([*KEYS, *rival.style.RAW]))
    raw_path = flat.refinement.RELEASE / "form.parquet"
    trace = flat.production._doc(
        rival.OUT / "registration.json", "registration_sha", pins
    )
    flat._checked_file(raw_path, trace["source_files"][str(raw_path)], pins)
    historical = pd.read_parquet(
        raw_path,
        columns=columns,
        filters=[("track_code", "==", 1), ("race_date", ">=", day.isoformat())],
    )
    parts = []
    for stamp, field in saved.groupby("race_date", sort=False):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        latest = date.fromisoformat(stamp) - timedelta(days=rival.LAG)
        members = rival.publisher._recent(latest, cutoff)
        provenance = [rival.publisher.morning.reference(m) for m in members]
        c.require(
            provenance == references["turf"][stamp]["formal_sed"],
            "TURF_TRANSPORT_TRAINING_CLOCK_SOURCES",
        )
        pieces = [
            historical.loc[
                historical.race_date.between(
                    (date.fromisoformat(stamp) - timedelta(days=600)).isoformat(),
                    latest.isoformat(),
                )
            ]
        ]
        pieces.extend(rival.publisher._result_fields(m)[0][columns] for m in members)
        parts.append(rival._project(field, pd.concat(pieces, ignore_index=True)))
    enhanced = pd.concat(parts, ignore_index=True)
    path = flat.SOURCE / "morning-replay/morning-features.parquet"
    allow = [
        name
        for name in (
            "distance",
            "course_surface_count",
            *study.HYPOTHESES["course_and_distance"],
        )
        if name not in enhanced
    ]
    if allow:
        card = pd.read_parquet(path, columns=[*KEYS, *allow])
        enhanced = flat._join(enhanced, card, allow)
    return enhanced


def _future_fit(packet, layer, rules, pins):
    reg = flat.production._doc(packet, "history_sha", pins)
    c.require(
        reg["schema"] == "stable-turf-transport-history-v1"
        and reg["source"] == "JRDB"
        and reg["foundation_recipe"] == original.policy()["id"]
        and reg["forward_predictions"] is True
        and reg["same_day_jra_odds_in_input"] is False
        and reg["covered_through"] >= rules["results_through"],
        "TURF_TRANSPORT_TRAINING_HISTORY_CONTRACT",
    )
    item = reg["table"]
    path = flat._checked_file(packet.parent / item["path"], item["sha256"], pins)
    keys = [
        *KEYS,
        *HEADS,
        "win",
        "top2",
        "top3",
        "place",
        "place_training_eligible",
        "field_size",
        "prediction_anchor",
    ]
    columns = list(
        dict.fromkeys(
            (
                *keys,
                "distance",
                "course_surface_count",
                *study.HYPOTHESES[layer["hypothesis"]],
            )
        )
    )
    rows = pd.read_parquet(
        path, columns=columns, filters=[("race_date", "<=", rules["results_through"])]
    )
    c.require(
        not rows.empty
        and rows.prediction_anchor.le(rows.race_date).all()
        and rows.prediction_anchor.str[-5:].isin(("01-01", "07-01")).all(),
        "TURF_TRANSPORT_TRAINING_FORWARD_HISTORY",
    )
    panel = flat.p.Panel(rows)
    layout = _layout(panel.rows)
    past = _features(panel.rows, layout, panel.p, layer)
    gradient, curvature = study._terms(panel, panel.p, past)
    weights = study._coefficients(gradient, curvature, layer["ridge"])
    return {
        **layer,
        "weights": weights.tolist(),
        "trained_through": str(panel.days[-1]),
    }


@threadpool_limits.wrap(limits=1)
def run(day, output, history_packet=None, foundation_bundle=None):
    selected = policy()
    schedule = train.policy()
    rules = train.period(day, schedule)
    c.require(
        date.fromisoformat(rules["anchor"])
        <= datetime.now(ZoneInfo(schedule["timezone"])).date(),
        "TURF_TRANSPORT_TRAINING_FUTURE_ANCHOR",
    )
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, CONFIG, original.__file__, study.__file__)
    }
    registered, proof, layers = _proof(pins, selected)
    source = (
        foundation_bundle or train.OUTPUT / rules["anchor"] / selected["foundation"]
    )
    read = flat.production._doc
    parent = read(source / "report.json", "report_sha", pins)
    parent_reg = read(source / "registration.json", "registration_sha", pins)
    c.require(
        parent["registration_sha"] == parent_reg["registration_sha"]
        and parent_reg["period"] == rules
        and parent["recipe"] == selected["foundation"],
        "TURF_TRANSPORT_TRAINING_FOUNDATION",
    )
    for relative, checksum in parent["files"].items():
        flat._checked_file(source / relative, checksum, pins)
    recipes = [layer for layer, _, _ in layers]
    races = 0
    if rules["anchor"] == FIRST:
        c.require(
            registered["source_training_sha"] == parent["report_sha"],
            "TURF_TRANSPORT_TRAINING_FIRST_FOUNDATION",
        )
        saved = _first_saved(pins)
        base = original.predict(saved, source)[HEADS].to_numpy(float)
        candidate = _apply(saved, base, recipes)
        _, path, recipe = layers[-1]
        target = [f"{recipe}:{head}" for head in HEADS]
        known = pd.read_parquet(
            path, columns=[*KEYS, *target], filters=[("period", "==", "morning")]
        )
        expected = flat._join(saved[KEYS], known, target)[target].to_numpy(float)
        np.testing.assert_array_equal(candidate, expected)
        altered = saved.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
        pb = original.predict(altered, source)[HEADS].to_numpy(float)
        np.testing.assert_array_equal(candidate, _apply(altered, pb, recipes))
        races = int(saved.race_id.nunique())
    else:
        c.require(
            history_packet is not None and len(recipes) == 1,
            "TURF_TRANSPORT_TRAINING_FORWARD_HISTORY_REQUIRED",
        )
        recipes = [_future_fit(history_packet, recipes[0], rules, pins)]
    store = ArtifactStore(output.resolve())
    sign = c.seal(
        {
            "period": rules,
            "policy": selected,
            "inputs": pins,
            "foundation_report_sha": parent["report_sha"],
            "goal_study_sha": proof["report_sha"],
            "same_day_jra_odds_in_input": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", sign)
    coefficient_file = store.write_json("transport.json", {"layers": recipes})
    report = c.seal(
        {
            "registration_sha": sign["registration_sha"],
            "recipe": selected["id"],
            "status": "training_recipe_adopted",
            "serving_activation": False,
            "saved_morning_replay_races": races,
            "coefficients_sha": c.file_sha(coefficient_file),
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo("Asia/Tokyo")).date(),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--foundation-bundle", type=Path)
    parser.add_argument("--history-inputs", type=Path)
    args = parser.parse_args()
    config = policy()
    rules = train.period(args.date, train.policy())
    output = args.output or train.OUTPUT / rules["anchor"] / config["id"]
    if args.command == "plan":
        print(
            json.dumps({**rules, **config, "output": str(output)}, ensure_ascii=False)
        )
    else:
        print(
            run(args.date, output, args.history_inputs, args.foundation_bundle),
            flush=True,
        )


if __name__ == "__main__":
    main()
