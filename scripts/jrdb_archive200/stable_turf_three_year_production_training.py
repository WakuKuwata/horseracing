"""Train the adopted odds-free turf v4 layers on each January and July anchor."""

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

from . import stable_turf_campaign_shadow as native
from . import stable_turf_three_year_cycles as study

prior, flat, c = study.prior, study.flat, study.c
train, v3 = prior.train, prior.admitted
KEYS, HEADS, LABELS = prior.KEYS, prior.HEADS, prior.LABELS
CONFIG = c.ROOT / "config/stable-turf-three-year-training.json"
FIRST = v3.FIRST


def policy():
    found = c.read(CONFIG)
    c.require(
        found["schema"] == "stable-turf-three-year-training-v1"
        and found["id"] == "rival-context-three-year-v4"
        and found["track_code"] == 1
        and found["foundation"] == v3.policy()["id"]
        and found["study"] == study.OUT.name
        and found["rounds"] == [15, 35, 36, 37, 45, 47, 53, 57, 63, 64, 86],
        "TURF_V4_TRAINING_POLICY",
    )
    return found


def _evidence(pins):
    read = flat.production._doc
    directory = study.OUT
    contract = read(directory / "registration.json", "study_sha", pins)
    locked = read(directory / "locked-chain.json", "lock_sha", pins)
    report = read(directory / "report.json", "report_sha", pins)
    source = read(study.inputs.OUT / "report.json", "report_sha", pins)
    c.require(
        report["lock_sha"] == locked["lock_sha"]
        and locked["study_sha"] == contract["study_sha"]
        and contract["inputs_report_sha"] == source["report_sha"]
        and contract["same_day_jra_odds_used"] is False
        and report["training_recipe_candidate"] is True
        and report["complete_turf_coverage"] is True
        and report["rounds_completed"] == len(locked["rounds"]) == 100
        and locked["promoted_rounds"] == policy()["rounds"]
        and all(
            item["all_three"] for item in report["comparison_to_current_v3"].values()
        )
        and report["saved_morning"]["all_three"],
        "TURF_V4_TRAINING_PROMOTION_EVIDENCE",
    )
    result = []
    for published in locked["rounds"]:
        index = published["round"]
        folder = directory / f"round-{index:03d}"
        design = read(folder / "registration.json", "round_sha", pins)
        selected = read(folder / "selection.json", "selection_sha", pins)
        receipt = read(folder / "report.json", "report_sha", pins)
        c.require(
            receipt["report_sha"] == published["report_sha"]
            and receipt["round_sha"] == design["round_sha"]
            and selected["selection_sha"] == receipt["selection_sha"]
            and selected["round_sha"] == receipt["round_sha"],
            "TURF_V4_TRAINING_ROUND_EVIDENCE",
        )
        if index not in locked["promoted_rounds"]:
            continue
        model = flat._checked_file(folder / "models.json", receipt["model_sha"], pins)
        prior_outputs = flat._checked_file(
            folder / "adopted.parquet", receipt["forecast_sha"], pins
        )
        artifact = c.read(model)
        c.require(
            artifact["selection"] == receipt["working_adoption"] == selected["nominee"],
            "TURF_V4_TRAINING_ADOPTED_ROUND",
        )
        result.append(
            (
                {
                    "round": index,
                    "group": design["hypothesis"],
                    "method": design["method"],
                    "option": artifact["selection"],
                    "fit": artifact["parameters"][FIRST],
                },
                prior_outputs,
            )
        )
    predictions = flat._checked_file(
        directory / "frozen-candidate.parquet", report["forecast_sha"], pins
    )
    return report, source, result, predictions


def _fit(panel, x, layer):
    method = layer["method"]
    ridge, _ = layer["option"]
    through = str(panel.days[-1])
    if method.endswith("tree"):
        return {
            "kind": "tree",
            "through": through,
            "weights": prior._tree_fit(panel, x).model_to_string(),
        }
    if method.endswith("exchange"):
        weights = prior._exchange_fit(
            panel, prior.old._swaps(panel, panel.p, x), method, ridge
        )
        return {
            "kind": "exchange",
            "through": through,
            "weights": {str(ridge): weights.tolist()},
        }
    return {
        "kind": "ridge",
        "through": through,
        "weights": {str(ridge): prior._slot_fit(panel, x, ridge).tolist()},
    }


def _apply(cards, base, layers):
    probability = np.asarray(base, float)
    for layer in layers:
        panel = native.Field(cards, probability)
        x = study._basis(cards, panel, layer["group"], layer["method"])
        ridge, share = layer["option"]
        fit = layer["fit"]
        if fit["kind"] == "exchange":
            design = prior.old._swaps(panel, probability, x)
            offset = np.einsum(
                "nkd,d->nk", design, np.asarray(fit["weights"][str(ridge)])
            )
            probability = probability + share * offset
        elif fit["kind"] == "tree":
            estimator = lgb.Booster(model_str=fit["weights"])
            shift = (
                estimator.predict(prior._tree_design(x), num_threads=1)
                .reshape(-1, 4)
                .clip(-0.12, 0.12)
            )
            probability = panel._balanced(share * shift)
        else:
            weights = np.asarray(fit["weights"][str(ridge)])
            probability = panel._balanced(share * (x @ weights.T).clip(-0.20, 0.20))
        panel.check(probability)
    return probability


def _admission_replay(source, recipes, predictions, rules, pins):
    tested = flat.production._table(
        study.inputs.OUT / "all-targets.parquet",
        source["files"]["all-targets.parquet"],
        pins,
    )
    training = flat.production._table(
        study.inputs.OUT / "training-warmup.parquet",
        source["files"]["training-warmup.parquet"],
        pins,
    )
    rows = flat._order(pd.concat((training, tested), ignore_index=True))
    layout, eligible = study._layout_labels(rows)
    sample = rows.race_date.le(rules["results_through"]).to_numpy() & eligible
    base = rows[HEADS].to_numpy(float)
    final_fits = []
    for layer, previous_after in recipes:
        full = prior._panel(layout, base)
        x = study._basis(rows, full, layer["group"], layer["method"])
        earlier = flat.p.Panel(full.rows.loc[sample])
        fit = _fit(earlier, x[sample], layer)
        # For the original exchange, zeroing excluded tie rows before rebuilding the
        # basis is algebraically identical because fields are allocated together.
        c.require(
            fit["through"] == layer["fit"]["through"], "TURF_V4_TRAINING_REFIT_BOUNDARY"
        )
        for name, replayed in fit["weights"].items():
            np.testing.assert_allclose(
                replayed, layer["fit"]["weights"][name], atol=5e-15, rtol=0
            )
        final_fits.append(
            layer
        )  # exact signed recipe accepted after reproducibility check
        base = flat._join(rows[KEYS], pd.read_parquet(previous_after), HEADS)[
            HEADS
        ].to_numpy(float)
    morning = tested.loc[tested.source.eq("saved_morning_original")]
    probability = morning[HEADS].to_numpy(float)
    candidate = _apply(morning, probability, final_fits)
    names = [f"candidate_{name}" for name in HEADS]
    expected = flat._join(morning[KEYS], pd.read_parquet(predictions), names)[
        names
    ].to_numpy(float)
    np.testing.assert_allclose(candidate, expected, atol=2e-12, rtol=0)
    dirty = morning.assign(**train.hurdle.baseline.deployed.PRICE_MUTATION)
    np.testing.assert_array_equal(candidate, _apply(dirty, probability, final_fits))
    return (
        final_fits,
        int(morning.race_id.nunique()),
        float(np.abs(candidate - expected).max()),
    )


def _new_half(history, recipes, rules, pins):
    report = flat.production._doc(history, "history_sha", pins)
    c.require(
        report["schema"] == "stable-turf-v4-forward-history-v1"
        and report["source"] == "JRDB"
        and report["foundation"] == v3.policy()["id"]
        and report["forward_predicted"] is True
        and report["same_day_jra_odds_used"] is False
        and report["covered_through"] >= rules["results_through"],
        "TURF_V4_TRAINING_NEW_HALF_HISTORY",
    )
    for evidence in report["upstream"]:
        flat._checked_file(history.parent / evidence["path"], evidence["sha256"], pins)
    item = report["table"]
    path = flat._checked_file(history.parent / item["path"], item["sha256"], pins)
    rows = flat._order(
        pd.read_parquet(
            path,
            columns=[*KEYS, *LABELS, *HEADS, *study.CARD, "prediction_anchor"],
            filters=[("race_date", "<=", rules["results_through"])],
        )
    )
    expected = rows.race_date.str[:4] + np.where(
        rows.race_date.str[5:7].lt("07"), "-01-01", "-07-01"
    )
    c.require(
        rows.race_date.min()[:4] == "2022"
        and rows.prediction_anchor.eq(expected).all(),
        "TURF_V4_TRAINING_NEW_HALF_OOS",
    )
    layout, legal = study._layout_labels(rows)
    parent = prior._panel(layout, rows[HEADS].to_numpy(float))
    years = sorted(set(rows.race_date.str[:4]) - {"2022"})
    windows = {
        stamp: (learn & legal, predict)
        for stamp, (learn, predict) in prior._periods(parent, years).items()
        if predict.any()
    }
    final = []
    for model, _ in recipes:
        x = study._basis(rows, parent, model["group"], model["method"])
        fitted = _fit(flat.p.Panel(parent.rows.loc[legal]), x[legal], model)
        final.append({**model, "fit": fitted})
        option = tuple(model["option"])
        points, _ = prior._fit_step(parent, x, model["method"], (option,), windows)
        parent = prior._panel(layout, points[option])
    return final


def predict(rows, model, foundation=None):
    model = Path(model)
    pins = {}
    read = flat.production._doc
    registration = read(model / "registration.json", "registration_sha", pins)
    report = read(model / "report.json", "report_sha", pins)
    conf = policy()
    foundation = (
        Path(foundation)
        if foundation is not None
        else model.parent / conf["foundation"]
    )
    previous = read(foundation / "report.json", "report_sha", pins)
    bounds = registration["period"]
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and registration["policy"] == conf
        and registration["foundation_report_sha"] == previous["report_sha"]
        and rows.track_code.eq(1).all()
        and rows.race_date.ge(bounds["anchor"]).all()
        and rows.race_date.lt(bounds["next_anchor"]).all()
        and set(study.CARD) <= set(rows.columns),
        "TURF_V4_INFERENCE_CONTRACT",
    )
    card = flat._order(rows)
    probability = v3.predict(card, foundation)
    pd.testing.assert_frame_equal(card[KEYS], probability[KEYS], check_dtype=False)
    payload = c.read(
        flat._checked_file(model / "layers.json", report["coefficients_sha"], pins)
    )
    result = _apply(card, probability[HEADS].to_numpy(float), payload["layers"])
    return card[KEYS].assign(**dict(zip(HEADS, result.T, strict=True)))


@threadpool_limits.wrap(limits=1)
def train_half(day, output, history=None, foundation=None):
    conf = policy()
    schedule = train.policy()
    rules = train.period(day, schedule)
    c.require(
        date.fromisoformat(rules["anchor"])
        <= datetime.now(ZoneInfo(schedule["timezone"])).date(),
        "TURF_V4_TRAINING_FUTURE",
    )
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, CONFIG, study.__file__, v3.__file__)
    }
    research, source, recipes, predictions = _evidence(pins)
    foundation = foundation or train.OUTPUT / rules["anchor"] / conf["foundation"]
    read = flat.production._doc
    base = read(foundation / "report.json", "report_sha", pins)
    expected = read(foundation / "registration.json", "registration_sha", pins)
    c.require(
        base["registration_sha"] == expected["registration_sha"]
        and expected["period"] == rules
        and base["recipe"] == conf["foundation"],
        "TURF_V4_TRAINING_FOUNDATION",
    )
    for name, digest in base.get("files", {}).items():
        flat._checked_file(foundation / name, digest, pins)
    flat._checked_file(foundation / "transport.json", base["coefficients_sha"], pins)
    if rules["anchor"] == FIRST:
        c.require(
            base["report_sha"] == source["v3_model_sha"],
            "TURF_V4_TRAINING_FIRST_ANCHOR_PARENT",
        )
        layers, races, error = _admission_replay(
            source, recipes, predictions, rules, pins
        )
    else:
        c.require(history is not None, "TURF_V4_TRAINING_FORWARD_HISTORY_REQUIRED")
        layers, races, error = _new_half(history, recipes, rules, pins), 0, None
    c.require(
        all(x["fit"]["through"] <= rules["results_through"] for x in layers),
        "TURF_V4_TRAINING_OUTCOME_TIMING",
    )
    store = ArtifactStore(output.resolve())
    reg = c.seal(
        {
            "policy": conf,
            "period": rules,
            "inputs": pins,
            "foundation_report_sha": base["report_sha"],
            "study_report_sha": research["report_sha"],
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", reg)
    payload = store.write_json("layers.json", {"layers": layers})
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": reg["registration_sha"],
                "recipe": conf["id"],
                "coefficients_sha": c.file_sha(payload),
                "status": "training_recipe_adopted",
                "refitted_layers": len(layers),
                "saved_morning_replay_races": races,
                "saved_morning_max_roundoff": error,
                "saved_morning_odds_mutation_bitwise": races > 0,
                "serving_activation": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train"))
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=datetime.now(ZoneInfo("Asia/Tokyo")).date(),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history-inputs", type=Path)
    parser.add_argument("--foundation-bundle", type=Path)
    args = parser.parse_args()
    selected = policy()
    rules = train.period(args.date, train.policy())
    output = args.output or train.OUTPUT / rules["anchor"] / selected["id"]
    if args.command == "plan":
        print(
            json.dumps({**rules, **selected, "output": str(output)}, ensure_ascii=False)
        )
    else:
        print(
            train_half(args.date, output, args.history_inputs, args.foundation_bundle),
            flush=True,
        )


if __name__ == "__main__":
    main()
