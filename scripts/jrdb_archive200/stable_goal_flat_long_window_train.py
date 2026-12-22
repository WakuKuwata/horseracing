"""Walk-forward refits and native morning replay for earlier JRDB training starts."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_replay as replay
from . import stable_goal_availability_train as training
from . import stable_goal_flat_long_window_inputs as origin

c, flat, parent = training.c, training.flat, training.parent
KEYS, HEADS, LABELS = training.KEYS, training.HEADS, training.LABELS
OUT = origin.OUT.with_name("stable-goal-flat-long-window-20261205-v3")
ARMS, CURRENT = tuple(origin.STARTS), "current_2016"
SURFACES = training.SURFACES
VIEWS = ("archive_full", "original_morning")
PUBLIC = replay.PUBLIC


def _score(table, *, turf_v4=None, stage="raw", native=False):
    selection = {
        arm: {f"{stage}_{arm}_{head}": f"{arm}_{head}" for head in HEADS}
        for arm in (PUBLIC, *ARMS)
    }
    cleaned = table.rename(
        columns={k: v for names in selection.values() for k, v in names.items()}
    )
    result = {"vs_current": training.measure(cleaned, reference=CURRENT, arms=ARMS)}
    if native:
        result["vs_public_v16"] = training.measure(cleaned, reference=PUBLIC, arms=ARMS)
    if turf_v4 is not None:
        merged = cleaned.merge(turf_v4, on=KEYS, validate="one_to_one")
        expected, observed = (
            cleaned.groupby("race_id").size(),
            merged.groupby("race_id").size(),
        )
        eligible = observed.index[observed.eq(expected.reindex(observed.index))]
        tape = flat._order(merged.loc[merged.race_id.isin(eligible)])
        c.require(len(tape) == len(cleaned), "GOAL_LONG_WINDOW_MATCHED_TURF_V4")
        result["vs_turf_v4"] = training.measure(tape, reference="v4", arms=ARMS)
    return result


def _predict(target, surface, models):
    outputs = {}
    for name, fitted in models.items():
        forecast = training._predict(target, fitted, surface)
        pd.testing.assert_frame_equal(forecast[KEYS], target[KEYS], check_dtype=False)
        outputs[name] = forecast
    return outputs


def _model_inputs(store, plan, pins):
    past = flat.production._doc(store.root / "older-inputs.json", "input_sha", pins)
    c.require(
        past["registration_sha"] == plan["registration_sha"]
        and not past["verified_2016_parity"]["columns_with_changes"]
        and past["minimum_result_lag_days"] == 7
        and not past["same_day_market_filtered"]
        and not past["same_day_market_predictor"],
        "GOAL_LONG_WINDOW_REFIT_SOURCE",
    )
    modern = flat.production._doc(origin.recent.OUT / "inputs.json", "inputs_sha", pins)
    c.require(
        modern["inputs_sha"] == plan["candidate_prepared_morning_source"],
        "GOAL_LONG_WINDOW_EVAL_SOURCE",
    )
    old = origin.recent._checked(
        store.root,
        "older-training.parquet",
        past["paths"]["older-training.parquet"],
        pins,
    )
    current = origin.recent._checked(
        origin.recent.OUT,
        "training_full.parquet",
        modern["files"]["training_full.parquet"],
        pins,
    )
    c.require(
        list(old.columns) == list(current.columns)
        and old.race_date.max() < current.race_date.min()
        and old.race_date.min().startswith("2007")
        and current.race_date.min().startswith("2016"),
        "GOAL_LONG_WINDOW_SPLIT",
    )
    all_rows = flat._order(pd.concat([old, current], ignore_index=True))
    c.require(not all_rows.duplicated(KEYS).any(), "GOAL_LONG_WINDOW_DUPLICATES")
    targets = {
        f"{surface}_{view}": origin.recent._checked(
            origin.recent.OUT,
            f"{surface}_{view}.parquet",
            modern["files"][f"{surface}_{view}.parquet"],
            pins,
        )
        for surface in SURFACES
        for view in VIEWS
    }
    return all_rows, targets, past, modern


@threadpool_limits.wrap(limits=1)
def train(output):
    store = ArtifactStore(output.resolve())
    read = flat.production._doc
    pins = {
        str(Path(p).resolve()): c.file_sha(p)
        for p in (__file__, origin.__file__, training.__file__, parent.train.__file__)
    }
    source = ArtifactStore(origin.OUT)
    plan = read(source.root / "registration.json", "registration_sha", pins)
    c.require(plan["starts"] == origin.STARTS, "GOAL_LONG_WINDOW_CHANGED_RULE")
    rows, targets, old, modern = _model_inputs(source, plan, pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    teacher = flat.refinement.RELEASE / "form.parquet"
    signed = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, signed["files"][teacher.name], pins)
    incumbent = parent.earlier._models(pins)
    v4 = training._turf_v4_history(pins)
    register = c.seal(
        {
            "study": plan["registration_sha"],
            "training_projection": old["input_sha"],
            "evaluation_projection": modern["inputs_sha"],
            "candidates": origin.STARTS,
            "folds": plan["folds"],
            "same_training_recipes": "Turf fixed small-leaves and dirt fixed equal small-leaves/finish-margin, unmodified calibration.",
            "selection": "Frozen alternatives, reused established historical windows. Saved authentic observations are already used for earlier studies.",
            "same_day_jra_odds": False,
            "files": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("fit-registration.json", register)
    historic, reports = {name: [] for name in targets}, {}
    folds = register["folds"]
    for rules in (folds[-1], *folds[:-1]):
        anchor = rules["anchor"]
        models, receipts = {CURRENT: incumbent[anchor]}, {}
        for arm in ARMS[1:]:
            settings = {
                **config,
                "history_from": {**config["history_from"], "flat": origin.STARTS[arm]},
            }
            pool = flat._order(rows.loc[rows.race_date.ge(origin.STARTS[arm])])
            through = rows.race_date.max()
            before = parent.train._split(rows, "flat", rules, settings, through)
            after = parent.train._split(pool, "flat", rules, settings, through)
            for old, current in zip(before, after, strict=True):
                pd.testing.assert_frame_equal(
                    old[KEYS].reset_index(drop=True),
                    current[KEYS].reset_index(drop=True),
                    check_dtype=False,
                )
            fits, evidence = training._fit(
                pool, rules, contract, settings, date.fromisoformat(anchor), pins
            )
            evidence["models"] = parent._weights_files(
                store,
                anchor,
                arm,
                {k: ([model], spec) for k, (model, spec) in fits.items()},
            )
            evidence["fit_history_start"] = origin.STARTS[arm]
            models[arm], receipts[arm] = fits, evidence
            print(
                anchor, arm, evidence["training_rows"], "rows, two models", flush=True
            )
        records = {}
        for cohort, dataset in targets.items():
            side = cohort.split("_", 1)[0]
            part = training._rows_for_fold(dataset, rules)
            if part.empty:
                continue
            forecast = _predict(part, side, models)
            if cohort.endswith("original_morning"):
                quoted = _predict(part.assign(**parent.ODDS_PROBES), side, models)
                for arm in ARMS:
                    pd.testing.assert_frame_equal(
                        forecast[arm], quoted[arm], check_exact=True
                    )
            fields = part[[*KEYS, *LABELS]].assign(
                **{
                    f"{arm}_{head}": forecast[arm][head].to_numpy()
                    for arm in ARMS
                    for head in HEADS
                }
            )
            historic[cohort].append(fields)
            records[cohort] = {"races": int(part.race_id.nunique()), "rows": len(part)}
        reports[anchor] = c.seal(
            {
                "fit_registration": register["registration_sha"],
                "calibration": rules,
                "training": receipts,
                "scores": records,
            },
            "fold_sha",
        )
        store.write_json(f"folds/{anchor}/receipt.json", reports[anchor])

    outputs, scored = {}, {}
    for cohort, pieces in historic.items():
        all_cards = flat._order(pd.concat(pieces, ignore_index=True))
        c.require(
            all_cards.race_id.nunique() == modern["counts"][cohort]["races"]
            and len(all_cards) == len(targets[cohort])
            and not all_cards.duplicated(KEYS).any(),
            "GOAL_LONG_WINDOW_EVAL_CENSUS",
        )
        filename = store.write_parquet(f"{cohort}.parquet", all_cards)
        outputs[filename.name] = c.file_sha(filename)
        scored[cohort] = _score(
            all_cards, turf_v4=v4 if cohort == "turf_archive_full" else None
        )
        scored[cohort]["by_fold"] = {
            rules["anchor"]: _score(subset)
            for rules in folds
            if not (subset := training._rows_for_fold(all_cards, rules)).empty
        }
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "fits": 2 * (len(ARMS) - 1) * len(folds),
                "folds": reports,
                "scores": scored,
                "files": outputs,
                "same_day_quotes_mutation_bitwise": True,
                "previously_used_evaluation_dates": True,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


def _raw_native_input(store, report, pins):
    result = []
    for surface, track in SURFACES.items():
        key = f"{surface}_original_morning.parquet"
        rows = origin.recent._checked(store.root, key, report["files"][key], pins)
        result.append(rows.assign(track_code=track))
    return flat._order(pd.concat(result, ignore_index=True))


@threadpool_limits.wrap(limits=1)
def native(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(p).resolve()): c.file_sha(p) for p in (__file__, replay.__file__)}
    read = flat.production._doc
    report = read(store.root / "raw-report.json", "report_sha", pins)
    reg = read(store.root / "fit-registration.json", "registration_sha", pins)
    c.require(
        report["registration_sha"] == reg["registration_sha"]
        and report["same_day_quotes_mutation_bitwise"],
        "GOAL_LONG_WINDOW_NATIVE_LINEAGE",
    )
    target = _raw_native_input(store, report, pins)
    earlier, frozen, v4 = replay._witnesses(pins)
    release, receipt = flat.production._active(pins)
    now = datetime.now(UTC)
    upstream = replay.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        earlier["active_graph"] == release["release_sha"]
        and upstream["release_sha"] == release["turf_connection_release_sha"],
        "GOAL_LONG_WINDOW_NATIVE_GRAPH",
    )
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    pins[str(flat.MORNING)] = c.file_sha(flat.MORNING)
    originals = replay.REPLAY._morning_raw(manifest, sorted(target.race_date.unique()))
    receipt = c.seal(
        {
            "raw_report_sha": report["report_sha"],
            "public_release": release["release_sha"],
            "public_activation_receipt": receipt["receipt_sha"],
            "files": dict(pins),
            "authentic_reused_dates": sorted(target.race_date.unique()),
        },
        "registration_sha",
    )
    store.write_json("native-registration.json", receipt)

    outputs, proofs = [], {}
    for stamp, fields in target.groupby("race_date", sort=True):
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        plain, corrected, proof = replay._day(
            fields,
            date.fromisoformat(stamp),
            cutoff,
            originals[stamp],
            release,
            upstream,
            now,
            arms=ARMS,
        )
        frame = fields[[*KEYS, *LABELS, "track_code"]].reset_index(drop=True)
        for stage, records in (("raw", plain), ("corrected", corrected)):
            for arm, forecast in records.items():
                ordered = flat._join(frame[KEYS], forecast, HEADS)
                if arm == PUBLIC:
                    replay._assert_witness(
                        ordered, flat._join(frame[KEYS], frozen[stage], HEADS)
                    )
                for head in HEADS:
                    frame[f"{stage}_{arm}_{head}"] = ordered[head].to_numpy()
        proofs[stamp] = proof
        outputs.append(frame)
        print(
            stamp,
            frame.race_id.nunique(),
            "exact native v16 and all quote probes",
            flush=True,
        )

    full = flat._order(pd.concat(outputs, ignore_index=True))
    tape = store.write_parquet("native-predictions.parquet", full)
    scores = {}
    for stage in ("raw", "corrected"):
        names = {f"repaired_{stage}_v4_{head}": f"v4_{head}" for head in HEADS}
        scores[stage] = {
            side: _score(
                full.loc[full.track_code.eq(track)],
                stage=stage,
                native=True,
                turf_v4=v4[[*KEYS, *names]].rename(columns=names)
                if side == "turf"
                else None,
            )
            for side, track in SURFACES.items()
        }
    return store.write_json(
        "native-report.json",
        c.seal(
            {
                "registration_sha": receipt["registration_sha"],
                "scores": scores,
                "proofs": proofs,
                "no_same_day_jra_quote_sensitivity": True,
                "new_independent_dates": [],
                "serving_changed": False,
                "files": {tape.name: c.file_sha(tape)},
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print((train if args.stage == "train" else native)(args.output), flush=True)
