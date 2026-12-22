"""Refit the dirt mixture using authenticated pre-race start forecasts."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.kyi import LAYOUT
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as fitting
from . import stable_goal_flat_candidate_replay as replay

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = fitting.OUT.with_name("stable-goal-dirt-kyi-start-20261205-v1")
ARMS = ("current", "kyi_start_raw", "kyi_start_neighbors")
RAW = ("start_index", "deokure_rate")
CONTEXT = (
    "start_index_relative",
    "deokure_rate_relative",
    "neighbor_start_index",
    "neighbor_deokure_rate",
)
SOURCE = {field.name: field for field in LAYOUT.fields if field.name in RAW}
SOURCE_COLUMNS = {name: [field.start, field.length] for name, field in SOURCE.items()}
BACKFILL = fitting.projection.backfill
DOC = "https://jrdb.com/manual/race-prediction/indices"


def _source_rows(member, races):
    records, rejected, _ = split_records(member.raw, LAYOUT.record_length - 2)
    c.require(not rejected, "GOAL_KYI_START_FRAMING")
    rows = []
    for line, _, raw in records:
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None or rid not in races:
            continue
        number = int(raw[8:10])
        horse = horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=member.day.year
        )
        values = tuple(decode_field(raw, SOURCE[name], line) for name in RAW)
        rows.append((member.day.isoformat(), rid, horse, number, *values))
    frame = pd.DataFrame(rows, columns=[*KEYS, *RAW])
    c.require(
        not frame.duplicated(["race_id", "horse_number"]).any(),
        "GOAL_KYI_START_FIELD_IDENTITY",
    )
    frame = frame.astype(dict.fromkeys(RAW, float))
    frame["deokure_rate"] = frame.deokure_rate.where(frame.deokure_rate.between(0, 100))
    medians = frame.groupby("race_id", sort=False)[list(RAW)].transform("median")
    frame = frame.assign(
        **{f"{name}_relative": frame[name] - medians[name] for name in RAW}
    )
    neighbors = frame.set_index(["race_id", "horse_number"])[list(RAW)]
    near = []
    for shift in (-1, 1):
        index = pd.MultiIndex.from_arrays((frame.race_id, frame.horse_number + shift))
        near.append(neighbors.reindex(index).reset_index(drop=True))
    expected = pd.concat(near).groupby(level=0, sort=True).mean()
    return frame.assign(**{f"neighbor_{name}": expected[name] for name in RAW})


def _read_original(day, groups, members, manifest):
    cutoff = datetime.fromisoformat(manifest["days"][day.isoformat()]["cutoff"])
    member = members[day.isoformat()]["KYI"]
    c.require(
        BACKFILL.morning.available(member) <= cutoff, "GOAL_KYI_START_AFTER_CUTOFF"
    )
    detail = BACKFILL.morning.reference(member)
    return flat._join(
        groups, _source_rows(member, set(groups.race_id)), [*RAW, *CONTEXT]
    ), detail


def _roles(source, pins):
    table = flat.production._table
    return {
        name: table(
            fitting.OUT / f"{name}.parquet", source["files"][f"{name}.parquet"], pins
        )
        for name in ("training_full", "dirt_archive_full", "dirt_original_morning")
    }


def prepare(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, BACKFILL.__file__)
    }
    read = flat.production._doc
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    role = _roles(source, pins)
    keys = pd.concat(
        [role[name][KEYS] for name in ("training_full", "dirt_archive_full")],
        ignore_index=True,
    ).drop_duplicates()
    archive = BACKFILL.Archive(pins, start=date.fromisoformat(keys.race_date.min()))
    signed, attested = [], {}
    for stamp, groups in keys.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        entry = archive._archived(day, "KYI")
        decoded = _source_rows(entry, set(groups.race_id))
        signed.append(flat._join(groups, decoded, [*RAW, *CONTEXT]))
        attested[stamp] = archive.traces[f"{stamp}/KYI"]
    historic = flat._order(pd.concat(signed, ignore_index=True))
    real, proven = [], {}
    for stamp, group in role["dirt_original_morning"].groupby("race_date", sort=True):
        rows, proven[stamp] = _read_original(
            date.fromisoformat(stamp), group[KEYS], archive.saved, archive.morning
        )
        real.append(rows)
    exact = flat._order(pd.concat(real, ignore_index=True))
    for rows in (historic, exact):
        c.require(
            rows[list(RAW)].notna().any(axis=1).mean() > 0.5,
            "GOAL_KYI_START_TOO_SPARSE",
        )
    outputs = {"archived-extra.parquet": historic, "morning-extra.parquet": exact}
    return store.write_json(
        "inputs.json",
        c.seal(
            {
                "old_source_sha": source["inputs_sha"],
                "archive_has_signed_bytes_no_original_target_cutoff_claim": True,
                "known_cutoff_morning": proven,
                "archive_kyi_receipts": attested,
                "files": {
                    name: c.file_sha(store.write_parquet(name, rows))
                    for name, rows in outputs.items()
                },
                "counts": {
                    name: {
                        "rows": len(rows),
                        "populated": {
                            column: int(rows[column].notna().sum())
                            for column in (*RAW, *CONTEXT)
                        },
                    }
                    for name, rows in outputs.items()
                },
                "documentation": DOC,
                "read_columns": SOURCE_COLUMNS,
                "source_pins": pins,
            },
            "inputs_sha",
        ),
    )


def _training(learn, tune, config, anchor, pins):
    output = {}
    teacher = parent.margin._join_teacher(learn, pins)
    base = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    binding = parent.margin._objective(
        teacher, parent.margin.ARMS[parent.adopted.MARGIN]
    )
    for name, columns in zip(ARMS[1:], (RAW, (*RAW, *CONTEXT)), strict=True):
        spec = {**base, "numeric": [*base["numeric"], *columns]}
        output[name] = {
            parent.adopted.CONTROL: parent.train._fit_flat(learn, tune, spec, anchor),
            parent.adopted.MARGIN: parent.train._fit_flat(
                learn, tune, spec, anchor, objective=binding
            ),
        }
    return output


def _predict(rows, models):
    values = rows[[*KEYS, *LABELS]]
    for name, arm in models.items():
        outcome = parent.adopted._predict_blend(rows, arm, 2)
        pd.testing.assert_frame_equal(rows[KEYS], outcome[KEYS], check_dtype=False)
        values = values.assign(
            **{f"{name}_{head}": outcome[head].to_numpy() for head in HEADS}
        )
    return values


@threadpool_limits.wrap(limits=1)
def fit(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read, table = flat.production._doc, flat.production._table
    source = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    inputs = read(store.root / "inputs.json", "inputs_sha", pins)
    c.require(
        inputs["old_source_sha"] == source["inputs_sha"],
        "GOAL_KYI_START_INPUT_IDENTITY",
    )
    role = _roles(source, pins)
    columns = (*RAW, *CONTEXT)
    date_configs = parent.train.policy()
    windows = [parent.train.period(anchor, date_configs) for anchor in parent.ANCHORS]
    base = parent.earlier._models(pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    manifest = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, manifest["files"][teacher.name], pins)
    plan = c.seal(
        {
            "hypothesis": "JRDB's pre-race start index and delayed-break tendency may supply a signal distinct from finishing ability. Forecasts of adjacent declared gates may expose which runners face start congestion.",
            "comparison_arms": ARMS,
            "matched_ablation": "Raw starts vs same features plus whole-declared-roster relative and immediate neighbor indexes, fixed margin and small-leaves 50:50 recipes, same dates.",
            "previously_tested": "Start indexes in former 10am studies using other model families; this tests complete refits versus current dirt margin50 with no current JRA price, and neighbor context.",
            "windows": windows,
            "inputs_sha": inputs["inputs_sha"],
            "same_day_jra_odds_in_predictors": False,
            "sources": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    history_name, observed_name = "archived-extra.parquet", "morning-extra.parquet"
    history = table(store.root / history_name, inputs["files"][history_name], pins)
    exact = table(store.root / observed_name, inputs["files"][observed_name], pins)
    training = flat._order(flat._join(role["training_full"], history, columns))
    archive = flat._order(flat._join(role["dirt_archive_full"], history, columns))
    saved = flat._order(flat._join(role["dirt_original_morning"], exact, columns))
    blocks, evidence = [], {}
    for window in windows:
        stamp = window["anchor"]
        learn, tune = parent.train._split(
            training, "flat", window, date_configs, training.race_date.max()
        )
        models = _training(learn, tune, date_configs, date.fromisoformat(stamp), pins)
        evidence[stamp] = {
            "training_through": learn.race_date.max(),
            "calibration_through": tune.race_date.max(),
            "models": {
                name: parent._weights_files(
                    store,
                    stamp,
                    name,
                    {key: ([model], spec) for key, (model, spec) in values.items()},
                )
                for name, values in models.items()
            },
        }
        models["current"] = base[stamp]
        blocks.append(_predict(fitting._rows_for_fold(archive, window), models))
        if window == windows[-1]:
            morning = _predict(saved, models)
            pd.testing.assert_frame_equal(
                morning,
                _predict(saved.assign(**parent.ODDS_PROBES), models),
                check_exact=True,
            )
        print(stamp, "dirt KYI start and start-neighborhood recipes fitted", flush=True)
    merged = flat._order(pd.concat(blocks, ignore_index=True))
    pd.testing.assert_frame_equal(merged[KEYS], archive[KEYS], check_dtype=False)
    result = {"archive.parquet": merged, "morning.parquet": morning}
    return store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "actual_fits": 4 * len(windows),
                "fits": evidence,
                "scores": {
                    name: {
                        ref: fitting.measure(rows, arms=ARMS, reference=ref)
                        for ref in ARMS[:2]
                    }
                    for name, rows in result.items()
                },
                "files": {
                    name: c.file_sha(store.write_parquet(name, rows))
                    for name, rows in result.items()
                },
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )


def native(output):
    store = ArtifactStore(output.resolve())
    pins = {}
    raw = flat.production._doc(store.root / "raw-report.json", "report_sha", pins)
    file = "morning.parquet"
    dirt = flat.production._table(store.root / file, raw["files"][file], pins)
    _, public, _ = replay.replay._witnesses(pins)
    base = flat.production._doc(fitting.OUT / "inputs.json", "inputs_sha", pins)
    file = "turf_original_morning.parquet"
    turf = flat.production._table(fitting.OUT / file, base["files"][file], pins)
    turf = flat._join(turf[[*KEYS, *LABELS]], public["raw"], HEADS)
    for name in ARMS:
        turf = turf.assign(
            **{f"{name}_{head}": turf[head].to_numpy() for head in HEADS}
        )
    rows = flat._order(
        pd.concat(
            [turf[dirt.columns].assign(track_code=1), dirt.assign(track_code=2)],
            ignore_index=True,
        )
    )
    predictions, report = replay.run(rows, ARMS, ARMS[:2], pins)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": raw["report_sha"],
                "native": report,
                "native_predictions_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "native"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(
        {"prepare": prepare, "fit": fit, "native": native}[args.command](args.output),
        flush=True,
    )
