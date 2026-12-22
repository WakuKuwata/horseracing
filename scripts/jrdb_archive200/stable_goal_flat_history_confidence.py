"""Train a flat model that knows when its most recent formal history is stale."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_inputs as projection
from . import stable_goal_availability_replay as native
from . import stable_goal_availability_train as fitting

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = projection.OUT.with_name("stable-goal-flat-history-confidence-20261204-v1")
ARMS = ("current", "mixed_train", "history_confidence")
FEATURES = (
    "formal_result_age_days",
    "valid_clock_age_days",
    "formal_to_rank_age_gap",
    "clock_gap_within_field",
    "field_formal_coverage",
)


def _asof_age(rows, history, label):
    dates = pd.to_datetime(history.race_date)
    facts = history[["horse_id"]].assign(
        effective_on=dates + pd.Timedelta(days=projection.ability.LAG),
        observed=dates,
    )
    days = pd.to_datetime(rows.race_date)
    source = projection.ability._asof(rows, facts, ["horse_id"], days).observed
    age = (days - source).dt.days.rename(label)
    c.require(age.dropna().ge(projection.ability.LAG).all(), "GOAL_HISTORY_AGE_FUTURE")
    return age


def _add(rows, form):
    formal = _asof_age(rows, form, FEATURES[0])
    clock = _asof_age(
        rows, form.loc[form.finish_time.gt(0) & form.finish_order.notna()], FEATURES[1]
    )
    rank_age = rows.previous_days_ago.astype(float)
    result = rows.assign(
        formal_result_age_days=formal.clip(upper=365),
        valid_clock_age_days=clock.clip(upper=365),
        formal_to_rank_age_gap=(formal - rank_age).clip(-180, 180),
        clock_gap_within_field=(
            clock - clock.groupby(rows.race_id).transform("median")
        ).clip(-180, 180),
        field_formal_coverage=formal.notna().groupby(rows.race_id).transform("mean"),
    )
    pd.testing.assert_frame_equal(result[rows.columns], rows)
    return result


def _morning(rows, archive, manifest):
    members = native.REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    blocks = []
    for stamp, day_rows in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = native.publisher.morning.build_features(day, members[stamp], cutoff)
        card = flat._join(day_rows[KEYS], card, card.columns.difference(KEYS))
        card["field_size"] = card.groupby("race_id").horse_id.transform("size")
        enriched, proof, _, form = native.publisher._history_with_form(
            archive.release,
            projection.backfill.RELEASE,
            card,
            day,
            cutoff,
            recover=True,
        )
        history = flat._join(day_rows[KEYS], enriched, ["previous_days_ago"])
        pd.testing.assert_series_equal(
            day_rows.previous_days_ago.reset_index(drop=True),
            history.previous_days_ago.reset_index(drop=True),
            check_dtype=False,
        )
        c.require(
            all(
                not r.get("available_at")
                or pd.Timestamp(r["available_at"]) <= pd.Timestamp(cutoff)
                for r in proof
            ),
            "GOAL_HISTORY_AGE_SAVED_TIME",
        )
        blocks.append(_add(day_rows, form))
    return flat._order(pd.concat(blocks, ignore_index=True))


def _prepare(source, pins):
    def table(name):
        filename = f"{name}.parquet"
        return fitting.projection._checked(
            projection.OUT, filename, source["files"][filename], pins
        )

    full, missing = table("training_full"), table("training_rank_only")
    targets = {
        f"{side}_{view}": table(f"{side}_{view}")
        for side in fitting.SURFACES
        for view in fitting.VIEWS
    }
    archive = projection.backfill.Archive(pins)
    end = max(
        targets[f"{side}_archive_full"].race_date.max() for side in fitting.SURFACES
    )
    form = archive.official_history(date.fromisoformat(end))[0][0]
    chronology = form.loc[~form.race_date.isin(source["masked_formal_history_days"])]
    use_missing = (
        projection._week(full.race_date).mod(projection.MIX_PERIOD_WEEKS).eq(0)
    )
    mixed = flat._order(
        pd.concat(
            [
                _add(full.loc[~use_missing], form),
                _add(missing.loc[use_missing], chronology),
            ],
            ignore_index=True,
        )
    )
    for side in fitting.SURFACES:
        targets[f"{side}_archive_full"] = _add(targets[f"{side}_archive_full"], form)
        targets[f"{side}_archive_rank_only"] = _add(
            targets[f"{side}_archive_rank_only"], chronology
        )
    saved = pd.concat(
        [targets[f"{side}_original_morning"] for side in fitting.SURFACES],
        ignore_index=True,
    )
    saved = _morning(saved, archive, archive.morning)
    for side, track in fitting.SURFACES.items():
        targets[f"{side}_original_morning"] = flat._order(
            saved.loc[saved.track_code.eq(track)]
        )
    return mixed, targets


def _native_report(last_rows, pins):
    history, public, _ = native._witnesses(pins)
    release, receipt = flat.production._active(pins)
    now = datetime.now(UTC)
    previous = native.serving.turf_connection_activation(c.ROOT, now=now)
    c.require(
        history["active_graph"] == release["release_sha"]
        and previous["release_sha"] == release["turf_connection_release_sha"],
        "GOAL_HISTORY_AGE_CORRECTION_GRAPH",
    )
    manifest = native.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    originals = native.REPLAY._morning_raw(
        manifest, sorted(last_rows.race_date.unique())
    )
    blocks, evidence = [], {}
    for stamp, rows in last_rows.groupby("race_date", sort=True):
        clock = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, evidence[stamp] = native._day(
            rows,
            date.fromisoformat(stamp),
            clock,
            originals[stamp],
            release,
            previous,
            now,
            arms=ARMS,
        )
        tape = rows[[*KEYS, *LABELS, "track_code"]].copy()
        for stage, forecasts in (("raw", raw), ("corrected", corrected)):
            for name, forecast in forecasts.items():
                aligned = flat._join(tape[KEYS], forecast, HEADS)
                if name == native.PUBLIC:
                    native._assert_witness(
                        aligned, flat._join(tape[KEYS], public[stage], HEADS)
                    )
                tape = tape.assign(
                    **{
                        f"{stage}_{name}_{head}": aligned[head].to_numpy()
                        for head in HEADS
                    }
                )
        blocks.append(tape)
        print(stamp, "history confidence native reruns", flush=True)
    tape = flat._order(pd.concat(blocks, ignore_index=True))
    result = {}
    for stage in ("raw", "corrected"):
        kept = [
            *KEYS,
            *LABELS,
            "track_code",
            *[col for col in tape if col.startswith(f"{stage}_")],
        ]
        data = tape[kept].rename(columns=lambda col: col.removeprefix(f"{stage}_"))
        result[stage] = {
            side: {
                ref: fitting.measure(
                    data.loc[data.track_code.eq(track)], reference=ref, arms=ARMS
                )
                for ref in ("current", "mixed_train", native.PUBLIC)
            }
            for side, track in fitting.SURFACES.items()
        }
    return tape, {
        "scores": result,
        "input_receipts": evidence,
        "release_sha": release["release_sha"],
        "activation_receipt_sha": receipt["receipt_sha"],
        "same_day_odds_mutation_bitwise": True,
    }


def _matched_control(stamp, pins):
    root = projection.OUT
    receipt = flat.production._doc(
        root / "folds" / stamp / "receipt.json", "fold_sha", pins
    )
    files = receipt["train_evidence"]["mixed_train"]["model_files"]
    result = {}
    for component in (parent.adopted.CONTROL, parent.adopted.MARGIN):
        prefix = f"fits/{stamp}/mixed_train/{component}"
        model, spec = [
            flat._checked_file(root / name, files[name], pins)
            for name in (f"{prefix}/stage-1.txt", f"{prefix}/model-inputs.json")
        ]
        result[component] = lgb.Booster(model_file=str(model)), c.read(spec)
    return result


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(path).resolve()): c.file_sha(path)
        for path in (__file__, fitting.__file__, native.__file__, projection.__file__)
    }
    read = flat.production._doc
    origin = read(projection.OUT / "inputs.json", "inputs_sha", pins)
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    proof = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, proof["files"][teacher.name], pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    contract["numeric"] = [*contract["numeric"], *FEATURES]
    incumbent = parent.earlier._models(pins)
    bounds = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    matched = {
        anchor.isoformat(): _matched_control(anchor.isoformat(), pins)
        for anchor in parent.ANCHORS
    }
    mixed, targets = _prepare(origin, pins)
    registration = c.seal(
        {
            "hypothesis": "Explicit ages of the latest formal result and valid clock distinguish stale detailed history from a recent basic finish rank, allowing the tree to learn how much to trust each.",
            "difference_from_availability_cycle": "Adds per-runner evidence ages and per-field coverage, trained in the fixed mixed-view block design; no deliberate change to margins, tree hyperparameters or JRA market policy.",
            "evaluation": "Preselected repaired original mornings and full plus rank-only archival reconstructions; known reused cohorts.",
            "predictors_added": list(FEATURES),
            "training_windows": bounds,
            "source_file_sha": pins,
            "source_projection_sha": origin["inputs_sha"],
            "same_day_jra_odds_in_predictors": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    records = {}
    for rules, anchor in zip(bounds, parent.ANCHORS, strict=True):
        stamp = anchor.isoformat()
        fitted, info = fitting._fit(mixed, rules, contract, config, anchor, pins)
        info["model_files"] = parent._weights_files(
            store,
            stamp,
            "history_confidence",
            {name: ([booster], spec) for name, (booster, spec) in fitted.items()},
        )
        records[stamp] = fitting._predictions(
            store,
            stamp,
            rules,
            targets,
            {
                "current": incumbent[stamp],
                "mixed_train": matched[stamp],
                "history_confidence": fitted,
            },
            registration,
            {"history_confidence": info},
        )
        store.write_json(f"folds/{stamp}/receipt.json", records[stamp])
        print(stamp, "formal-history-confidence refits complete", flush=True)

    frames, scores = {}, {}
    for label in targets:
        indexes = [
            row["outputs"][label] for row in records.values() if label in row["outputs"]
        ]
        frame = flat._order(
            pd.concat(
                [
                    flat.production._table(
                        store.root / info["path"], info["sha256"], pins
                    )
                    for info in indexes
                ],
                ignore_index=True,
            )
        )
        pd.testing.assert_frame_equal(
            frame[KEYS], targets[label][KEYS], check_dtype=False
        )
        scores[label] = {
            reference: fitting.measure(frame, reference=reference, arms=ARMS)
            for reference in ("current", "mixed_train")
        }
        frames[label] = c.file_sha(store.write_parquet(f"{label}.parquet", frame))
    store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "predictions": frames,
                "scores": scores,
                "actual_base_refits": 2 * len(records),
                "same_day_odds_mutation_bitwise": True,
            },
            "report_sha",
        ),
    )
    return finalize(output)


@threadpool_limits.wrap(limits=1)
def finalize(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(native.__file__).resolve()): c.file_sha(native.__file__)}
    raw = store.root / "raw-report.json"
    registered = flat.production._doc(
        store.root / "registration.json", "registration_sha", pins
    )
    measured = flat.production._doc(raw, "report_sha", pins)
    c.require(
        measured["registration_sha"] == registered["registration_sha"]
        and measured["same_day_odds_mutation_bitwise"],
        "GOAL_HISTORY_AGE_NATIVE_INPUT",
    )
    morning = []
    for side, track in fitting.SURFACES.items():
        label = f"{side}_original_morning"
        frame = flat.production._table(
            store.root / f"{label}.parquet", measured["predictions"][label], pins
        )
        morning.append(frame.assign(track_code=track))
    predictions, native_result = _native_report(
        flat._order(pd.concat(morning, ignore_index=True)), pins
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registered["registration_sha"],
                "raw_report_sha": c.file_sha(raw),
                "native_prediction_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", predictions)
                ),
                "native": native_result,
                "native_source_pins": pins,
                "independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    print((finalize if args.native_only else run)(args.output), flush=True)
