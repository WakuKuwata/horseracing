"""Learn shared and surface-specific horse ability from chronological JRDB clocks."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_inputs as projection
from . import stable_goal_availability_replay as replay
from . import stable_goal_availability_train as fitting

c, flat, parent = fitting.c, fitting.flat, fitting.parent
KEYS, HEADS, LABELS = fitting.KEYS, fitting.HEADS, fitting.LABELS
OUT = projection.OUT.with_name("stable-goal-flat-dynamic-ability-20261204-v1")
ARMS = ("current", "filtered_means", "dynamic_ability")
HALF_LIFE_DAYS = np.array([200.0, 360.0, 360.0])
PRIOR_VARIANCE = np.array([0.8, 0.65, 0.65])
CLOCK_NOISE_VARIANCE = 0.7
FEATURES = (
    "filtered_shared_ability",
    "filtered_surface_ability",
    "filtered_ability_sd",
    "filtered_last_clock_surprise",
    "filtered_ability_vs_field",
)


def _ledger(form):
    sorted_form = form.loc[form.track_code.isin((1, 2))].sort_values(
        KEYS[:2] + ["horse_number"]
    )
    speed = sorted_form.finish_time / (sorted_form.distance / 1000)
    measured = speed.between(45, 96) & sorted_form.finish_order.notna()
    measured &= ~sorted_form.abnormal_code.isin((3, 4, 5, 6))
    form = sorted_form.loc[measured, [*KEYS, "track_code"]].assign(
        rate=speed.loc[measured]
    )
    form = form.loc[form.groupby("race_id", sort=False).rate.transform("size").ge(3)]
    c.require(
        not form.duplicated(["horse_id", "race_date"]).any(),
        "GOAL_DYNAMIC_ABILITY_HORSE_DAY",
    )
    horses, names = pd.factorize(form.horse_id, sort=True)
    size = flat.refinement.odds.sizes_from_ids(form.race_id.to_numpy())
    stop = size.cumsum()
    starts = np.r_[0, stop[:-1]]
    values = form.rate.to_numpy(float)
    dates = form.race_date.to_numpy(dtype="datetime64[D]").astype(int)
    surface = form.track_code.to_numpy(int)
    mean = np.zeros((len(names), 3))
    covariance = np.repeat(np.diag(PRIOR_VARIANCE)[None], len(names), axis=0)
    last_day = np.zeros(len(names), dtype=int)
    recorded_mean = np.zeros((len(form), 3))
    recorded_cov = np.zeros((len(form), 5))
    surprise = np.zeros(len(form))
    diag = np.arange(3)
    for start, end in zip(starts, stop, strict=True):
        runners = slice(start, end)
        index = horses[runners]
        day = dates[start]
        track = surface[start]
        d = np.exp2(-(day - last_day[index])[:, None] / HALF_LIFE_DAYS)
        prior_mean = mean[index] * d
        prior_cov = covariance[index] * d[:, :, None] * d[:, None, :]
        prior_cov[:, diag, diag] += (1 - d**2) * PRIOR_VARIANCE
        observation_vector = np.array([1.0, float(track == 1), float(track == 2)])
        expectation = prior_mean @ observation_vector
        speed = values[runners]
        q25, q75 = np.quantile(speed, [0.25, 0.75])
        on_day = (np.median(speed) - speed) / max(q75 - q25, 0.25)
        rank_signal = on_day.clip(-3.0, 3.0) + np.median(expectation)
        cross = prior_cov @ observation_vector
        gain = cross / (CLOCK_NOISE_VARIANCE + cross @ observation_vector)[:, None]
        error = rank_signal - expectation
        mean[index] = prior_mean + gain * error[:, None]
        covariance[index] = prior_cov - gain[:, :, None] * cross[:, None, :]
        last_day[index] = day
        recorded_mean[runners] = mean[index]
        recorded_cov[runners] = covariance[index][:, (0, 1, 2, 0, 0), (0, 1, 2, 1, 2)]
        surprise[runners] = error
    observed = pd.to_datetime(form.race_date)
    return form[["horse_id"]].assign(
        effective_on=observed + pd.Timedelta(days=projection.ability.LAG),
        observed=observed,
        shared=recorded_mean[:, 0],
        turf=recorded_mean[:, 1],
        dirt=recorded_mean[:, 2],
        var_shared=recorded_cov[:, 0],
        var_turf=recorded_cov[:, 1],
        var_dirt=recorded_cov[:, 2],
        cov_turf=recorded_cov[:, 3],
        cov_dirt=recorded_cov[:, 4],
        surprise=surprise,
    )


def _attach(rows, ledger):
    days = pd.to_datetime(rows.race_date)
    states = projection.ability._asof(rows, ledger, ["horse_id"], days)
    ago = (days - states.observed).dt.days
    c.require(
        ago.dropna().ge(projection.ability.LAG).all(), "GOAL_DYNAMIC_ABILITY_FUTURE"
    )
    decay_global = np.exp2(-ago.astype(float) / HALF_LIFE_DAYS[0])
    decay_surface = np.exp2(-ago.astype(float) / HALF_LIFE_DAYS[1])
    turf = rows.track_code.eq(1)
    shared = states.shared * decay_global
    specific = states.turf.where(turf, states.dirt) * decay_surface
    variance_global = (
        states.var_shared * decay_global**2 + (1 - decay_global**2) * PRIOR_VARIANCE[0]
    )
    variance_surface = (
        states.var_turf.where(turf, states.var_dirt) * decay_surface**2
        + (1 - decay_surface**2) * PRIOR_VARIANCE[1]
    )
    covariance = (
        states.cov_turf.where(turf, states.cov_dirt) * decay_global * decay_surface
    )
    level = shared + specific
    return rows.assign(
        filtered_shared_ability=shared,
        filtered_surface_ability=specific,
        filtered_ability_sd=np.sqrt(
            (variance_global + variance_surface + 2 * covariance).clip(lower=0)
        ),
        filtered_last_clock_surprise=states.surprise * decay_global,
        filtered_ability_vs_field=level
        - level.groupby(rows.race_id).transform("median"),
    )


def _assert_clock_cutoff(form):
    day = date.fromisoformat(form.race_date.max())
    recent = form.loc[form.race_date.ge((day - pd.Timedelta(days=42)).isoformat())]
    today = recent.race_date.eq(day.isoformat())
    query = recent.loc[today, [*KEYS, "track_code"]].copy()
    disturbed = recent.copy()
    disturbed.loc[today & recent.horse_number.mod(2).eq(0), "finish_time"] += 1.5
    source, altered = _ledger(recent), _ledger(disturbed)
    early = query.assign(race_date=(day + pd.Timedelta(days=6)).isoformat())
    legal = query.assign(race_date=(day + pd.Timedelta(days=7)).isoformat())
    pd.testing.assert_frame_equal(_attach(early, source), _attach(early, altered))
    c.require(
        not _attach(legal, source)[list(FEATURES)].equals(
            _attach(legal, altered)[list(FEATURES)]
        ),
        "GOAL_DYNAMIC_ABILITY_CLOCK_PROBE_INACTIVE",
    )


def _original(rows, archive):
    manifest = archive.morning
    originals = replay.REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    output, source = [], {}
    for stamp, part in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        clock = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        card = replay.publisher.morning.build_features(day, originals[stamp], clock)
        chosen = flat._join(part[KEYS], card, card.columns.difference(KEYS))
        _, receipts, _, form = replay.publisher._history_with_form(
            archive.release,
            projection.backfill.RELEASE,
            chosen,
            day,
            clock,
            recover=True,
        )
        c.require(
            all(
                not r.get("available_at")
                or pd.Timestamp(r["available_at"]) <= pd.Timestamp(clock)
                for r in receipts
            ),
            "GOAL_DYNAMIC_ABILITY_SAVED_PAST",
        )
        output.append(_attach(part, _ledger(form)))
        source[stamp] = {
            "cutoff": clock.isoformat(),
            "cards": {
                name: replay.publisher.morning.reference(member)
                for name, member in originals[stamp].items()
            },
            "history": receipts,
        }
    return flat._order(pd.concat(output, ignore_index=True)), source


def _verify_native(rows, release, runtime, witness):
    manifest = replay.publisher.rank._manifest(flat.MORNING, "jrdb-morning-dataset-v1")
    originals = replay.REPLAY._morning_raw(manifest, sorted(rows.race_date.unique()))
    now = datetime.now(UTC)
    blocks, evidence = [], {}
    for stamp, fields in rows.groupby("race_date", sort=True):
        clock = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw, corrected, evidence[stamp] = replay._day(
            fields,
            date.fromisoformat(stamp),
            clock,
            originals[stamp],
            release,
            runtime,
            now,
            arms=ARMS,
        )
        record = fields[[*KEYS, *LABELS, "track_code"]].copy()
        for stage, forecasts in (("raw", raw), ("corrected", corrected)):
            for name, forecast in forecasts.items():
                aligned = flat._join(record[KEYS], forecast, HEADS)
                if name == replay.PUBLIC:
                    replay._assert_witness(
                        aligned, flat._join(record[KEYS], witness[stage], HEADS)
                    )
                record = record.assign(
                    **{
                        f"{stage}_{name}_{head}": aligned[head].to_numpy()
                        for head in HEADS
                    }
                )
        blocks.append(record)
        print(stamp, "dynamic ability replay, native and quote mutation", flush=True)
    combined = flat._order(pd.concat(blocks, ignore_index=True))
    scores = {}
    for stage in ("raw", "corrected"):
        labels = [col for col in combined if col.startswith(f"{stage}_")]
        frame = combined[[*KEYS, *LABELS, "track_code", *labels]].rename(
            columns=lambda n: n.removeprefix(f"{stage}_")
        )
        scores[stage] = {
            side: {
                ref: fitting.measure(
                    frame.loc[frame.track_code.eq(track)], reference=ref, arms=ARMS
                )
                for ref in ("current", "filtered_means", replay.PUBLIC)
            }
            for side, track in fitting.SURFACES.items()
        }
    return combined, scores, evidence


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read, table = flat.production._doc, flat.production._table
    origin = read(projection.OUT / "inputs.json", "inputs_sha", pins)
    history, baseline, _ = replay._witnesses(pins)
    release, active = flat.production._active(pins)
    runtime = replay.serving.turf_connection_activation(c.ROOT, now=datetime.now(UTC))
    c.require(
        history["active_graph"] == release["release_sha"]
        and runtime["release_sha"] == release["turf_connection_release_sha"],
        "GOAL_DYNAMIC_ABILITY_RELEASE",
    )
    teacher = parent.margin.flat.refinement.RELEASE / "form.parquet"
    seal = read(teacher.with_name("manifest.json"), "release_sha", pins)
    flat._checked_file(teacher, seal["files"][teacher.name], pins)
    config = parent.train.policy()
    contract = parent.train._contracts(pins, flat_recipe=config["flat_recipe"])["flat"]
    arms = {
        "filtered_means": {
            **contract,
            "numeric": [
                *contract["numeric"],
                *(feature for feature in FEATURES if feature != "filtered_ability_sd"),
            ],
        },
        "dynamic_ability": {**contract, "numeric": [*contract["numeric"], *FEATURES]},
    }
    incumbent = parent.earlier._models(pins)
    windows = [parent.train.period(anchor, config) for anchor in parent.ANCHORS]
    registration = c.seal(
        {
            "hypothesis": "A sequential shared horse ability and surface-specific deviation inferred from past formal clocks provide usable uncertainty and transfer information beyond latest-run and fixed-window aggregates.",
            "features": list(FEATURES),
            "matched_mean_only_ablation": "Same state and association features, withholding only the explicit posterior ability standard deviation.",
            "prior_process_half_life_days": HALF_LIFE_DAYS.tolist(),
            "prior_process_variance": PRIOR_VARIANCE.tolist(),
            "clock_observation_variance": CLOCK_NOISE_VARIANCE,
            "same_day_jra_odds_in_predictors": False,
            "evaluation": "Same locked recent archive comparison and originals replay; cutoffs use the existing D−7 past-result rule.",
            "target_fold_rules": windows,
            "sources": pins,
            "exact_release_sha": release["release_sha"],
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)

    def data(label):
        filename = f"{label}.parquet"
        return flat._order(
            table(projection.OUT / filename, origin["files"][filename], pins)
        )

    raw_train = data("training_full")
    expected = {
        f"{side}_{view}": data(f"{side}_{view}")
        for side in fitting.SURFACES
        for view in ("archive_full", "original_morning")
    }
    archive = projection.backfill.Archive(pins)
    max_day = max(
        expected[f"{side}_archive_full"].race_date.max() for side in fitting.SURFACES
    )
    historical_form = archive.official_history(date.fromisoformat(max_day))[0][0]
    _assert_clock_cutoff(historical_form)
    facts = _ledger(historical_form)
    learned = _attach(raw_train, facts)
    originals, saved_sources = _original(
        pd.concat(
            [expected[f"{side}_original_morning"] for side in fitting.SURFACES],
            ignore_index=True,
        ),
        archive,
    )
    for side, track in fitting.SURFACES.items():
        expected[f"{side}_archive_full"] = _attach(
            expected[f"{side}_archive_full"], facts
        )
        expected[f"{side}_original_morning"] = flat._order(
            originals.loc[originals.track_code.eq(track)]
        )
    expected = {
        **expected,
        **{
            f"{side}_archive_rank_only": expected[f"{side}_archive_full"].iloc[0:0]
            for side in fitting.SURFACES
        },
    }
    projection_receipt = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "source_file_pins": dict(pins),
            "saved_source_receipts": saved_sources,
            "state_observations": len(facts),
            "post_cutoff_mutation_invariance_verified": True,
            "chronology": "Revised archive observation dates plus source-verified actual original mornings.",
        },
        "projection_sha",
    )
    store.write_json("projection-receipt.json", projection_receipt)

    fold_reports = {}
    for window, anchor in zip(windows, parent.ANCHORS, strict=True):
        stamp = anchor.isoformat()
        fits, evidence = {"current": incumbent[stamp]}, {}
        for name, contract in arms.items():
            models, info = fitting._fit(learned, window, contract, config, anchor, pins)
            info["model_files"] = parent._weights_files(
                store,
                stamp,
                name,
                {key: ([model], spec) for key, (model, spec) in models.items()},
            )
            fits[name], evidence[name] = models, info
        report = fitting._predictions(
            store,
            stamp,
            window,
            expected,
            fits,
            registration,
            evidence,
        )
        fold_reports[stamp] = report
        store.write_json(f"folds/{stamp}/receipt.json", report)
        print(stamp, "dynamic-ability pair trained", flush=True)

    morning, raw_files, raw_scores = [], {}, {}
    for side, track in fitting.SURFACES.items():
        for view in ("archive_full", "original_morning"):
            label = f"{side}_{view}"
            files = [
                r["outputs"][label]
                for r in fold_reports.values()
                if label in r["outputs"]
            ]
            frame = flat._order(
                pd.concat(
                    [table(store.root / r["path"], r["sha256"], pins) for r in files],
                    ignore_index=True,
                )
            )
            pd.testing.assert_frame_equal(
                frame[KEYS], expected[label][KEYS], check_dtype=False
            )
            raw_files[label] = c.file_sha(
                store.write_parquet(f"{label}.parquet", frame)
            )
            raw_scores[label] = {
                ref: fitting.measure(frame, reference=ref, arms=ARMS)
                for ref in ("current", "filtered_means")
            }
            if view == "original_morning":
                morning.append(frame.assign(track_code=track))
    raw_report = store.write_json(
        "raw-report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "projection_sha": projection_receipt["projection_sha"],
                "actual_halfyear_fits": 4 * len(fold_reports),
                "scores": raw_scores,
                "files": raw_files,
                "source_pins": pins,
                "same_day_odds_mutation_bitwise": True,
                "future_clock_mutation_test_passed": True,
            },
            "report_sha",
        ),
    )
    outputs, scores, receipts = _verify_native(
        flat._order(pd.concat(morning, ignore_index=True)), release, runtime, baseline
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "raw_report_sha": c.file_sha(raw_report),
                "activation_receipt_sha": active["receipt_sha"],
                "native_scores": scores,
                "native_source_receipts": receipts,
                "native_outputs_sha": c.file_sha(
                    store.write_parquet("native-predictions.parquet", outputs)
                ),
                "same_day_odds_mutation_bitwise": True,
                "new_independent_final_races": 0,
                "serving_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
