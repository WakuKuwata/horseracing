"""Audit which obstacle starts retain JRDB position observations after stopping."""

from __future__ import annotations

import argparse
import json
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_auxiliary_targets as auxiliary
from . import stable_obstacle_v4_sectional_outcomes as prior

src, c, root = prior.src, prior.common, prior.ref.ROOT
KEYS = prior.KEYS
STATUS = {1: "cancelled", 2: "excluded", 3: "stopped", 4: "disqualified"}
TRAIN_END = "2024-07-01"
TRAIN_START = "2024-01-01"
MIN_STOPPED = 10
CORNERS = prior.clock.CORNERS
FIELDS = {
    f.name: f
    for f in src.LAYOUT.fields
    if f.name in (*CORNERS, "abnormal_code", "finish_order")
}


def _read_day(member):
    records, rejected, _ = src.split_records(member.raw, src.LAYOUT.data_length)
    c.require(not rejected, "STOPPED_PROGRESS_SED_FRAMING")
    valid_date = member.day.strftime("%Y%m%d").encode()
    stamp = member.day.isoformat()
    rows = []
    for line, _, raw in records:
        if raw[66:67] != b"3":
            continue
        rid = src.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None:
            continue
        c.require(raw[18:26] == valid_date, "STOPPED_PROGRESS_DAY")
        horse = src.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=member.day.year
        )
        number = int(raw[8:10])
        code = src.decode_field(raw, FIELDS["abnormal_code"], line)
        order = src.decode_field(raw, FIELDS["finish_order"], line)
        field_size = int(raw[130:132].strip() or 0)
        # The signed starting roster will separately validate these source statuses.
        status = STATUS.get(
            code, "finished" if order and 1 <= order <= 18 else "unknown"
        )
        slots = tuple(src.decode_field(raw, FIELDS[k], line) for k in CORNERS)
        rows.append((stamp, rid, horse, number, status, code, field_size, *slots))
    return rows


def _archive(pins):
    manifest_path = prior.ref.DATA / "manifest.json"
    pinned = prior.reference._read(manifest_path, "manifest_sha", pins)
    info = {}
    for name in ("history.parquet", "formal-sed-sources.json"):
        path = prior.v1._manifest_file(prior.ref.DATA, pinned, name)
        pins[str(path)] = c.file_sha(path)
        info[name] = path
    history = pd.read_parquet(
        info["history.parquet"],
        columns=[*KEYS, "track_code", "result_status"],
        filters=[("track_code", "==", 3)],
    )
    references = {
        item["day"]: item["sha256"]
        for item in json.loads(info["formal-sed-sources.json"].read_bytes())
    }
    inventory, proof = src.long_dataset._inventory(
        src.ROOT, src.ARCHIVE_START, src.ARCHIVE_END
    )
    pins[str(src.ROOT / proof["path"])] = proof["sha256"]
    decoded = []
    used = {}
    for stamp in sorted(history.race_date.unique()):
        day = date.fromisoformat(stamp)
        [entry] = [r for r in inventory[day]["SED"] if r["sha256"] == references[stamp]]
        used[stamp] = entry["sha256"]
        member = src.long_dataset._member(src.ROOT, entry, day)
        decoded.extend(_read_day(member))
    raw = pd.DataFrame(
        decoded,
        columns=[*KEYS, "status", "raw_code", "listed_field_size", *CORNERS],
    )
    c.require(not raw.duplicated(KEYS).any(), "STOPPED_PROGRESS_DUPLICATE_KEYS")
    truth = history.loc[
        history.result_status.isin(("stopped", "finished", "disqualified"))
    ]
    joined = truth.merge(
        raw[[*KEYS, "status"]], how="left", on=KEYS, validate="one_to_one"
    )
    c.require(
        joined.result_status.eq(joined.status).all(),
        "STOPPED_PROGRESS_STARTER_STATUS_MISMATCH",
    )
    raw_stopped = raw.loc[raw.status.eq("stopped"), KEYS]
    listed_stopped = truth.loc[truth.result_status.eq("stopped"), KEYS]
    comparison = raw_stopped.merge(listed_stopped, how="outer", on=KEYS, indicator=True)
    c.require(
        comparison._merge.eq("both").all(), "STOPPED_PROGRESS_STOPPED_COHORT_MISMATCH"
    )
    return raw, used


def _quality(raw):
    values = raw[list(CORNERS)].to_numpy(float)
    field = raw.listed_field_size.to_numpy(int)[:, None]
    valid = (values >= 1) & (values <= field)
    count = valid.sum(axis=1)
    first = values[np.arange(len(raw)), valid.argmax(axis=1)]
    score = ((field[:, 0] + 1) / 2 - first) / np.maximum(field[:, 0] - 1, 1)
    return raw.assign(
        recorded_positive=(values > 0).sum(axis=1),
        recorded_positive_outside_field=((values > 0) & ~valid).sum(axis=1),
        valid_slots=count,
        first_observed_position=np.where(count > 0, first, np.nan),
        first_observed_score=np.where(count > 0, score, np.nan),
    )


def _statistics(rows):
    return {
        status: {
            "rows": len(frame),
            "races": frame.race_id.nunique(),
            "runners_with_valid_observation": int(frame.valid_slots.gt(0).sum()),
            "runners_with_at_least_two_valid_observations": int(
                frame.valid_slots.ge(2).sum()
            ),
            "runners_with_positive_position_outside_field": int(
                frame.recorded_positive_outside_field.gt(0).sum()
            ),
            "runners_all_four_blank": int(
                frame[list(CORNERS)].isna().all(axis=1).sum()
            ),
            "runners_all_four_zero": int(frame[list(CORNERS)].eq(0).all(axis=1).sum()),
            "runners_zero_or_blank_all_four": int(
                frame[list(CORNERS)].fillna(0).eq(0).all(axis=1).sum()
            ),
        }
        for status, frame in rows.groupby("status", sort=True)
    }


def _partial_experiment(inspected, pins, output):
    """Compare otherwise identical checkpoint teachers under a stopped-runner mask."""
    flat, jump, base = auxiliary.baseline._baselines(pins)
    matches = auxiliary._matched_fields(pins, flat, jump)
    target = base["obstacle"]
    original = target["2024"]
    train = auxiliary.scores._subset(original, original.days < TRAIN_END)
    dev = auxiliary.scores._subset(original, original.days >= TRAIN_END)
    c.require(train.days.max() < dev.days.min(), "STOPPED_PROGRESS_FIT_CHRONOLOGY")
    allowed = ["status", "listed_field_size", *CORNERS[:2]]
    observed = train.rows[KEYS].merge(
        inspected[[*KEYS, *allowed]], on=KEYS, how="left", validate="one_to_one"
    )
    pd.testing.assert_frame_equal(observed[KEYS], train.rows[KEYS], check_dtype=False)
    sizes = observed.listed_field_size.to_numpy(float)[:, None]
    positions = observed[list(CORNERS[:2])].to_numpy(float)
    valid = (positions >= 1) & (positions <= sizes)
    finished = observed.status.eq("finished").to_numpy(bool)
    stopped = observed.status.eq("stopped").to_numpy(bool)
    raw = np.where(
        valid, ((sizes + 1) / 2 - positions) / np.maximum(sizes - 1, 1), np.nan
    )
    accepted = {
        "finished_only": finished,
        "finished_and_stopped": finished | stopped,
    }
    stopped_coverage = {
        column: int(np.count_nonzero(stopped & valid[:, index]))
        for index, column in enumerate(CORNERS[:2])
    }
    c.require(
        min(stopped_coverage.values()) >= MIN_STOPPED,
        "STOPPED_PROGRESS_TEACHER_SUPPORT",
    )
    x = auxiliary._design(train)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.10)

    def transform(design):
        return np.clip((design - center) / scale, -5, 5)

    model_pairs = tuple(product(("margin", "clock_and_margin"), auxiliary.WEIGHTS))
    configs = {
        c.digest((family, weight, share)): (family, weight, share)
        for (family, weight), share in product(model_pairs, auxiliary.SHARES)
    }
    rank_only = ("rank_only", 0.0)
    registered = c.seal(
        {
            "obstacle_release_sha": jump["release_sha"],
            "same_day_odds_used": False,
            "learned_target_only": "Standardized original SED slot 1 or slots 1 and 2. Unrecorded slots masked.",
            "input_signals": "Existing verified v4 probabilities and race layout only.",
            "masks": list(accepted),
            "configs_per_mask": configs,
            "teacher_definition": {
                "margin": "first stored corner",
                "clock_and_margin": "first and second stored corners, two supervised outputs",
            },
            "fit_before": TRAIN_END,
            "selection": "H2 2024 on finished+stopped condition only. Compare the selected configuration against the identical finished-only mask and no-teacher control.",
            "fit_stopped_label_coverage": stopped_coverage,
            "source_sha": pins,
        },
        "registration_sha",
    )
    output.write_json("registration.json", registered)
    fits, diagnostics, coverage = {}, {}, {}
    for mask, use in accepted.items():
        labels = np.column_stack(
            [np.where(use[:, None], raw, np.nan), np.full(len(raw), np.nan)]
        )
        rates = np.isfinite(labels[:, :2]).sum(axis=0)
        coverage[mask] = dict(zip(CORNERS[:2], map(int, rates), strict=True))
        models = (*model_pairs, rank_only) if mask == "finished_only" else model_pairs
        fits[mask], diagnostics[mask] = auxiliary._train(
            train, transform(x), labels, models
        )

    def predictions(panel, rule):
        family, weight, share = rule
        ready = transform(auxiliary._design(panel))
        return {
            "rank_only": auxiliary._predict(
                panel, ready, fits["finished_only"][rank_only], share
            ),
            **{
                mask: auxiliary._predict(panel, ready, model[family, weight], share)
                for mask, model in fits.items()
            },
        }

    board = {}
    for key, recipe in configs.items():
        prediction = predictions(dev, recipe)
        scope = np.ones(len(dev.sizes), bool)
        board[key] = auxiliary.scores._score(
            dev, prediction["finished_and_stopped"], scope, detail=False
        )
    locked = {
        family: min(
            (key for key in configs if configs[key][0] == family),
            key=lambda key: (board[key]["worst_relative"], key),
        )
        for family, _ in model_pairs
    }
    selection = c.seal(
        {
            "registration_sha": registered["registration_sha"],
            "fit_first": train.days.min(),
            "fit_last": train.days.max(),
            "fit_races": len(train.sizes),
            "development_races": len(dev.sizes),
            "labels_by_mask": coverage,
            "optimization": diagnostics,
            "scores_for_selection": board,
            "selected": {family: configs[key] for family, key in locked.items()},
        },
        "selection_sha",
    )
    output.write_json("selection.json", selection)
    results, saved = {}, []
    for name in ("2025", "2026", "morning"):
        panel = target[name]
        scopes = {name: np.ones(len(panel.sizes), bool)}
        if name != "morning":
            ids = matches.loc[
                matches.surface.eq("obstacle")
                & matches.historical_date.str.startswith(name),
                "historical_race_id",
            ]
            matched = panel.rows.race_id.iloc[panel.starts].isin(ids).to_numpy(bool)
            c.require(
                matched.sum() == ids.nunique() and matched.any(),
                "STOPPED_PROGRESS_MATCHED",
            )
            scopes[f"{name}_matched"] = matched
        for family, key in locked.items():
            prediction = predictions(panel, configs[key])
            with_stopped = prediction["finished_and_stopped"]
            complete = prediction["finished_only"]
            rank = prediction["rank_only"]
            for scope, mask in scopes.items():
                results.setdefault(scope, {})[family] = {
                    "vs_v4": auxiliary.scores._score(
                        panel, with_stopped, mask, detail=True
                    ),
                    "vs_mask_stopped": auxiliary._compare(
                        panel, with_stopped, complete, mask
                    ),
                    "vs_rank_only": auxiliary._compare(panel, with_stopped, rank, mask),
                }
            if name == "morning":
                original_rows = panel.rows
                panel.rows = original_rows.assign(
                    win_odds=99.0, place_odds=99.0, finish_order=np.nan
                )
                try:
                    shocked = predictions(panel, configs[key])
                    for label, array in prediction.items():
                        np.testing.assert_array_equal(array, shocked[label])
                finally:
                    panel.rows = original_rows
                frame = panel.rows[[*KEYS, *auxiliary.p.forecast.LABELS]].assign(
                    family=family
                )
                for prefix, array in {"v4": panel.p, **prediction}.items():
                    for i, head in enumerate(auxiliary.HEADS):
                        frame[f"{prefix}_{head}"] = array[:, i]
                saved.append(frame)
    vectors = output.write_parquet("morning-predictions.parquet", pd.concat(saved))
    return {
        "registration_sha": registered["registration_sha"],
        "selection_sha": selection["selection_sha"],
        "obstacle_release_sha": jump["release_sha"],
        "settings_screened_including_controls": 2 * len(configs)
        + len(auxiliary.SHARES),
        "same_day_odds_used": False,
        "saved_quote_and_finish_order_mutation_invariant": True,
        "results": results,
        "morning_predictions_sha": c.file_sha(vectors),
        "limits": [
            "Positive passing positions are observed points only. They do not indicate the interruption point or number of obstacles jumped.",
            "Learning support is H1 2024; older observations are audited for availability only.",
        ],
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module)): c.file_sha(Path(module))
        for module in (__file__, auxiliary.__file__)
    }
    raw, used = _archive(pins)
    inspected = _quality(raw)
    summary = {
        "all": _statistics(inspected),
        "2024_H1": _statistics(
            inspected.loc[
                inspected.race_date.ge(TRAIN_START) & inspected.race_date.lt(TRAIN_END)
            ]
        ),
    }
    summary.update(
        {
            year: _statistics(inspected.loc[inspected.race_date.str.startswith(year)])
            for year in sorted(inspected.race_date.str[:4].unique())
        }
    )
    records = store.write_parquet(
        "stopped-and-nonstarters.parquet",
        inspected.loc[inspected.status.isin(("stopped", "cancelled", "excluded"))],
    )
    learned = summary["2024_H1"]["stopped"]["runners_with_valid_observation"]
    experiment = (
        _partial_experiment(inspected, pins, store) if learned >= MIN_STOPPED else None
    )
    document = c.seal(
        {
            "original_status_codes": {
                str(code): status for code, status in STATUS.items()
            },
            "source_sha": pins,
            "formal_sed_day_hashes": used,
            "candidate_input": "First observed formal SED obstacle corner position of genuine starters; valid positions 1..listed headcount.",
            "registered_minimum_observed_stopped_on_H1_2024": MIN_STOPPED,
            "enough_training_examples_for_partial_progress_comparison": learned
            >= MIN_STOPPED,
            "valid_stopped_training_examples": learned,
            "separated_cancelled_and_excluded_from_genuine_stopped": True,
            "all_formal_stopped_keys_equal_signed_training_history": True,
            "summary": summary,
            "experiment": experiment,
            "target_market_prices_used": False,
            "detail_parquet_sha": c.file_sha(records),
        },
        "report_sha",
    )
    artifact = store.write_json("report.json", document)
    print(artifact, document["report_sha"], summary["all"], flush=True)
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
