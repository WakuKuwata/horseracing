"""Replay 300 JRDB probability corrections at each nominal production deadline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import itertools
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.errors import JrdbDecodeError
from horseracing_scrape.jrdb.ids import race_id_from_key
from horseracing_scrape.jrdb.layout.tyb import LAYOUT
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_clr_shadow199.score import _settlement
from scripts.jrdb_morning184 import common
from scripts.source_exclusive180.entries import ApprovedRaw, NativeEntryBundle, _prepare

from . import (
    candidate_sources,
    long_dataset,
    morning_dataset as morning,
    refine_stable_search as refine,
)
from . import stable_calibration_search as calibration, stable_forecast as forecast

ROOT = forecast.ROOT
PRIOR = forecast.REFINEMENT
MORNING = PRIOR.parent / "20261121-20261130-history-v1/manifest.json"
REPLAY = PRIOR / "morning-replay/morning-inputs.json"
RESULT_EVIDENCE = PRIOR.parent / "ability-ablation-20261130-v1/official-observed.json"
KEYS, LABELS = refine.loop.KEYS, refine.loop.LABELS
METRICS = ("winner_nll", "top2_brier", "place_brier")
SLOTS = {"ten_am": None, "t90": 90, "t60": 60, "t30": 30, "t15": 15, "t5": 5}
PROFILES = {
    "all": (1, 1, 1),
    "win": (1, 0.25, 0.25),
    "top2": (0, 1, 0.25),
    "place": (0, 0.35, 1),
}
WEIGHTS = (-0.30, -0.15, 0.15, 0.30, 0.50)
BLEND = {
    "reference_win": {"ref_win": 1},
    "reference_place": {"ref_place": 1, "ref_win": -1},
    "past_market": {"past_final_win_mean3": 0.6, "past_final_place_mean3": 0.4},
    "idm": {"idm": 1},
    "recent_form": {"form_time_gap_km_mean3": -0.55, "form_finish_frac_mean3": -0.45},
    "late_speed": {"form_last3f_frac_mean3": -0.5, "form_finish_gain_frac_mean3": 0.5},
    "race_pace": {
        "form_early_pos_frac_mean3": -0.5,
        "late_advantage_under_pressure": 0.5,
    },
    "workout": {"cyb_workout_index": 0.55, "cyb_finish_index": 0.45},
    "form_trend": {"last5_finish_trend": -0.55, "last5_clock_trend": -0.45},
    "course_fit": {"course_surface_top3": 0.5, "band_surface_finish": -0.5},
    "pedigree_people": {
        "sire_surface_distance_top3_advantage": 0.25,
        "damsire_surface_distance_top3_advantage": 0.25,
        "jockey_venue_surface_top3_advantage": 0.25,
        "trainer_age_surface_top3_advantage": 0.25,
    },
    "paddock": {"workout_fresh_index": 0.6, "last5_weighted_finish": -0.4},
    "condition": {"rest_days": -0.6, "last5_finish_sd": -0.4},
    "load": {"carried_weight": -0.55, "form_last_distance_gap": -0.45},
}
TYB_COLS = ("paddock_index", "weight", "weight_diff", "carried_weight")
INTRADAY = {"intraday", "venue_e", "venue_w", "venue_l"}
REQUIRE = morning.require


def _sealed(path, key):
    return common.sealed(common.read(path), key)


def _hash(probs):
    return hashlib.sha256(np.ascontiguousarray(probs).tobytes()).hexdigest()


def recipes():
    trials = []
    for source, weight, profile in itertools.product(
        ("score_spread", *BLEND), WEIGHTS, PROFILES
    ):
        trial = {"direction": source, "weight": weight, "stage_profile": profile}
        trials.append({**trial, "recipe_id": common.digest(trial)})
    REQUIRE(
        len(trials) == len({r["recipe_id"] for r in trials}) == 300, "SLOT_RECIPE_COUNT"
    )
    return trials


def _read_predictions(rows, spec, path):
    booster = lgb.Booster(model_file=str(path))
    REQUIRE(
        booster.feature_name() == spec["numeric"] + spec["categorical"],
        "SLOT_MODEL_FEATURE_ORDER_CHANGED",
    )
    return booster.predict(
        design_matrix(rows, spec), raw_score=True, num_threads=1
    ) + refine._offset(rows)


def historic_batches(active_path, release, refs):
    report_path = PRIOR / "report.json"
    report = _sealed(report_path, "report_sha")
    REQUIRE(
        release["search_report_sha"] == report["report_sha"], "SLOT_BASE_REPORT_CHANGED"
    )
    data_path = PRIOR / "features.parquet"
    spec_path = active_path.with_name("model-inputs.json")
    registration = _sealed(PRIOR / "registration.json", "registration_sha")
    REQUIRE(
        common.file_sha(data_path) == registration["sources"][str(data_path)],
        "SLOT_HISTORIC_DATA_CHANGED",
    )
    spec = common.read(spec_path)
    REQUIRE(spec["reference_offset"] == 0.65, "SLOT_REFERENCE_OFFSET_CHANGED")
    signal_cols = {name for columns in BLEND.values() for name in columns} - {
        "rest_days"
    }
    cols = list(
        dict.fromkeys(
            KEYS + LABELS + spec["numeric"] + spec["categorical"] + sorted(signal_cols)
        )
    )
    rows = pd.read_parquet(data_path, columns=cols)
    y = rows.race_date.str[:4].astype(int)
    adopted = report["selected"]["winner_nll"]
    REQUIRE(release["recipe"] == adopted["id"], "SLOT_BASELINE_CHANGED")
    refs.update(
        {
            str(path): common.file_sha(path)
            for path in (data_path, spec_path, report_path, PRIOR / "registration.json")
        }
    )
    for year in (2025, 2024, 2026):
        test = rows.loc[y.eq(year)].reset_index(drop=True)
        if year == 2025:
            trial = adopted
            train = rows.loc[y.between(refine.START, year - 2)]
            cats, seen = category_maps(train, spec["categorical"])
            model_spec = {
                **spec,
                "cat_maps": cats,
                "observed_categories": seen,
                "temperatures": trial["temperatures"],
            }
        elif year == 2024:
            trial = report["historical_replays"][str(year)]["candidates"][adopted["id"]]
            model_spec = common.read(Path(trial["fit"]) / "model-inputs.json")
        else:
            trial = report["historical_replays"][str(year)]["candidates"][adopted["id"]]
            model_spec = spec
        path = calibration._stored(Path(trial["fit"]), trial, year)
        if year == 2026:
            path = active_path.with_name("model.txt")
        refs[str(path)] = common.file_sha(path)
        batch = Batch(
            test, _read_predictions(test, model_spec, path), model_spec["temperatures"]
        )
        REQUIRE(
            _hash(batch.base) == trial["prediction_values_sha256"],
            f"SLOT_BASELINE_REPLAY_CHANGED_{year}",
        )
        yield year, batch


def _deadline(post, offset):
    if offset is None:
        if not dt.time(11, 30) <= post.time() <= dt.time(18, 30):
            return None
        return dt.datetime.combine(post.date(), dt.time(10), morning.JST)
    return post - dt.timedelta(minutes=offset)


def _settled_field(day, rid, post, keys, now, expected):
    paths = sorted(
        (ROOT / "artifacts/source-exclusive180/service" / day / "automatic184").glob(
            f"results-{rid}-*/settlement-receipt.committed.json"
        )
    )
    verified = []
    for path in paths:
        try:
            sha = common.file_sha(path)
            if expected is not None and expected != sha:
                continue
            proof = _settlement(
                day,
                rid,
                path.parent,
                path.with_name("settlement-source.json"),
                path,
                now,
                {},
            )
        except (OSError, ValueError, RuntimeError, TypeError, KeyError):
            continue
        verified.append(
            (dt.datetime.fromisoformat(proof["marker"]["committed_at"]), sha, proof)
        )
    if not verified:
        return None, "no_settlement"
    _, sha, proof = max(verified, key=lambda v: (v[0], v[1]))
    if proof["post"] != post:
        return None, "declared_post_changed"
    field = pd.DataFrame(proof["labels"])
    active = field.loc[~field.result_status.isin(("cancelled", "excluded"))].copy()
    if set(active[KEYS[2:]].itertuples(index=False, name=None)) != keys:
        return None, "settled_field_changed"
    if not all(active.finish_order.eq(rank).sum() == 1 for rank in (1, 2, 3)):
        return None, "non_unique_top_three"
    payout = (
        next(
            receipt
            for receipt in proof["source"]["official_receipts"]
            if receipt["kind"] == "payouts"
        )["payouts"]["by_bet_type"].get("place")
        or {}
    )
    lines = payout.get("lines", []) if payout.get("state") == "complete" else []
    place, _ = long_dataset._label_place(
        field, [(r["numbers"][0], r["payout_yen"]) for r in lines]
    )
    active = active.assign(
        race_date=day,
        race_id=rid,
        win=active.finish_order.eq(1),
        top2=active.finish_order.le(2),
        top3=active.finish_order.le(3),
        training_eligible=True,
        place=active.horse_number.map(place),
        place_training_eligible=active.horse_number.isin(place),
    )
    return (active[KEYS + LABELS], sha), None


def observed_inputs(active_path, refs):
    saved = _sealed(REPLAY, "morning_sha")
    REQUIRE(
        saved["odd_prices_at_target_used"] is False
        and saved["morning_manifest"] == common.file_sha(MORNING)
        and saved["official_results"] == common.file_sha(RESULT_EVIDENCE),
        "SLOT_OBSERVED_BINDING_CHANGED",
    )
    source = refine.rank._manifest(MORNING, "jrdb-morning-dataset-v1")
    evidence = _sealed(RESULT_EVIDENCE, "report_sha")
    features = refine.rank._read(
        REPLAY, saved["files"]["morning-features.parquet"], None
    )
    labels = refine.rank._read(REPLAY, saved["files"]["morning-targets.parquet"], None)
    dates = set(labels.race_date)
    result_shas = {
        (row["date"], row["race_id"]): row["sha256"] for row in evidence["evidence"]
    }
    REQUIRE(
        len(result_shas) == saved["races"] == labels.race_id.nunique(),
        "SLOT_OBSERVED_COHORT_CHANGED",
    )
    captures = defaultdict(lambda: defaultdict(dict))
    for member in candidate_sources.morning_members(
        ROOT, forecast.KINDS, lambda _: False
    ):
        day = member.day.isoformat()
        if day in dates:
            captures[day][member.kind][member.source_id] = member
    frames, boundaries, exclusions = [], {}, Counter()
    now = dt.datetime.now(dt.UTC)
    historical = _sealed(refine.RELEASE / "manifest.json", "release_sha")
    archive_ready = dt.datetime.fromisoformat(historical["archive_ready_at"])
    for date, day_features in features.groupby("race_date", sort=True):
        day = dt.date.fromisoformat(date)
        meta = source["days"][date]
        raw = []
        all_refs = []
        for kind in sorted(forecast.KINDS):
            ref = meta["morning_sources"][kind]
            member = captures[date][kind][ref["source_id"]]
            REQUIRE(morning.reference(member) == ref, "SLOT_MORNING_MEMBER_CHANGED")
            if kind in morning.KINDS:
                raw.append(
                    ApprovedRaw(
                        kind,
                        f"{kind}{day:%y%m%d}.txt",
                        member.raw,
                        ref["member_sha256"],
                    )
                )
            all_refs.append(ref)
        formal = saved["recent_formal_sources"][date] + meta["history_sources"]
        history_cutoff = dt.datetime.fromisoformat(meta["cutoff"])
        REQUIRE(
            all(
                dt.datetime.fromisoformat(item["available_at"]) <= history_cutoff
                and item["data_date"] <= (day - dt.timedelta(days=7)).isoformat()
                for item in formal
            ),
            "SLOT_HISTORY_NOT_AVAILABLE",
        )
        ready_at = max(
            archive_ready,
            *(
                dt.datetime.fromisoformat(ref["available_at"])
                for ref in all_refs + formal
            ),
        )
        programs = _prepare(NativeEntryBundle(day, tuple(raw)), day)
        for rid, field in day_features.groupby("race_id", sort=False):
            pin = result_shas.get((date, rid))
            if pin is None and date != max(dates):
                continue
            program, entries = programs[rid]
            source_keys = {
                (horse, entry.horse_number)
                for entry, _, horse, *_ in entries
                if not entry.cancelled
            }
            REQUIRE(
                set(field[KEYS[2:]].itertuples(index=False, name=None)) == source_keys,
                "SLOT_OBSERVED_FIELD_CHANGED",
            )
            post = dt.datetime.combine(day, program.post_time, morning.JST)
            settlement, problem = _settled_field(date, rid, post, source_keys, now, pin)
            if problem:
                exclusions[problem] += 1
                continue
            target, outcome_sha = settlement
            if pin is not None:
                frozen = (
                    labels.loc[labels.race_id.eq(rid)]
                    .sort_values(KEYS)
                    .reset_index(drop=True)
                )
                matched = (
                    target.sort_values(KEYS)
                    .reset_index(drop=True)
                    .astype(frozen.dtypes.to_dict())
                )
                REQUIRE(matched.equals(frozen), "SLOT_FROZEN_RESULT_CHANGED")
            boundaries[date, rid] = post, ready_at, set(field.horse_number), outcome_sha
            frame = field.merge(target, on=KEYS, how="inner", validate="one_to_one")
            REQUIRE(len(frame) == len(target), "SLOT_JOIN_INCOMPLETE")
            frames.append(frame)
    rows = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    spec = common.read(active_path.with_name("model-inputs.json"))
    scores = _read_predictions(rows, spec, active_path.with_name("model.txt"))
    refs.update(
        {
            str(path): common.file_sha(path)
            for path in (MORNING, REPLAY, RESULT_EVIDENCE)
        }
    )
    return rows, scores, spec["temperatures"], boundaries, dict(exclusions)


def _tyb_rows(member):
    fields = {field.name: field for field in LAYOUT.fields}
    records, rejects, _ = split_records(member.raw, LAYOUT.record_length - 2)
    if rejects:
        return {}
    rows = defaultdict(dict)
    for line, _, raw in records:
        rid = race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is None:
            continue
        number = int(raw[8:10])
        REQUIRE(number not in rows[rid], "SLOT_TYB_DUPLICATE_RUNNER")
        values = {}
        for name in (*TYB_COLS, "cancelled", "post_time"):
            try:
                values[name] = decode_field(raw, fields[name], line)
            except JrdbDecodeError:
                values[name] = None
        rows[rid][number] = values
    return rows


def _tyb_matches(field, active, post):
    return (
        active <= field.keys()
        and all(type(row["cancelled"]) is bool for row in field.values())
        and {n for n, row in field.items() if row["cancelled"] is False} == active
        and all(field[n]["post_time"] == post.time() for n in active)
    )


def intraday_sources(boundaries):
    by_day = defaultdict(dict)
    for (day, rid), value in boundaries.items():
        by_day[day][rid] = value
    chosen = {slot: {} for slot in SLOTS}
    seen = Counter()

    def include(record):
        return (
            record["kind"] == "TYB"
            and record["day"] in by_day
            and record["variant"] in INTRADAY
        )

    for receipt, members in candidate_sources.archive_members(
        ROOT, {"TYB"}, lambda _: False, include=include
    ):
        for member in members:
            day = member.day.isoformat()
            fetched = morning.available(member)
            seen[day] += 1
            for rid, field in _tyb_rows(member).items():
                if rid not in by_day[day]:
                    continue
                post, ready, active, _ = by_day[day][rid]
                if fetched >= post or not _tyb_matches(field, active, post):
                    continue
                for slot, offset in SLOTS.items():
                    deadline = _deadline(post, offset)
                    if deadline is None or not ready <= deadline or fetched > deadline:
                        continue
                    key = day, rid
                    prior = chosen[slot].get(key)
                    candidate = fetched, member.source_id
                    if prior is not None and fetched == prior[0]:
                        REQUIRE(field == prior[4], "SLOT_TYB_AMBIGUOUS_CAPTURE")
                    if prior is None or candidate > prior[:2]:
                        chosen[slot][key] = (
                            *candidate,
                            receipt,
                            morning.reference(member),
                            field,
                        )
    return chosen, seen


def _normal(values, races, *, min_count=2):
    values = values.astype(float).replace([np.inf, -np.inf], np.nan)
    by = values.groupby(races, sort=False)
    observed = by.transform("count")
    scale = by.transform("std", ddof=0).where(lambda x: x > 1e-10)
    return (
        ((values - by.transform("mean")) / scale)
        .where(observed >= min_count)
        .fillna(0)
        .clip(-2.5, 2.5)
        .to_numpy()
    )


def _signals(rows, scores):
    race = rows.race_id
    signals = {"score_spread": _normal(pd.Series(scores), race)}
    fields = rows.assign(rest_days=np.log1p(rows.previous_days_ago.astype(float)))
    for name, columns in BLEND.items():
        signals[name] = sum(
            weight * _normal(fields[col], race) for col, weight in columns.items()
        )
    return signals


def _late_signals(rows):
    scope = rows.race_id
    paddock = rows.tyb_paddock_index.where(rows.tyb_paddock_index.ne(0))
    delta = rows.tyb_weight_diff.where(rows.tyb_weight.between(300, 650))
    load = (rows.tyb_carried_weight - rows.carried_weight).where(
        rows.tyb_carried_weight.between(40, 70)
    )
    return {
        "paddock": 0.70 * _normal(paddock, scope, min_count=3),
        "condition": -0.55 * _normal(delta.abs(), scope, min_count=3),
        "load": -0.40 * _normal(load, scope, min_count=3)
        + 0.25
        * _normal(
            rows.tyb_weight.where(rows.tyb_weight.between(300, 650)), scope, min_count=3
        )
        * np.where(rows.track_code.astype(int).eq(2), 1.0, 0.0),
    }


def _marginals(scores, sizes, temperatures):
    weights = np.stack(
        [
            refine.rank.race.probabilities(score / temp, sizes)
            for score, temp in zip(scores, temperatures, strict=True)
        ]
    )
    starts = np.r_[0, sizes.cumsum()[:-1]]
    output = np.empty((sizes.sum(), 3))
    for n in np.unique(sizes):
        idx = starts[sizes == n, None] + np.arange(n)
        win, second, third = weights[:, idx]
        pairs = (
            win[:, :, None]
            * second[:, None, :]
            / np.maximum(1 - second[:, :, None], 1e-15)
        )
        pairs[:, np.eye(n, dtype=bool)] = 0
        top2 = win + pairs.sum(axis=1)
        pairs /= np.maximum(1 - third[:, :, None] - third[:, None, :], 1e-15)
        top3 = top2 + third * (
            pairs.sum(axis=(1, 2))[:, None] - pairs.sum(axis=1) - pairs.sum(axis=2)
        )
        output[idx] = np.stack((win, top2, top3), axis=-1)
    REQUIRE(
        np.isfinite(output).all()
        and (np.diff(output, axis=1) >= -1e-10).all()
        and np.allclose(
            np.add.reduceat(output, starts, axis=0), (1, 2, 3), atol=1e-9, rtol=0
        )
        and output.min() >= -1e-10
        and output.max() <= 1 + 1e-10,
        "SLOT_PROBABILITIES_INVALID",
    )
    return output.clip(0, 1)


class Batch:
    def __init__(self, rows, scores, temps, *, late=False):
        self.rows, self.scores, self.temps = rows, scores, temps
        self.layout = refine.prev._fast_layout(rows)
        self.sizes = self.layout[0]
        self.base = refine._marginals(scores, self.sizes, temps)
        self.signals = _signals(rows, scores)
        self.late = _late_signals(rows) if late else {}

    def predict(self, recipe, *, morning_only=False):
        name = recipe["direction"]
        signal = self.signals[name]
        if not morning_only and name in self.late:
            signal = signal + self.late[name]
        profile = PROFILES[recipe["stage_profile"]]
        adjusted = [
            self.scores + recipe["weight"] * multiplier * signal
            for multiplier in profile
        ]
        return _marginals(adjusted, self.sizes, self.temps)

    def metrics(self, values):
        return refine.prev._scores(values, self.layout)

    def summary(self, values):
        rows = self.rows
        frames = [
            rows[KEYS].assign(**dict(zip(refine.rank.PREDICTIONS, a.T, strict=True)))
            for a in (self.base, values)
        ]
        return refine._summarize(rows, *frames)


def _slot_batch(slot, columns, observed, intraday):
    rows, scores, temps, boundaries, _ = observed
    offset = SLOTS[slot]
    cutoff = {}
    audit = []
    for key, (post, ready, active, outcome_sha) in boundaries.items():
        deadline = _deadline(post, offset)
        if deadline is None or ready > deadline:
            continue
        cutoff[key] = deadline
        source = intraday.get(key)
        audit.append(
            {
                "date": key[0],
                "race_id": key[1],
                "declared_post": post.isoformat(),
                "cutoff": deadline.isoformat(),
                "morning_ready": ready.isoformat(),
                "runners": len(active),
                "official_result_commit_file_sha256": outcome_sha,
                "tyb": None
                if source is None
                else {**source[3], "receipt_sha": source[2]},
            }
        )
    key_rows = list(rows[KEYS[:2]].itertuples(index=False, name=None))
    eligible = np.array([key in cutoff for key in key_rows])
    test = rows.loc[eligible, columns].reset_index(drop=True)
    sources = [
        intraday.get(key) for key, use in zip(key_rows, eligible, strict=True) if use
    ]
    for name in TYB_COLS:
        test[f"tyb_{name}"] = np.array(
            [
                float(source[4][n][name])
                if source is not None and source[4][n][name] is not None
                else np.nan
                for n, source in zip(test.horse_number, sources, strict=True)
            ]
        )
    REQUIRE(eligible.any(), "SLOT_EMPTY_OBSERVED_COHORT")
    return Batch(test, scores[eligible], temps, late=True), audit


def _board(batch, trials):
    baseline = batch.metrics(batch.base)
    out = []
    for recipe in trials:
        values = batch.predict(recipe)
        scored = batch.metrics(values)
        record = {
            "recipe_id": recipe["recipe_id"],
            "metrics": scored,
            "delta": {key: scored[key] - baseline[key] for key in METRICS},
            "prediction_sha": _hash(values),
        }
        signal = batch.late.get(recipe["direction"])
        if signal is not None and np.any(signal):
            morning = batch.predict(recipe, morning_only=True)
            reference = batch.metrics(morning)
            record["tyb_only_delta"] = {
                key: scored[key] - reference[key] for key in METRICS
            }
        out.append(record)
    return baseline, out


def _pick(board):
    return {
        key: min(board, key=lambda row: (row["metrics"][key], row["recipe_id"]))[
            "recipe_id"
        ]
        for key in METRICS
    }


def _all_better(row):
    return all(row["delta"][metric] < -1e-12 for metric in METRICS)


def _agreement(boards):
    improvements = [
        {
            key: {row["recipe_id"] for row in board if row["delta"][key] < -1e-12}
            for key in METRICS
        }
        for board in boards
    ]
    repeated = {
        key: set.intersection(*(year[key] for year in improvements)) for key in METRICS
    }
    return {
        **{key: len(value) for key, value in repeated.items()},
        "all_three": len(set.intersection(*repeated.values())),
    }


def _shortlist(batch, trial_map, choice):
    return {
        k: {"recipe": trial_map[v], **batch.summary(batch.predict(trial_map[v]))}
        for k, v in choice.items()
    }


def run(output):
    store = ArtifactStore(output.resolve())
    active_path = serving.refined_release_path(ROOT)
    active = serving.active_release(ROOT, now=dt.datetime.now(dt.UTC))
    release = _sealed(active_path, "release_sha")
    REQUIRE(
        active is not None and active["release_sha"] == release["release_sha"],
        "SLOT_ACTIVE_RELEASE_CHANGED",
    )
    refs = {str(active_path): common.file_sha(active_path)}
    for name, expected in release["files"].items():
        path = active_path.with_name(name)
        REQUIRE(common.file_sha(path) == expected, "SLOT_ACTIVE_ARTIFACT_CHANGED")
        refs[str(path)] = expected
    trials = recipes()
    trial_map = {p["recipe_id"]: p for p in trials}
    experiment = common.seal(
        {
            "model": release["model"],
            "active_release_sha": release["release_sha"],
            "recipe": release["recipe"],
            "slots_minutes": SLOTS,
            "weights": WEIGHTS,
            "stage_profiles": PROFILES,
            "morning_directions": BLEND,
            "tyb_predictors": TYB_COLS,
            "tyb_variants": sorted(INTRADAY),
            "uses_current_jra_win_or_place_odds": False,
            "uses_current_jrdb_tyb_odds_or_composite": False,
            "uses_fixed_kyi_reference_and_past_jrdb_odds": True,
            "prospective_holdout": False,
            "selection": "Freeze per-metric 2025 winners before the observed boards. Observed winners are exploratory.",
            "historic_limit": "Revised archives are morning-feature proxies, never treated as timed snapshots.",
            "source_files": {
                str(path): common.file_sha(path)
                for path in (
                    Path(__file__),
                    Path(refine.__file__),
                    Path(candidate_sources.__file__),
                )
            },
        },
        "registration_sha",
    )
    store.write_json("registration.json", experiment)
    store.write_json("proposals.json", trials)
    historical, historical_boards, frozen = {}, [], None
    for year, batch in historic_batches(active_path, release, refs):
        baseline, board = _board(batch, trials)
        historical_boards.append(board)
        if year == 2025:
            frozen = _pick(board)
            store.write_json("frozen-finalists.json", frozen)
        store.write_json(f"historical/{year}-300.json", board)
        historical[str(year)] = {
            "races": len(batch.sizes),
            "days": int(batch.rows.race_date.nunique()),
            "baseline": baseline,
            "frozen_finalists": _shortlist(batch, trial_map, frozen),
        }
        print(f"{year} archive {len(batch.sizes)} races | {len(board)}/300", flush=True)
    observed = observed_inputs(active_path, refs)
    intraday, seen = intraday_sources(observed[3])
    slots, observed_boards = {}, []
    for slot, sources in intraday.items():
        batch, audit = _slot_batch(slot, list(observed[0].columns), observed, sources)
        expected, board = _board(batch, trials)
        observed_boards.append(board)
        winners = _pick(board)
        metric_counts = {
            key: sum(row["delta"][key] < -1e-12 for row in board) for key in METRICS
        }
        valid_place = batch.rows.place_training_eligible
        by_date = batch.rows.groupby("race_date").race_id.nunique().to_dict()
        joint = [item for item in board if _all_better(item)]
        balanced = min(
            joint,
            key=lambda item: (item["delta"]["winner_nll"], item["recipe_id"]),
            default=None,
        )
        support = {}
        for name, signal in batch.late.items():
            coverage = batch.rows.loc[np.abs(signal) > 1e-12, KEYS[:2]]
            support[name] = int(len(coverage.drop_duplicates()))
        store.write_json(f"slots/{slot}-300.json", board)
        store.write_json(f"slots/{slot}-timing-evidence.json", audit)
        slots[slot] = {
            "races": len(batch.sizes),
            "races_by_date": by_date,
            "horses": len(batch.rows),
            "payout_verified_races": int(
                batch.rows.loc[valid_place, "race_id"].nunique()
            ),
            "tyb_whole_field_races": len(sources),
            "tyb_nonzero_races_by_direction": support,
            "completed": len(board),
            "unique_predictions": len({r["prediction_sha"] for r in board}),
            "baseline": expected,
            "improved_count": metric_counts,
            "improved_all_three_count": len(joint),
            "best_win_among_joint_improvements": None
            if balanced is None
            else {"recipe": trial_map[balanced["recipe_id"]], **balanced},
            "frozen_finalists": _shortlist(batch, trial_map, frozen),
            "exploratory_best": {
                k: {
                    "recipe": trial_map[v],
                    **next(row for row in board if row["recipe_id"] == v),
                }
                for k, v in winners.items()
            },
        }
        print(
            f"{slot} {len(batch.sizes)} races, TYB {len(sources)} | {len(board)}/300",
            flush=True,
        )
    report = common.seal(
        {
            "registration_sha": experiment["registration_sha"],
            "baseline_model": release["model"],
            "completed": sum(row["completed"] for row in slots.values()),
            "historical": historical,
            "slots": slots,
            "observation": "Frozen morning cohort plus any newly settled same-day morning fields on its last meeting. Exact cutoff replay.",
            "excluded_post_or_result_evidence": observed[4],
            "consistently_improved_counts": {
                "all_three_archive_years": _agreement(historical_boards),
                "all_three_archive_years_and_all_observed_slots": _agreement(
                    historical_boards + observed_boards
                ),
            },
            "tyb_capture_receipts_by_date": dict(seen),
            "inputs": refs,
            "output_shas": {
                str(path.relative_to(store.root)): common.file_sha(path)
                for path in sorted(store.root.rglob("*.json"))
                if path.name != "report.json"
            },
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
