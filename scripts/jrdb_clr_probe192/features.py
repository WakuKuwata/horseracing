"""Causal workout baselines and delayed, source-snapshotted opponent strength.

Only new192 artifacts may be written. All190 cells/order and eligibility remain
unchanged. Raw numeric zero is an observation; unknown measurements stay NA.
"""

from __future__ import annotations

from collections import defaultdict, deque
import argparse
import datetime as dt
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179 import records, store
from horseracing_training.source_exclusive180.runner import _eligible
from scripts.jrdb_race_probe190 import features as parent
from scripts.jrdb_production187 import past

ROOT = Path(__file__).resolve().parents[2]
KEYS = tuple(parent.KEYS)
R_NUM = tuple(parent.R_NUM)
WORKOUT_SIGNALS = ("jrdb179_workout_index", "jrdb179_finish_index")
W_NUM = tuple(f"jrdb192_w_{alias}_{suffix}" for alias in ("workout", "finish") for suffix in (
    "own3_delta", "own3_valid_count", "own3_valid_fraction", "trainer_course_delta",
    "trainer_course_log1p_count", "trainer_course_coverage", "trainer_course_baseline_known"))
OPP_NUM = (
    "jrdb192_o_elo_centered", "jrdb192_o_log1p_valid_updates",
    "jrdb192_o_mean3_opponent_elo_centered", "jrdb192_o_mean3_pairwise_residual",
    "jrdb192_o_mean3_opponent_known_fraction", "jrdb192_o_valid_opponent_snapshots_last3",
)
W_DEFINITION = {
    "signals": WORKOUT_SIGNALS, "features": W_NUM,
    "source": "immutable190 prior actual native starts and their already-qualified CYB numeric inputs; no outcome/status filtering",
    "own3": "latest3 native starts with source_date<=target_date-7, selected before measurement missingness; median over valid values, no older fallback",
    "own3_valid_count": "number finite measurements in selected3; zero if none selected",
    "own3_valid_fraction": "finite measurements / selected starts; no selected starts => NA",
    "window": "source dates [target_date-736,target_date-7] inclusive,730 calendar dates",
    "global_population": "all source starts regardless trainer/course identity; count only finite measurements for mean",
    "course_population": "known CYB course_type1/2/3; source trainer may be unknown",
    "trainer_course_population": "known native JRDB trainer namespace and known CYB course_type; source-time identity, no reassignment",
    "group_coverage": "finite signal count / all matched trainer-course native starts in window; zero denominator => NA",
    "hierarchy": "global_mean; course=(course_sum+200*global_mean)/(course_valid_n+200); trainer_course=(tc_sum+20*course)/(tc_valid_n+20)",
    "known_new_group": "zero group count may shrink to known course/global; log1p count0 is0; coverageNA if no starts",
    "unknown_trainer_or_course": "all four hierarchical fields NA, no pooled unknown bucket",
    "baseline_known": "1 iff prior global finite mean exists for signal, independent of current measurement;0 if no global evidence;NA for unknown current group identity",
    "current_delta": "current measurement minus baseline, NA if either unknown",
    "trainer_unknown": "missing,invalid namespace,or code00000; validnamespace jrdb:trainer:5digits",
    "numeric_zero": "preserved as a measured value", "future_or_same_day_source": False,
}
OPP_DEFINITION = {
    "features": OPP_NUM, "initial_internal_prior": 1500., "K": 32., "logistic_scale": 400.,
    "source": "complete eligible immutable190 prior native full race fields, tied to frozen formal SED originals",
    "source_qualification": "entire race eligible,race_ok,complete_results; all finished,finite positive integer rank<=fieldsize; group count=fieldsize;unique winner; no row drop",
    "formal_head_count": "nominal declaration count including rawrank00 abnormal1cancelled/2excluded; not the pairwise denominator. Positive-formal actual participant keys must exactly match native validfield; reportedheadcount must equal all rawrecords.",
    "invalid_source": "no rating update; each native start still occupies latest3 history with NA source metrics",
    "availability": "source raceD result event becomes availableD+7; atdayT firstapplyeventsavailable<=T thenemitfeatures before scheduling outcomesT",
    "source_snapshot": "sourceD ratings are frozen after applying eventsavailable<=D, hence underlying result dates<=D-7; no later-opponent recomputation",
    "pairwise_actual": "mean over other actual starters of 1 if lower finish rank,0.5 if tie,0otherwise",
    "pairwise_expected": "mean_j 1/(1+10**((rating_j-rating_i)/400)); internal1500 prior only if never updated",
    "update": "32*(actual-expected), scheduledD+7; all same availability day deltas summed deterministically and applied in one batch",
    "own_output": "rating-1500 only after>=1validappliedupdate,otherwiseNA; log1p updatecount remains0",
    "latest3": "latest3 native startsD<=T-7 before source validity or missing checks; invalid consumes slot, never older fallback",
    "opponent_strength": "mean pre-source rating of other horses with>=1validupdate only, centered1500; allunknown=>NA",
    "mean3": "mean over finite values within already-selected3, min1; residual actual-expected, knownfraction knownopponents/(N-1);invalid source metricsNA",
    "valid_opponent_snapshots_last3": "count finite opponent-strength snapshots in selected3,0 if no source or allunknown",
    "current_declared_peer_inputs": False, "target_outcomes_used_before_availability": False,
}
DEFINITION = {"version": "jrdb-clr-probe192-workout-opponent-v1", "W": W_DEFINITION, "OPP": OPP_DEFINITION,
              "existing190_cells_changed": False, "source_lag_days": 7, "historical_revised": True,
              "historical_point_in_time_proven": False, "automatic_adoption": False}
SCHEMA_SHA = records.identity_sha(DEFINITION)
PARENT_MANIFEST = ROOT / "artifacts/jrdb-race-probe190/dataset/manifest.json"
PARENT_MANIFEST_FILE_SHA = "0e33f119993c96d87930606dada797b5a9e6c28b09e615314b8e6cdc442aee70"
PARENT_DATA_FILE_SHA = "e593507de8bd45bda609dac43af1ceb4ad743676a5c5cacc67d2e7f83e5b1355"
PARENT_REGISTRATION = ROOT / "artifacts/jrdb-race-probe190/training/registration.json"
PARENT_REGISTRATION_FILE_SHA = "764567776649befe075866646f7b66d7da43eb370f027d166097c0d908f4e4ce"
read, file_sha, regular = parent.read, parent.file_sha, parent.regular


class FeatureNotReady(ValueError):
    pass


def require(value, reason):
    if not value:
        raise FeatureNotReady(reason)


def required_code_paths():
    return set(parent.required_code_paths()) | {str(Path(__file__).resolve()), str(Path(past.__file__).resolve())}


def _inputs(base):
    keys = parent.native_keys(base)
    require(not keys.duplicated(["horse_id", "race_date"]).any(), "192_HORSE_DAY_AMBIGUOUS")
    days = pd.to_datetime(keys.race_date).to_numpy(dtype="datetime64[D]").astype(np.int64)
    order = keys.assign(_position=np.arange(len(keys))).sort_values(["race_date", "race_id", "horse_number"])
    return keys, days, order._position.to_numpy(int)


def _trainer(value):
    if pd.isna(value):
        return None
    text = str(value)
    return text if re.fullmatch(r"jrdb:trainer:\d{5}", text) and not text.endswith(":00000") else None


def _course(value):
    if pd.isna(value):
        return None
    return str(value) if str(value) in {"1", "2", "3"} else None


def _stats():
    return [0, np.zeros(2, dtype=np.int64), np.zeros(2, dtype=float)]


def _change(stats, value, sign):
    known = np.isfinite(value)
    stats[0] += sign
    stats[1] += known.astype(np.int64) * sign
    stats[2] += np.where(known, value, 0.) * sign


def build_workout(base):
    """PureW14; a rolling-window source population independent of target labels."""
    require(set(WORKOUT_SIGNALS + ("trainer_id", "jrdb179_course_type")) <= set(base), "192_W_INPUT_COLUMNS_MISSING")
    keys, days, order = _inputs(base)
    values = base[list(WORKOUT_SIGNALS)].apply(pd.to_numeric, errors="raise").to_numpy(float)
    require((np.isfinite(values) | np.isnan(values)).all(), "192_W_NONFINITE_INPUT")
    trainers = [_trainer(v) for v in base.trainer_id]
    courses = [_course(v) for v in base.jrdb179_course_type]
    horses = keys.horse_id.to_numpy()
    histories = defaultdict(lambda: deque(maxlen=3))
    groups, course_groups, global_stats = {}, {}, _stats()
    result = np.full((len(base), 14), np.nan)
    active = deque()
    cursor = 0

    def update(index, sign):
        value, trainer, course = values[index], trainers[index], courses[index]
        _change(global_stats, value, sign)
        if course is not None:
            _change(course_groups.setdefault(course, _stats()), value, sign)
            if trainer is not None:
                _change(groups.setdefault((trainer, course), _stats()), value, sign)

    for day in np.unique(days):
        cutoff, earliest = day - 7, day - 736
        while cursor < len(order) and days[order[cursor]] <= cutoff:
            index = int(order[cursor])
            histories[horses[index]].append(index)
            active.append(index)
            update(index, 1)
            cursor += 1
        while active and days[active[0]] < earliest:
            update(active.popleft(), -1)
        for target in np.flatnonzero(days == day):
            history = list(histories.get(horses[target], ()))
            matrix = values[history] if history else np.empty((0, 2))
            trainer, course = trainers[target], courses[target]
            group = groups.get((trainer, course), _stats())
            course_stat = course_groups.get(course, _stats())
            for signal in range(2):
                offset = signal * 7
                measured = matrix[:, signal][np.isfinite(matrix[:, signal])] if len(matrix) else np.array([])
                n = len(measured)
                result[target, offset + 1] = n
                if history:
                    result[target, offset + 2] = n / len(history)
                if n and np.isfinite(values[target, signal]):
                    result[target, offset] = values[target, signal] - float(np.median(measured))
                if trainer is None or course is None:
                    continue
                result[target, offset + 4] = np.log1p(group[1][signal])
                if group[0]:
                    result[target, offset + 5] = group[1][signal] / group[0]
                known = global_stats[1][signal] > 0
                result[target, offset + 6] = float(known)
                if not known:
                    continue
                global_mean = global_stats[2][signal] / global_stats[1][signal]
                course_mean = (course_stat[2][signal] + 200 * global_mean) / (course_stat[1][signal] + 200)
                mean = (group[2][signal] + 20 * course_mean) / (group[1][signal] + 20)
                if np.isfinite(values[target, signal]):
                    result[target, offset + 3] = values[target, signal] - mean
    return pd.DataFrame(result, columns=W_NUM, index=base.index)


def source_races(base):
    """Qualify whole prior fields; invalid races still remain native history slots."""
    keys, days, order = _inputs(base)
    required = {"result_status", "finish_order", "won", "field_size", "race_ok", "complete_results"}
    require(required <= set(base), "192_OPP_FINISH_COLUMNS_MISSING")
    eligible_keys = set(_eligible(base).race_id)
    ranks = pd.to_numeric(base.finish_order, errors="coerce").to_numpy(float)
    states = base.result_status.astype(str).to_numpy()
    fields = pd.to_numeric(base.field_size, errors="coerce").to_numpy(float)
    races, excluded = [], defaultdict(list)
    groups = keys.assign(_position=np.arange(len(keys))).groupby("race_id", sort=True)
    for race, group in groups:
        positions = group.sort_values(["horse_number", "horse_id"])._position.to_numpy(int)
        n = len(positions)
        reason = None
        if not np.all(states[positions] == "finished"):
            reason = "NONFINISHED_IN_FIELD"
        elif not np.all(np.isfinite(ranks[positions]) & (ranks[positions] >= 1)
                        & (ranks[positions] <= n) & (ranks[positions] == np.floor(ranks[positions]))):
            reason = "INVALID_FINISH_RANK"
        elif n < 2 or not np.all(fields[positions] == n):
            reason = "INCOMPLETE_NATIVE_FIELD"
        elif race not in eligible_keys:
            reason = "OTHER_COMPLETE_ELIGIBLE_GATE"
        if reason:
            excluded[reason].append(str(race))
        races.append({"race_id": str(race), "day": int(days[positions[0]]),
                      "positions": positions, "valid": reason is None, "reason": reason})
    races.sort(key=lambda r: (r["day"], r["race_id"]))
    audit = {"source_races": len(races), "valid_source_races": sum(r["valid"] for r in races),
             "valid_source_rows": sum(len(r["positions"]) for r in races if r["valid"]),
             "excluded_race_ids_by_reason": dict(excluded),
             "excluded_counts": {k: len(v) for k, v in excluded.items()}}
    return keys, days, ranks, races, audit


def build_opponent(base, *, return_events=False):
    """PureOPP6 with delayed feedback, frozen source snapshots and invalid slots."""
    keys, days, ranks, races, audit = source_races(base)
    horses = keys.horse_id.to_numpy()
    result = np.full((len(base), 6), np.nan)
    ratings, counts = defaultdict(lambda: 1500.), defaultdict(int)
    histories = defaultdict(lambda: deque(maxlen=3))
    pending = defaultdict(list)
    sources_by_day = defaultdict(list)
    for race in races:
        sources_by_day[race["day"]].append(race)
    events = []
    for day in np.unique(days):
        # Events carry source date+7. This is not an additional seven-day lag.
        available = sorted(d for d in pending if d <= day)
        for available_day in available:
            scheduled = sorted(pending.pop(available_day), key=lambda e: (e["race_id"], e["horse_id"]))
            sums = defaultdict(list)
            for event in scheduled:
                hid = event["horse_id"]
                histories[hid].append((event["opponent_strength"], event["residual"], event["opponent_known_fraction"]))
                if event["valid"]:
                    sums[hid].append(event["delta"])
                    counts[hid] += 1
            for hid in sorted(sums):
                ratings[hid] += float(np.sum(sums[hid], dtype=np.float64))
        targets = np.flatnonzero(days == day)
        for target in targets:
            hid = horses[target]
            count = counts.get(hid, 0)
            if count:
                result[target, 0] = ratings[hid] - 1500.
            result[target, 1] = np.log1p(count)
            history = list(histories.get(hid, ()))
            result[target, 5] = 0
            if history:
                matrix = np.array(history, dtype=float)
                for column in range(3):
                    finite = matrix[:, column][np.isfinite(matrix[:, column])]
                    if len(finite):
                        result[target, column + 2] = float(np.mean(finite))
                result[target, 5] = int(np.isfinite(matrix[:, 0]).sum())
        # Every race of D uses the same pre-D outcome snapshot; no update occurs
        # until D+7, even when IDs or input rows are permuted within the day.
        for race in sources_by_day[int(day)]:
            positions = race["positions"]
            participants = [str(horses[i]) for i in positions]
            n = len(positions)
            pre = np.array([ratings.get(h, 1500.) for h in participants])
            known = np.array([counts.get(h, 0) > 0 for h in participants])
            snapshot_sha = records.identity_sha({"horses": participants, "ratings": pre.tolist(), "known": known.tolist()})
            if race["valid"]:
                less = ranks[positions, None] < ranks[None, positions]
                ties = ranks[positions, None] == ranks[None, positions]
                score = (less.sum(axis=1) + .5 * (ties.sum(axis=1) - 1)) / (n - 1)
                difference = np.clip((pre[None, :] - pre[:, None]) / 400., -300, 300)
                expectation = ((1 / (1 + np.power(10., difference))).sum(axis=1) - .5) / (n - 1)
                residual = score - expectation
            for i, hid in enumerate(participants):
                other_known = known.copy()
                other_known[i] = False
                valid = race["valid"]
                event = {"horse_id": hid, "race_id": race["race_id"], "source_day": int(day),
                         "available_day": int(day + 7), "valid": valid,
                         "delta": float(32 * residual[i]) if valid else 0.,
                         "opponent_strength": float(np.mean(pre[other_known]) - 1500.) if valid and other_known.any() else np.nan,
                         "residual": float(residual[i]) if valid else np.nan,
                         "opponent_known_fraction": float(other_known.sum() / (n - 1)) if valid else np.nan,
                         "source_own_rating_internal": float(pre[i]), "source_own_rating_known": bool(known[i]),
                         "source_rating_snapshot_sha": snapshot_sha,
                         "source_reason": race["reason"]}
                pending[int(day + 7)].append(event)
                if return_events:
                    events.append(event)
    audit["valid_updates_applied_by_final_target"] = int(sum(counts.values()))
    audit["pending_events_after_final_target"] = sum(len(v) for v in pending.values())
    audit["pending_valid_updates_after_final_target"] = sum(e["valid"] for v in pending.values() for e in v)
    audit["pending_invalid_history_slots_after_final_target"] = sum(not e["valid"] for v in pending.values() for e in v)
    frame = pd.DataFrame(result, columns=OPP_NUM, index=base.index)
    return frame, audit, pd.DataFrame(events) if return_events else None


def build_rows(base, *, return_events=False):
    require(not set(W_NUM + OPP_NUM).intersection(base), "192_COLUMNS_PREEXIST")
    workout = build_workout(base)
    opponent, audit, events = build_opponent(base, return_events=return_events)
    result = base.copy()
    for column in W_NUM:
        result[column] = workout[column].to_numpy(float)
    for column in OPP_NUM:
        result[column] = opponent[column].to_numpy(float)
    require(result[list(base)].equals(base), "192_EXISTING_CELLS_CHANGED")
    return result, audit, events


def decode_formal_labels(raw, day):
    framed, rejected, _ = parent.decode.split_records(raw, past.SED_LAYOUT.record_length - 2)
    require(framed and not rejected, "192_FORMAL_FRAMING_INVALID")
    wanted = {"horse_number", "blood_reg_no", "race_date", "finish_order", "head_count", "abnormal_code"}
    fields = [f for f in past.SED_LAYOUT.fields if f.name in wanted]
    rows = []
    for line, _, record in framed:
        values = {f.name: parent.decode.decode_field(record, f, line) for f in fields}
        race = parent.ids.race_id_from_key(record[:8].decode("ascii"), file_year=day.year)
        if race is None:
            continue
        require(values["race_date"] == day, "192_FORMAL_SOURCE_DAY_DIFFERS")
        horse = parent.ids.horse_id_from_blood_no(values["blood_reg_no"], race_year=day.year)
        require(horse is not None, "192_FORMAL_HORSE_ID_UNRESOLVED")
        rows.append((race, horse, values["horse_number"], day.isoformat(), values["finish_order"],
                     values["head_count"], values["abnormal_code"]))
    return pd.DataFrame(rows, columns=list(KEYS) + ["finish_order", "head_count", "abnormal_code"])


def bind_formal_labels(base, formal):
    """Assert actual participants, while documenting nominal nonstarter counts."""
    formal_keys = parent.native_keys(formal)
    formal = pd.concat([formal_keys, formal[["finish_order", "head_count", "abnormal_code"]].reset_index(drop=True)], axis=1)
    formal = formal.rename(columns={"finish_order": "formal_finish_order", "head_count": "formal_head_count", "abnormal_code": "formal_abnormal_code"})
    joined = parent.native_keys(base).merge(formal, on=list(KEYS), how="left", validate="one_to_one", indicator=True)
    require(joined._merge.eq("both").all(), "192_NATIVE_FORMAL_LABEL_IDENTITY_MISSING")
    finished = base.result_status.eq("finished").to_numpy(bool)
    native_ranks = pd.to_numeric(base.finish_order, errors="coerce").to_numpy(float)
    formal_ranks = pd.to_numeric(joined.formal_finish_order, errors="coerce").to_numpy(float)
    require(np.array_equal(native_ranks[finished], formal_ranks[finished], equal_nan=True),
            "192_FINISHED_NATIVE_FORMAL_LABELS_DIFFER")
    valid_ids = set(_eligible(base).race_id)
    valid_native = parent.native_keys(base).loc[base.race_id.isin(valid_ids).to_numpy(), list(KEYS)]
    valid_raw = formal.loc[formal.race_id.isin(valid_ids)].copy()
    positive = valid_raw.loc[pd.to_numeric(valid_raw.formal_finish_order, errors="coerce").ge(1)]
    actual_check = valid_native.merge(positive[list(KEYS)], on=list(KEYS), how="outer", indicator=True, validate="one_to_one")
    require(actual_check._merge.eq("both").all(), "192_FORMAL_ACTUAL_PARTICIPANTS_DIFFER")
    grouped = valid_raw.groupby("race_id").formal_head_count.agg(["size", "nunique", "first"])
    require(grouped["nunique"].eq(1).all() and grouped["size"].eq(grouped["first"]).all(),
            "192_FORMAL_NOMINAL_RECORD_COUNT_DIFFERS")
    extra_check = valid_raw.merge(valid_native, on=list(KEYS), how="left", indicator=True, validate="one_to_one")
    extras = extra_check.loc[extra_check._merge.eq("left_only")]
    require(extras.formal_abnormal_code.isin([1, 2]).all()
            and pd.to_numeric(extras.formal_finish_order, errors="coerce").eq(0).all(),
            "192_FORMAL_EXTRA_NOT_UNRANKED_NONSTARTER")
    target_valid = base.race_id.isin(valid_ids).to_numpy(bool)
    native_size = pd.to_numeric(base.field_size, errors="coerce").to_numpy(float)
    nominal = pd.to_numeric(joined.formal_head_count, errors="coerce").to_numpy(float)
    labels = joined.drop(columns="_merge")
    return labels, {"formal_native_rows_matched": len(base),
                    "native_finished_labels_exact": int(finished.sum()),
                    "nonfinished_rows_excluded_from_rating_sources": int((~finished).sum()),
                    "valid_source_races_actual_participant_set_exact": len(valid_ids),
                    "valid_source_actual_participants_exact": len(valid_native),
                    "nominal_headcount_matches_all_formal_records": True,
                    "nominal_headcount_differs_actual_N_rows": int((target_valid & (nominal != native_size)).sum()),
                    "extra_nominal_records": len(extras),
                    "extra_nonstarter_abnormal_counts": {str(int(k)): int(v) for k, v in extras.formal_abnormal_code.value_counts().items()},
                    "finished_native_and_formal_ranks_identical": True,
                    "nonfinished_formal_zero_rank_not_imputed": True}


def verify_formal_labels(base):
    require(file_sha(parent.PAST_BUNDLE) == parent.PAST_BUNDLE_SHA, "192_FORMAL_BUNDLE_CHANGED")
    bundle = parent.parent_runner.sealed(read(parent.PAST_BUNDLE), "receipt_sha")
    require(file_sha(bundle["proof_path"]) == bundle["proof_file_sha"], "192_FORMAL_PROOF_CHANGED")
    selected = read(bundle["proof_path"])["selected"]
    require(len(selected) == 2144, "192_FORMAL_FILE_COVERAGE_CHANGED")
    pieces = []
    for item in selected:
        receipt = item["receipt"]
        require(receipt["source"] == "jrdb" and receipt["kind"] == "SED" and receipt["edition"] == "formal"
                and item["receipt_sha"] == records.identity_sha(receipt)
                and file_sha(regular(item["path"])) == receipt["sha256"], "192_FORMAL_ORIGINAL_INVALID")
        pieces.append(decode_formal_labels(regular(item["path"]).read_bytes(), dt.date.fromisoformat(receipt["data_date"])))
    labels, audit = bind_formal_labels(base, pd.concat(pieces, ignore_index=True))
    audit.update(formal_original_files=len(selected), source_receipts_sha=records.identity_sha(selected))
    return labels, audit


def prepare(out, *, clock=lambda: dt.datetime.now(dt.UTC)):
    out = Path(out).absolute()
    require(out == ROOT / "artifacts/jrdb-clr-probe192/dataset" and ".." not in out.parts,
            "192_OUTPUT_SCOPE_INVALID")
    require(not (out / "manifest.json").exists(), "192_DATASET_ALREADY_COMPLETE")
    started = records.aware_utc(clock())
    pins = {p: file_sha(regular(p)) for p in sorted(required_code_paths())}
    require(file_sha(PARENT_MANIFEST) == PARENT_MANIFEST_FILE_SHA
            and file_sha(PARENT_REGISTRATION) == PARENT_REGISTRATION_FILE_SHA,
            "192_PARENT_RECEIPT_CHANGED")
    proof = parent.parent_runner.sealed(read(PARENT_MANIFEST), "manifest_sha")
    require(proof["status"] == "DATA_READY" and proof["schema_sha"] == parent.SCHEMA_SHA,
            "192_PARENT_SCHEMA_CHANGED")
    parent_registration = parent.parent_runner.sealed(read(PARENT_REGISTRATION), "registration_sha")
    require(parent_registration["dataset_manifest_file_sha"] == PARENT_MANIFEST_FILE_SHA,
            "192_PARENT_REGISTRATION_DATA_DIFFERS")
    info = proof["dataset"]
    require(file_sha(regular(info["path"])) == info["file_sha"] == PARENT_DATA_FILE_SHA,
            "192_PARENT_DATA_CHANGED")
    require(all(file_sha(regular(p)) == h for p, h in proof["code_hashes"].items()),
            "192_PARENT_BUILDER_CHANGED")
    source_path = proof["raw_source_audit_path"]
    require(file_sha(regular(source_path)) == proof["raw_source_audit_file_sha"], "192_RAW_LINEAGE_CHANGED")
    source = parent.parent_runner.sealed(read(source_path), "source_sha")
    raw_refs = source["physical_references"]
    require(all(file_sha(regular(p)) == h for p, h in raw_refs.items()), "192_ORIGINAL_CHANGED")
    input_files = {str(PARENT_MANIFEST): PARENT_MANIFEST_FILE_SHA,
                   str(PARENT_REGISTRATION): PARENT_REGISTRATION_FILE_SHA,
                   info["path"]: info["file_sha"], source_path: proof["raw_source_audit_file_sha"]}
    # Formal origin of all native source rows is inherited from the verified190
    # source closure, not a second unverified external result table.
    formal_bundle = read(parent.PAST_BUNDLE)
    require(file_sha(parent.PAST_BUNDLE) == parent.PAST_BUNDLE_SHA
            and formal_bundle["facts_rows"] == 937475, "192_FORMAL_FACT_LINEAGE_CHANGED")
    input_files[str(parent.PAST_BUNDLE)] = parent.PAST_BUNDLE_SHA
    input_files[formal_bundle["facts_path"]] = formal_bundle["facts_file_sha"]
    input_files[formal_bundle["proof_path"]] = formal_bundle["proof_file_sha"]
    require(all(file_sha(regular(p)) == h for p, h in input_files.items()), "192_INPUT_CHANGED")
    base = pd.read_parquet(info["path"])
    require(len(base) == 937475 and len(base.columns) == 190 and len(_eligible(base)) == 895515,
            "192_PARENT_POPULATION_CHANGED")
    formal_labels, formal_audit = verify_formal_labels(base)
    rows, opponent_audit, events = build_rows(base, return_events=True)
    require(rows[list(base)].equals(base) and _eligible(rows)[list(base)].equals(_eligible(base)),
            "192_PARENT_CELLS_OR_ELIGIBLE_CHANGED")
    require(len(rows.columns) == 210 and len(events) == len(base), "192_OUTPUT_POPULATION_CHANGED")
    destination = store.ArtifactStore(out)
    outputs = {}
    for name, frame in (("rows", rows), ("opponent_events", events), ("formal_labels", formal_labels)):
        path = destination.write_parquet(name + ".parquet", frame)
        require(pd.read_parquet(path).equals(frame), "192_PERSISTED_VALUES_CHANGED")
        outputs[name] = {"path": str(path), "file_sha": file_sha(path), "rows": len(frame), "columns": len(frame.columns)}
    audit_value = {"status": "SOURCE_AND_TEMPORAL_LINEAGE_VERIFIED", "input_files": input_files,
                   "physical_references": raw_refs, "parent190_source_audit": {"path": source_path, "file_sha": proof["raw_source_audit_file_sha"]},
                   "formal_facts_lineage": {"bundle_path": str(parent.PAST_BUNDLE), "bundle_file_sha": parent.PAST_BUNDLE_SHA,
                       "facts_path": formal_bundle["facts_path"], "facts_file_sha": formal_bundle["facts_file_sha"],
                       "source_note": "past native finish_order/result_status from immutable190; canonical formal SED native identity/source closure verified in190"},
                   "formal_label_verification": formal_audit,
                   "opponent_source_audit": opponent_audit, "HTTP": 0, "database_reads": 0, "fits": 0}
    audit_value["source_sha"] = records.identity_sha(audit_value)
    audit_path = destination.write_json("sources.json", audit_value)
    require(all(file_sha(regular(p)) == h for p, h in {**pins, **input_files, **raw_refs}.items()),
            "192_SOURCE_OR_CODE_CHANGED_DURING_PREPARE")
    nonmissing = {s: int(rows[s].notna().sum()) for s in W_NUM + OPP_NUM}
    annual = {str(year): {"rows": len(block), "nonmissing": {s: int(block[s].notna().sum()) for s in W_NUM + OPP_NUM}}
              for year, block in rows.groupby(pd.to_datetime(rows.race_date).dt.year)}
    value = {"status": "DATA_READY", "experiment": "192", "definition": DEFINITION, "schema_sha": SCHEMA_SHA,
             "started_at": started.isoformat(), "observed_at": records.aware_utc(clock()).isoformat(),
             "code_hashes": pins, "input_files": input_files, "dataset": outputs["rows"],
             "opponent_events": outputs["opponent_events"], "formal_labels": outputs["formal_labels"],
             "formal_label_verification": formal_audit,
             "raw_source_audit": {"path": str(audit_path), "file_sha": file_sha(audit_path)},
             "parent190_manifest_path": str(PARENT_MANIFEST), "parent190_manifest_file_sha": PARENT_MANIFEST_FILE_SHA,
             "parent190_registration_path": str(PARENT_REGISTRATION), "parent190_registration_file_sha": PARENT_REGISTRATION_FILE_SHA,
             "parent190_dataset": info, "W_numeric": list(W_NUM), "OPP_numeric": list(OPP_NUM),
             "base_rows": len(base), "columns": len(rows.columns), "eligible_rows": len(_eligible(rows)),
             "base190_values_dtypes_order_identical": True, "eligible_population_identical": True,
             "source_facts_lineage": audit_value["formal_facts_lineage"], "opponent_source_audit": opponent_audit,
             "feature_nonmissing_rows": nonmissing, "annual_coverage": annual,
             "historical_revised": True, "historical_point_in_time_proven": False,
             "prospective_improvement_proven": False, "automatic_adoption": False,
             "HTTP": 0, "database_connections": 0, "database_writes": 0, "fits": 0}
    value["manifest_sha"] = records.identity_sha(value)
    destination.write_json("manifest.json", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = prepare(args.out)
    print(json.dumps({"status": value["status"], "manifest_sha": value["manifest_sha"],
                      "rows": value["base_rows"], "columns": value["columns"]}))


if __name__ == "__main__":
    main()
