"""Before09 full-declaration R18 inputs for191; no collection or model fitting.

Legitimate missing measurements remain NA. Missing proof of the whole roster
raises RelativeNotReady so the caller can use the established B50 fallback.
"""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_live import jrdb_shadow_index179 as index_proof
from horseracing_scrape.jrdb import decode, ids
from horseracing_training.jrdb_feature_cycle179 import binding, records, store
from scripts.jrdb_production187 import past, past_io as C
from scripts.jrdb_race_probe190 import features as R
from scripts.source_exclusive180 import morning

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
KEYS = list(R.KEYS)
R_NUM = R.R_NUM
R_FEATURES = R_NUM
FEATURE_SCHEMA_SHA = "72713674cf1cd9be241f516bc31d9df8fde06e87aba1e78d40db90bc3a692ba7"
DEFINITION = {
    "version": "source-adoption191-full-declaration-r18-v1",
    "feature_schema_sha": FEATURE_SCHEMA_SHA,
    "features": R_NUM,
    "roster": "all same daily original KYI declarations within registered entry race IDs; race restriction only, before any horse status or requested cohort filter",
    "workout_source": "all declared CYB rows independently authorized from same180sealed raw proof at actual191before09 creation",
    "running_source": "all declared horse IDs rebuilt using verified187formal base and every required formal source; lag7 pure p_features",
    "workout_calendar_policy": "exact190Saturday/Sunday historical policy on R only; observed raw indices preserved in source audit",
    "creation": "actual current-day processing and durable publication strictly before09JST; never backdate expanded authorization",
    "load": "same-day local raw replay, whole stored roster, then requested native-key subset in requested order",
    "NA": "valid unknown measurement; never zero impute or reject solely because R is missing",
    "probability_cohort": "separate from full declared R peers; caller owns whole official prediction cohort",
    "missing_whole_roster_proof": "RelativeNotReady; caller retains B50 fallback",
}
SCHEMA_SHA = records.identity_sha(DEFINITION)


class RelativeNotReady(ValueError):
    """Fixed first-party unavailable reasons only."""


def require(ok, reason):
    if not ok:
        raise RelativeNotReady(reason)


def required_code_paths():
    paths = set(R.required_code_paths()) | set(past.required_code_paths())
    paths.update(str(Path(m.__file__).resolve()) for m in
                 (morning, index_proof, binding, decode, ids, records, store, C))
    paths.add(str(Path(__file__).resolve()))
    return paths


def code_hashes():
    return {p: C.file_sha(p) for p in sorted(required_code_paths())}


def _now(clock, day, *, creating=False):
    now = records.aware_utc(clock())
    local = now.astimezone(JST)
    require(local.date() == day, "RELATIVE_CURRENT_DAY_REQUIRED")
    if creating:
        require(local.time().replace(tzinfo=None) < dt.time(9), "RELATIVE_CREATION_AFTER_0900")
    return now


def _contract(activation):
    require(R.SCHEMA_SHA == FEATURE_SCHEMA_SHA
            and activation.get("relative_schema_sha") == SCHEMA_SHA,
            "RELATIVE_REGISTERED_SCHEMA_REQUIRED")


def _keys(frame):
    return R.native_keys(frame)


def cohort_sha(frame):
    return records.identity_sha(_keys(frame).to_dict("records"))


def declared_roster(raw, day, race_ids=None):
    framed, rejected, _ = decode.split_records(raw, 1022)
    require(not rejected and framed, "RELATIVE_KYI_FRAMING_INVALID")
    rows = []
    for _, _, row in framed:
        race = ids.race_id_from_key(row[:8].decode("ascii"), file_year=day.year)
        horse = ids.horse_id_from_blood_no(row[10:18].decode("ascii"), race_year=day.year)
        number = int(row[8:10].decode("ascii"))
        require(race is not None and horse is not None, "RELATIVE_KYI_NATIVE_ID_INVALID")
        rows.append((race, horse, number, day.isoformat()))
    result = _keys(pd.DataFrame(rows, columns=KEYS))
    if race_ids is not None:
        require(bool(race_ids) and set(race_ids) <= set(result.race_id), "RELATIVE_REGISTERED_RACE_NOT_IN_KYI")
        result = result.loc[result.race_id.isin(race_ids)]
    return result.sort_values(
        ["race_id", "horse_number"]
    ).reset_index(drop=True)


def _context(activation, entry, morning_metadata, past_metadata):
    day = entry["day"]
    require(activation.get("morning_inputs", {}).get(day) == morning_metadata
            and activation.get("past_inputs", {}).get(day) == past_metadata,
            "RELATIVE_REGISTERED_PARENT_INPUTS_REQUIRED")
    return {
        "day": day, "entry_receipt_sha": records.identity_sha(entry),
        "entry_metadata": copy.deepcopy(activation["entry_receipts"][day]),
        "entry_kyi_sha": entry["raw_sha256"]["KYI"],
        "history_raw_rows_sha": activation["history_raw_rows_sha"],
        "history_raw_file_sha": activation["history_raw_file_sha"],
        "past_base_bundle": copy.deepcopy(activation["past_base_bundle"]),
        "morning_metadata": copy.deepcopy(morning_metadata),
        "past_metadata": copy.deepcopy(past_metadata),
        "trusted_t2_review_sha": activation["trusted_t2_review_sha"],
    }


def _proof(morning_metadata):
    manifest_path = C.regular(morning_metadata["manifest_path"])
    env = past.sealed(C.read(manifest_path), "receipt_sha")
    require(C.file_sha(manifest_path) == morning_metadata["file_sha"], "RELATIVE_MORNING_INPUT_CHANGED")
    proof_path = C.regular(manifest_path.parent / env["proof_path"])
    require(C.file_sha(proof_path) == env["proof_file_sha"], "RELATIVE_RAW_PROOF_CHANGED")
    proof = C.read(proof_path)
    inputs = {k: proof[k] for k in morning.PROOF_KEYS}
    inputs["blobs"] = {}
    refs = {str(manifest_path): C.file_sha(manifest_path), str(proof_path): env["proof_file_sha"]}
    for sha in proof["blob_shas"]:
        path = C.regular(manifest_path.parent / "blobs/sha256" / sha)
        require(C.file_sha(path) == sha, "RELATIVE_RAW_BLOB_CHANGED")
        inputs["blobs"][sha] = path.read_bytes()
        refs[str(path)] = sha
    return inputs, refs


def _all_past(roster, history, activation, source_metadata, clock, day):
    """Verified formal history for ALL declared IDs, including current nonstarters."""
    raw = past._history(history, activation)
    require(pd.to_datetime(raw.race_date).dt.date.lt(day).all(), "RELATIVE_HISTORY_HAS_TARGET_OR_FUTURE")
    required = past.required_days(activation, day)
    require(set(source_metadata) == {d.isoformat() for d in required}, "RELATIVE_FORMAL_DAYS_INCOMPLETE")
    base, facts = past._open_base(activation["past_base_bundle"], clock,
                                  horse_ids=set(roster.horse_id))
    require(records.aware_utc(base["observed_at"]) < dt.datetime.combine(day, dt.time(9), JST),
            "RELATIVE_PAST_BASE_AFTER_CUTOFF")
    pieces, refs = [facts], {}
    bundle_path = activation["past_base_bundle"]["manifest_path"]
    refs[bundle_path] = activation["past_base_bundle"]["file_sha"]
    for name in ("facts", "proof"):
        refs[base[name + "_path"]] = base[name + "_file_sha"]
    for item in C.read(base["proof_path"])["selected"]:
        refs[item["path"]] = item["receipt"]["sha256"]
    for source_day in required:
        metadata = source_metadata[source_day.isoformat()]
        path = C.regular(metadata["manifest_path"])
        require(C.file_sha(path) == metadata["file_sha"], "RELATIVE_FORMAL_METADATA_CHANGED")
        source, additional = past._source_replay(path, raw, clock, day)
        require(source["receipt_sha"] == metadata["receipt_sha"]
                and source["data_date"] == source_day.isoformat(), "RELATIVE_FORMAL_SOURCE_CHANGED")
        refs[str(path)] = metadata["file_sha"]
        refs[source["archive_path"]], refs[source["member_path"]] = source["archive_sha"], source["member_sha"]
        pieces.append(additional.loc[additional.horse_id.isin(roster.horse_id)])
    combined = pd.concat(pieces, ignore_index=True)
    require(not combined.duplicated(["horse_id", "race_date"]).any(), "RELATIVE_PAST_DAY_AMBIGUOUS")
    return past.p_features(roster, combined), refs


def project_all(roster, authorized_observations, p_frame):
    """Pure exact190 projection; current requested or final statuses are not inputs."""
    keys = _keys(roster)
    require(_keys(p_frame).equals(keys), "RELATIVE_PAST_ROSTER_DIFFERS")
    cyb = authorized_observations.loc[authorized_observations.kind.eq("CYB")]
    mapping = {}
    for row in cyb.to_dict("records"):
        key = (str(row["race_id"]), str(row["horse_id"]), int(row["horse_number"]), str(row["race_date"])[:10])
        require(key not in mapping, "RELATIVE_CYB_PEER_AMBIGUOUS")
        values, _ = binding.semantic_validate("CYB", row["validated_values"])
        mapping[key] = [values.get("workout_index", np.nan), values.get("finish_index", np.nan)]
    expected = list(keys.itertuples(index=False, name=None))
    require(set(mapping) == set(expected), "RELATIVE_WHOLE_DECLARED_CYB_REQUIRED")
    peers = keys.copy()
    first = list(R.SIGNALS.values())[:2]
    matrix = np.array([mapping[key] for key in expected], dtype=float)
    for i, signal in enumerate(first):
        peers[signal] = matrix[:, i]
    raw_known = {signal: int(peers[signal].notna().sum()) for signal in first}
    peers = R.cyb_historical_policy(peers)
    for signal in list(R.SIGNALS.values())[2:]:
        peers[signal] = p_frame[signal].to_numpy(float)
    rows, selected, audit = R.build_rows(keys, peers)
    require(_keys(rows).equals(keys) and selected[list(KEYS)].equals(keys), "RELATIVE_PROJECTED_ROSTER_CHANGED")
    audit["CYB_raw_known"] = raw_known
    audit["CYB_usable_known"] = {signal: int(peers[signal].notna().sum()) for signal in first}
    return rows[KEYS + list(R_NUM)], peers, audit


def _build(history, entry, activation, morning_metadata, past_metadata, *, clock, ready, authorized):
    _contract(activation)
    day = dt.date.fromisoformat(entry["day"])
    context = _context(activation, entry, morning_metadata, past_metadata)
    fast = getattr(history, "audit", {}).get("fast_frame_sha")
    if getattr(history, "audit", {}).get("frame_sha_codec") != morning.FAST_FRAME_CODEC:
        fast = None
    morning.load_native_morning(
        morning_metadata, history=history, entry_receipt=entry,
        expected_entry_receipt_sha=context["entry_receipt_sha"],
        expected_history_sha=activation["history_raw_rows_sha"],
        expected_history_fast_sha=fast, activation=activation, clock=clock,
    )
    old_past = past.load_past(past_metadata, history, entry, activation, clock=clock)
    inputs, refs = _proof(morning_metadata)
    raw = morning._blob(inputs["blobs"], inputs["kyi_member"]["member_sha256"])
    require(inputs["kyi_member"]["member_sha256"] == entry["raw_sha256"]["KYI"], "RELATIVE_ENTRY_KYI_BYTES_DIFFER")
    # Restrict whole races by the immutable registered card, never by active
    # horse membership. Unrelated daily jump races do not become dependencies.
    target_races = set(pd.DataFrame(entry["native_rows"]).race_id)
    roster = declared_roster(raw, day, race_ids=target_races)
    if ready is None or authorized is None:
        require(ready is None and authorized is None, "RELATIVE_CREATION_TIMES_INCOMPLETE")
        # Probe the full expanded scope before witnessing completion, exactly
        # as the existing180 creator does for its independent active scope.
        morning._observations(roster, entry, inputs, _now(clock, day, creating=True))
        ready = _now(clock, day, creating=True)
        morning._authorize(roster, entry, inputs, ready, ready, activation["trusted_t2_review_sha"])
        authorized = _now(clock, day, creating=True)
    observations, decisions = morning._authorize(
        roster, entry, inputs, ready, authorized, activation["trusted_t2_review_sha"]
    )
    require(len(decisions) == len(roster), "RELATIVE_FULL_ROSTER_AUTHORIZATION_REQUIRED")
    p_frame, past_refs = _all_past(roster, history, activation,
                                  old_past["seal"]["audit"]["source_metadata"], clock, day)
    # Check shared prior facts without using the active scope to create peer data.
    prior = _keys(old_past["frame"]).merge(p_frame, on=KEYS, how="left", validate="one_to_one")
    require(all(np.array_equal(prior[s].to_numpy(float), old_past["frame"][s].to_numpy(float), equal_nan=True)
                for s in list(R.SIGNALS.values())[2:]), "RELATIVE_SHARED_PAST_REPLAY_DIFFERS")
    rows, peers, audit = project_all(roster, observations, p_frame)
    refs.update(past_refs)
    refs[past_metadata["manifest_path"]] = past_metadata["file_sha"]
    parent_p = old_past["seal"]
    refs[parent_p["frame_path"]] = parent_p["frame_file_sha"]
    entry_meta = activation["entry_receipts"][entry["day"]]
    refs[entry_meta["path"]] = entry_meta["file_sha"]
    for name in ("history_raw", "history_manifest", "history_fast_seal"):
        refs[activation[name + "_path"]] = activation[name + "_file_sha"]
    require(all(C.file_sha(p) == sha for p, sha in refs.items()), "RELATIVE_SOURCE_BYTES_CHANGED")
    return rows, peers, {**audit, "full_declared_roster_sha": cohort_sha(roster),
                         "registered_target_races": sorted(target_races),
                         "authorization_decisions_sha": records.identity_sha(list(decisions)),
                         "decode_ready_at": ready.isoformat(), "authorized_at": authorized.isoformat(),
                         "formal_source_lag_days": 7, "active_scope_not_used_for_peers": True}, refs, context


def _create(history, *, entry_receipt, expected_entry_receipt_sha, activation,
            morning_metadata, past_metadata, out, clock):
    day = dt.date.fromisoformat(entry_receipt["day"])
    started = _now(clock, day, creating=True)
    require(records.identity_sha(entry_receipt) == expected_entry_receipt_sha, "RELATIVE_ENTRY_RECEIPT_CHANGED")
    out = Path(out).absolute()
    require(out.is_relative_to(ROOT / "artifacts/source-adoption191") and ".." not in out.parts
            and not any(p.is_symlink() for p in (out, *out.parents)), "RELATIVE_OUTPUT_SCOPE_INVALID")
    require(not out.exists() or not any(out.iterdir()), "RELATIVE_OUTPUT_ALREADY_USED")
    pins = code_hashes()
    # The operation is witnessed now; replay later uses these recorded191 times.
    rows, peers, audit, refs, context = _build(
        history, entry_receipt, activation, morning_metadata, past_metadata,
        clock=clock, ready=None, authorized=None,
    )
    completed = _now(clock, day, creating=True)
    destination = store.ArtifactStore(out)
    paths = {}
    for name, frame in (("frame", rows), ("peer_inputs", peers)):
        path = destination.write_parquet(name + ".parquet", frame)
        require(pd.read_parquet(path).equals(frame), "RELATIVE_PERSISTED_FRAME_CHANGED")
        paths[name] = {"path": str(path), "file_sha": C.file_sha(path), "rows": len(frame)}
    durable = _now(clock, day, creating=True)
    require(code_hashes() == pins and all(C.file_sha(p) == h for p, h in refs.items()), "RELATIVE_INPUT_CHANGED_DURING_CREATION")
    value = {"status": "SEALED_FULL_DECLARED_R18", "kind": "SOURCE_ADOPTION191_RELATIVE_INPUT",
             "schema_sha": SCHEMA_SHA, "feature_schema_sha": FEATURE_SCHEMA_SHA, "definition": DEFINITION,
             "day": day.isoformat(), "started_at": started.isoformat(), "decode_ready_at": audit["decode_ready_at"],
             "authorized_at": audit["authorized_at"], "completed_at": completed.isoformat(),
             "inputs_durable_at": durable.isoformat(), "context": context, "audit": audit,
             "frame": paths["frame"], "peer_inputs": paths["peer_inputs"], "code_hashes": pins,
             "input_files": refs, "features": list(R_NUM), "HTTP": 0, "database_reads": 0,
             "database_writes": 0, "new_fits": 0}
    value["receipt_sha"] = records.identity_sha(value)
    path = destination.write_json("relative-input.json", value)
    try:
        _now(clock, day, creating=True)
    except RelativeNotReady:
        destination.write_json("unusable.json", {"usable": False, "reason": "RELATIVE_DURABLE_AFTER_0900"})
        raise
    return value, path


def create_relative(history, *, entry_receipt, expected_entry_receipt_sha, activation,
                    morning_metadata, past_metadata, out, clock=lambda: dt.datetime.now(dt.UTC)):
    try:
        return _create(history, entry_receipt=entry_receipt, expected_entry_receipt_sha=expected_entry_receipt_sha,
                       activation=activation, morning_metadata=morning_metadata, past_metadata=past_metadata,
                       out=out, clock=clock)
    except RelativeNotReady:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise RelativeNotReady("RELATIVE_INPUT_INVALID") from None


def _load(metadata, *, history, entry_receipt, activation, current_rows, clock):
    _contract(activation)
    day = dt.date.fromisoformat(entry_receipt["day"])
    now = _now(clock, day)
    require(activation.get("relative_inputs", {}).get(day.isoformat()) == metadata, "RELATIVE_INPUT_NOT_REGISTERED")
    path = C.regular(metadata["manifest_path"])
    require(not path.with_name("unusable.json").exists() and C.file_sha(path) == metadata["file_sha"], "RELATIVE_MANIFEST_CHANGED_OR_UNUSABLE")
    doc = past.sealed(C.read(path), "receipt_sha")
    require(doc["receipt_sha"] == metadata["receipt_sha"] and doc["status"] == "SEALED_FULL_DECLARED_R18"
            and doc["kind"] == "SOURCE_ADOPTION191_RELATIVE_INPUT" and doc["schema_sha"] == SCHEMA_SHA
            and doc["feature_schema_sha"] == FEATURE_SCHEMA_SHA and records.identity_sha(doc["definition"]) == records.identity_sha(DEFINITION)
            and doc["day"] == day.isoformat() and doc["features"] == list(R_NUM), "RELATIVE_CONTRACT_INVALID")
    require(doc["code_hashes"] == code_hashes(), "RELATIVE_CODE_CHANGED")
    times = [records.aware_utc(doc[k]) for k in
             ("started_at", "decode_ready_at", "authorized_at", "completed_at", "inputs_durable_at")]
    require(times == sorted(times) and times[0].astimezone(JST).date() == day
            and times[-1] < dt.datetime.combine(day, dt.time(9), JST) and times[-1] <= now,
            "RELATIVE_TIMING_PROOF_INVALID")
    context = doc["context"]
    rows, peers, audit, refs, rebuilt_context = _build(
        history, entry_receipt, activation, context["morning_metadata"], context["past_metadata"],
        clock=lambda: times[-1], ready=times[1], authorized=times[2],
    )
    require(context == rebuilt_context and audit == doc["audit"] and refs == doc["input_files"], "RELATIVE_SOURCE_CONTEXT_CHANGED")
    for name, frame in (("frame", rows), ("peer_inputs", peers)):
        ref = doc[name]
        require(C.file_sha(C.regular(ref["path"])) == ref["file_sha"]
                and pd.read_parquet(ref["path"]).equals(frame), "RELATIVE_RAW_REPLAY_DIFFERS")
    if current_rows is None:
        current_rows = pd.DataFrame(entry_receipt["native_rows"])
        current_rows = current_rows.loc[current_rows.entry_status.eq("started")].copy()
    wanted = _keys(current_rows)
    selected = wanted.merge(rows, on=KEYS, how="left", validate="one_to_one", indicator=True)
    require(selected._merge.eq("both").all(), "RELATIVE_REQUESTED_HORSE_NOT_DECLARED")
    frame = current_rows[KEYS].copy()
    for name in R_NUM:
        frame[name] = selected[name].to_numpy(float)
    request_audit = {"full_declared_roster_sha": audit["full_declared_roster_sha"],
                     "requested_prediction_universe_sha": cohort_sha(current_rows),
                     "declared_rows": len(rows), "requested_rows": len(current_rows),
                     "peer_roster_filtered_by_current_status": False, "legitimate_NA_retained": True}
    return {"frame": frame, "seal": doc, "metadata": copy.deepcopy(metadata), "audit": request_audit,
            "history": history, "entry": copy.deepcopy(entry_receipt)}


def load_relative(metadata, *, history, entry_receipt, activation, current_rows=None,
                  clock=lambda: dt.datetime.now(dt.UTC)):
    try:
        return _load(metadata, history=history, entry_receipt=entry_receipt,
                     activation=activation, current_rows=current_rows, clock=clock)
    except RelativeNotReady:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise RelativeNotReady("RELATIVE_INPUT_INVALID") from None


def validate_relative(projection, bundle, activation):
    try:
        now = records.aware_utc(projection.audit["cutoff"])
        loaded = load_relative(bundle["metadata"], history=bundle["history"], entry_receipt=bundle["entry"],
                               activation=activation, current_rows=projection.current_rows, clock=lambda: now)
        require(loaded["seal"] == bundle["seal"]
                and loaded["audit"]["full_declared_roster_sha"] == bundle["audit"]["full_declared_roster_sha"]
                and loaded["seal"]["day"] == projection.audit["day"]
                and loaded["seal"]["context"]["entry_receipt_sha"] == projection.audit["entry_receipt_sha"]
                and loaded["seal"]["context"]["entry_kyi_sha"] == projection.audit["entry_raw_sha256"]["KYI"],
                "RELATIVE_PROJECTION_CONTEXT_DIFFERS")
        return loaded["frame"]
    except RelativeNotReady:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise RelativeNotReady("RELATIVE_PROJECTION_INVALID") from None


def register_relative(config_path, manifest_path, *, history, entry_receipt, clock=lambda: dt.datetime.now(dt.UTC)):
    """Explicit coordinator operation; writes only its supplied activation pointer."""
    day = dt.date.fromisoformat(entry_receipt["day"])
    _now(clock, day, creating=True)
    path = C.regular(config_path)
    with C.lock(path.with_name(path.name + ".morning180.lock")):
        before = path.read_bytes()
        activation = past.sealed(C.read(path), "activation_sha")
        doc = past.sealed(C.read(manifest_path), "receipt_sha")
        metadata = {"manifest_path": str(C.regular(manifest_path)), "file_sha": C.file_sha(manifest_path),
                    "receipt_sha": doc["receipt_sha"]}
        existing = activation.get("relative_inputs", {}).get(day.isoformat())
        require(existing is None or existing == metadata, "RELATIVE_DAY_ALREADY_REGISTERED")
        candidate = copy.deepcopy(activation)
        candidate.setdefault("relative_inputs", {})[day.isoformat()] = metadata
        load_relative(metadata, history=history, entry_receipt=entry_receipt, activation=candidate,
                      current_rows=pd.DataFrame(entry_receipt["native_rows"])[KEYS], clock=clock)
        _now(clock, day, creating=True)
        require(path.read_bytes() == before, "RELATIVE_ACTIVATION_CONCURRENTLY_CHANGED")
        candidate["activation_sha"] = records.identity_sha({k: v for k, v in candidate.items() if k != "activation_sha"})
        C.write(path, candidate)
        try:
            _now(clock, day, creating=True)
        except RelativeNotReady:
            C.write(path, activation)
            C.write(Path(manifest_path).with_name("unusable.json"),
                    {"usable": False, "reason": "RELATIVE_REGISTRATION_AFTER_0900"}, immutable=True)
            raise
        return metadata
