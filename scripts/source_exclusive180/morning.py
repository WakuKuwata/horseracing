"""Native 180 morning adapter: raw-only T2/M1 authorization and create-once seals.

The creator is current-day and before 09:00 only. Loading later on the same day
replays the original authorization from pinned raw/public bytes, never trusting
serialized AUTHORIZED flags or reading a legacy derived frame/model/ID mapping.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path
import re

import pandas as pd

from horseracing_live.jrdb_shadow_index179 import (
    authorize_cyb_batch,
    strict_morning_seal,
)
from horseracing_live.source_exclusive180_seal import (
    FAST_FRAME_CODEC,
    fast_frame_sha,
    fast_seal_runtime,
)
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single
from horseracing_scrape.jrdb.research179.decode import decode_research_bytes
from horseracing_scrape.jrdb.research179.receipts import make_binding
from horseracing_training.jrdb_feature_cycle179.availability import morning_cutoff
from horseracing_training.jrdb_feature_cycle179.binding import bind_observations
from horseracing_training.jrdb_feature_cycle179.features import (
    load_morning_freeze,
    make_morning_freeze,
    save_morning_freeze,
)
from horseracing_training.jrdb_feature_cycle179.records import aware_utc, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import (
    NativeDataset,
    native_frame_sha,
)

ROOT = Path(__file__).resolve().parents[2]
JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ["race_id", "horse_id", "horse_number", "race_date"]
GROUPS = ("T2", "M1")
REST_CODEBOOK_SHA = "ae62b0574595ef5290da73ede30a8ec3e9c128d0468456d3928f50aac92de0c1"
REST_CODES = {f"{n:02d}" for n in (*range(1, 8), *range(11, 17), 21)}
PROOF_KEYS = (
    "cyb_member",
    "cyb_archive",
    "kyi_member",
    "kyi_archive",
    "component_audit",
    "revision_audit",
    "independent_review",
)
SHA = re.compile(r"[a-f0-9]{64}")


class MorningNotReady(ValueError):
    """Fixed codes only. A missing genuine morning remains native77."""


def require(value, reason):
    if not value:
        raise MorningNotReady(reason)


def _now(clock, day, *, creating=False):
    now = aware_utc(clock())
    require(now.astimezone(JST).date() == day, "MORNING_CURRENT_DAY_REQUIRED")
    if creating:
        require(now <= morning_cutoff(day), "MORNING_CREATION_AFTER_0900")
    return now


def _contract(activation):
    require(
        activation.get("source_contract_version") == VERSION
        and activation.get("source_contract_sha") == CONTRACT_SHA,
        "MORNING_SOURCE_CONTRACT_DIFFERS",
    )
    fields = (
        "additional_schema_sha",
        "additional_builder_sha",
        "trusted_t2_review_sha",
    )
    require(
        all(SHA.fullmatch(str(activation.get(k))) for k in fields),
        "MORNING_REGISTERED_CONTRACT_REQUIRED",
    )
    return {k: activation[k] for k in fields} | {
        "source_contract_sha": CONTRACT_SHA,
        "groups": list(GROUPS),
        "management_codebook_sha": REST_CODEBOOK_SHA,
    }


def _base(history, entry, entry_sha, history_sha, day, history_fast_sha=None):
    require(isinstance(history, NativeDataset), "MORNING_NATIVE_HISTORY_REQUIRED")
    audit = history.audit
    require(
        audit.get("status") == "DATA_READY"
        and audit.get("source_contract_sha") == CONTRACT_SHA
        and audit.get("source_contract_version") == VERSION
        and audit.get("identity_bytes_verified") is True
        and audit.get("legacy_id_fallback") is False
        and audit.get("raw_rows_sha") == history_sha
        and SHA.fullmatch(str(history_sha)),
        "MORNING_HISTORY_NOT_VERIFIED",
    )
    if history_fast_sha is None:
        actual = native_frame_sha(history.raw_rows)
        require(actual == history_sha, "MORNING_HISTORY_CHANGED")
    else:
        require(
            audit.get("fast_frame_sha") == history_fast_sha
            and audit.get("frame_sha_codec") == FAST_FRAME_CODEC
            and audit.get("frame_sha_runtime") == fast_seal_runtime()
            and fast_frame_sha(history.raw_rows) == history_fast_sha,
            "MORNING_HISTORY_FAST_SEAL_CHANGED",
        )
    require(
        isinstance(entry, dict)
        and identity_sha(entry) == entry_sha
        and SHA.fullmatch(str(entry_sha)),
        "MORNING_ENTRY_RECEIPT_CHANGED",
    )
    require(
        entry.get("source_contract_sha") == CONTRACT_SHA
        and entry.get("source_contract_version") == VERSION
        and entry.get("decode_profile") == "jrdb_canonical"
        and entry.get("legacy_mapping_dependency") is False
        and entry.get("status") in {"STAGED", "COMMITTED"}
        and entry.get("day") == day.isoformat(),
        "MORNING_NATIVE_ENTRY_REQUIRED",
    )
    require(
        aware_utc(entry.get("observed_at")) <= morning_cutoff(day),
        "MORNING_ENTRY_OBSERVED_AFTER_0900",
    )
    rows = pd.DataFrame(entry.get("native_rows", []))
    require(
        set(KEYS + ["entry_status"]) <= set(rows)
        and len(rows) == entry.get("entries")
        and rows.race_id.nunique() == entry.get("races"),
        "MORNING_ENTRY_FIELD_INCOMPLETE",
    )
    require(
        not rows.duplicated(["race_id", "horse_id"]).any()
        and not rows.duplicated(["race_id", "horse_number"]).any()
        and rows.entry_status.isin(["started", "cancelled", "excluded"]).all()
        and pd.to_datetime(rows.race_date).dt.date.eq(day).all(),
        "MORNING_ENTRY_FIELD_AMBIGUOUS",
    )
    require(
        rows.horse_id.map(
            lambda h: isinstance(h, str) and re.fullmatch(r"[0-9]{10}", h) is not None
        ).all()
        and rows.race_id.map(
            lambda r: isinstance(r, str) and re.fullmatch(r"[0-9]{12}", r) is not None
        ).all(),
        "MORNING_CANONICAL_KEYS_REQUIRED",
    )
    require(
        pd.to_numeric(rows.horse_number).between(1, 18).all()
        and rows.horse_number.map(lambda n: type(n) is int).all(),
        "MORNING_HORSE_NUMBER_INVALID",
    )
    raw = entry.get("raw_sha256", {})
    require(
        set(raw) == {"BAC", "KYI", "UKC"}
        and all(SHA.fullmatch(str(v)) for v in raw.values()),
        "MORNING_ENTRY_RAW_PINS_REQUIRED",
    )
    dates = pd.to_datetime(history.raw_rows.race_date)
    require(
        dates.notna().all() and dates.dt.date.lt(day).all(), "MORNING_HISTORY_NOT_PRIOR"
    )
    latest = history.raw_rows.assign(_date=dates).groupby("horse_id")._date.max()
    active = (
        rows.loc[rows.entry_status.eq("started"), KEYS]
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    require(not active.empty, "MORNING_EMPTY_ACTIVE_FIELD")
    active["race_date"] = day.isoformat()
    active["days_since_last"] = (
        pd.Timestamp(day) - pd.to_datetime(active.horse_id.map(latest))
    ).dt.days.astype(float)
    require(active.days_since_last.dropna().ge(1).all(), "MORNING_HISTORY_LAG_INVALID")
    return active


def _blob(blobs, sha):
    require(
        SHA.fullmatch(str(sha)) is not None and sha in blobs,
        "MORNING_PROOF_BLOB_MISSING",
    )
    raw = blobs[sha]
    require(
        isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest() == sha,
        "MORNING_PROOF_BLOB_CHANGED",
    )
    return raw


def _needed(inputs, trusted):
    review = inputs["independent_review"]
    shas = {
        trusted,
        review["component_audit_sha"],
        review["revision_audit_sha"],
        REST_CODEBOOK_SHA,
    }
    for audit in ("component_audit", "revision_audit"):
        shas.update(s["blob_sha"] for s in inputs[audit]["sources"])
    for kind in ("kyi", "cyb"):
        shas.update(
            [
                inputs[kind + "_member"]["member_sha256"],
                inputs[kind + "_archive"]["archive_sha256"],
            ]
        )
    return shas


def _observations(base, entry, inputs, ready):
    blobs = inputs["blobs"]
    _blob(blobs, REST_CODEBOOK_SHA)
    require(
        inputs["kyi_member"]["member_sha256"] == entry["raw_sha256"]["KYI"],
        "MORNING_KYI_ENTRY_BYTES_DIFFER",
    )
    day = dt.date.fromisoformat(entry["day"])
    for kind in ("KYI", "CYB"):
        require(
            inputs[kind.lower() + "_archive"]["source_url_sha256"]
            == source_url_sha256(url_single(kind, day)),
            "MORNING_DAILY_SOURCE_URL_DIFFERS",
        )
    mapping = []
    obs = []
    kyi = decode_research_bytes(
        _blob(blobs, inputs["kyi_member"]["member_sha256"]),
        "KYI",
        data_date=day,
        codebooks={"rest_reason": REST_CODES},
    )
    cyb = decode_research_bytes(
        _blob(blobs, inputs["cyb_member"]["member_sha256"]),
        "CYB",
        data_date=day,
        codebooks=inputs["component_audit"]["decoder_codebooks"],
    )
    require(
        not kyi.rejected_rows and not cyb.rejected_rows, "MORNING_RAW_ROWS_REJECTED"
    )
    bykey = {}
    for row in kyi.rows:
        key = row["race_id"], row["horse_number"]
        require(key not in bykey, "MORNING_RAW_KYI_AMBIGUOUS")
        hid = horse_id_from_blood_no(
            row["validated_values"]["blood_reg_no"], race_year=day.year
        )
        bykey[key] = hid
        mapping.append(
            {
                "race_id": key[0],
                "horse_number": key[1],
                "horse_id": hid,
                "member_sha256": inputs["kyi_member"]["member_sha256"],
            }
        )
    wanted = {(r.race_id, int(r.horse_number)): r.horse_id for r in base.itertuples()}
    require(
        all(bykey.get(k) == hid for k, hid in wanted.items()),
        "MORNING_KYI_CANONICAL_FIELD_DIFFERS",
    )
    for kind, decoded in [("KYI", kyi), ("CYB", cyb)]:
        seen = set()
        for row in decoded.rows:
            key = row["race_id"], row["horse_number"]
            if key not in wanted:
                continue
            require(key not in seen, "MORNING_RAW_FIELD_AMBIGUOUS")
            seen.add(key)
            obs.append(
                make_binding(
                    inputs[kind.lower() + "_member"],
                    row,
                    selected_kyi_member_sha=inputs["kyi_member"]["member_sha256"],
                    horse_id=wanted[key],
                    evidence_class="ORIGINAL_OBSERVED",
                    ready_at=ready,
                )
            )
        require(seen == set(wanted), "MORNING_RAW_WHOLE_ACTIVE_FIELD_REQUIRED")
    bound = bind_observations(base, pd.DataFrame(obs), pd.DataFrame(mapping))
    require(
        len(bound.observations) == 2 * len(base)
        and bound.audit.get("bound") == 2 * len(base),
        "MORNING_RAW_BINDING_INCOMPLETE",
    )
    return bound.observations


def _authorize(base, entry, inputs, ready, authorized_at, trusted):
    obs = _observations(base, entry, inputs, ready)
    params = {k: inputs[k] for k in PROOF_KEYS}
    decisions = authorize_cyb_batch(
        obs.loc[obs.kind.eq("CYB")].to_dict("records"),
        **params,
        day=dt.date.fromisoformat(entry["day"]),
        trusted_review_sha=trusted,
        blobs=inputs["blobs"],
        authorized_at=authorized_at,
    )
    require(
        decisions
        and len(decisions) == len(base)
        and all(d.status == "AUTHORIZED" for d in decisions),
        "MORNING_T2_RAW_PROOF_NOT_AUTHORIZED",
    )
    full = pd.concat(
        [obs.loc[obs.kind.eq("KYI")], pd.DataFrame([d.observation for d in decisions])],
        ignore_index=True,
    )
    return full, decisions


def _freeze(base, obs, day, start, completed, contract):
    freeze = make_morning_freeze(
        base,
        obs,
        day=day,
        groups=GROUPS,
        mode="point_in_time",
        started_at=start,
        completed_at=completed,
    )
    require(
        freeze.eligible
        and freeze.completed_at <= morning_cutoff(day)
        and freeze.audit.get("unproven_indices", 0) == 0
        and freeze.audit.get("missing_horses", 0) == 0
        and freeze.audit.get("ambiguous_versions", 0) == 0
        and freeze.schema_sha == contract["additional_schema_sha"]
        and freeze.builder_sha == contract["additional_builder_sha"],
        "MORNING_FREEZE_NOT_QUALIFIED",
    )
    return freeze


def create_native_morning(
    history,
    *,
    entry_receipt,
    expected_entry_receipt_sha,
    expected_history_sha,
    proof_inputs,
    activation,
    out,
    expected_history_fast_sha=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    """Return (envelope, path), only after genuine current-day completion before 09."""
    day = dt.date.fromisoformat(entry_receipt["day"])
    started = _now(clock, day, creating=True)
    contract = _contract(activation)
    store = ArtifactStore(Path(out).absolute())
    require(not any(store.root.iterdir()), "MORNING_OUTPUT_ALREADY_USED")
    base = _base(
        history,
        entry_receipt,
        expected_entry_receipt_sha,
        expected_history_sha,
        day,
        expected_history_fast_sha,
    )
    # Probe first, then timestamp the completed operation. The following replay
    # binds that witnessed completion; it introduces no newly sourced values.
    _observations(base, entry_receipt, proof_inputs, started)
    ready = _now(clock, day, creating=True)
    _authorize(
        base,
        entry_receipt,
        proof_inputs,
        ready,
        ready,
        contract["trusted_t2_review_sha"],
    )
    authorized = _now(clock, day, creating=True)
    obs, decisions = _authorize(
        base,
        entry_receipt,
        proof_inputs,
        ready,
        authorized,
        contract["trusted_t2_review_sha"],
    )
    _freeze(base, obs, day, started, authorized, contract)
    freeze = _freeze(base, obs, day, started, _now(clock, day, creating=True), contract)
    for sha in sorted(_needed(proof_inputs, contract["trusted_t2_review_sha"])):
        store.put_blob(_blob(proof_inputs["blobs"], sha))
    proof = {k: proof_inputs[k] for k in PROOF_KEYS}
    proof["blob_shas"] = sorted(
        _needed(proof_inputs, contract["trusted_t2_review_sha"])
    )
    proof_path = store.write_json("raw-proof-bundle.json", proof)
    base_path = store.write_parquet("native-base.parquet", base)
    freeze_path = save_morning_freeze(freeze, store)
    seal = strict_morning_seal(
        day=day,
        started_at=freeze.started_at,
        completed_at=freeze.completed_at,
        frame_sha=native_frame_sha(freeze.frame),
        trusted_review_sha=contract["trusted_t2_review_sha"],
        authorization_decisions=decisions,
    )
    require(seal.status == "SEALED", "MORNING_STRICT_SEAL_NOT_QUALIFIED")
    seal_path = store.write_json("strict-seal.json", seal.manifest)
    durable = _now(clock, day, creating=True)
    envelope = {
        "kind": "SOURCE_EXCLUSIVE180_MORNING_INPUT_V1",
        "status": "SEALED_ORIGINAL_NATIVE_INPUT",
        "source_contract_version": VERSION,
        "source_contract_sha": CONTRACT_SHA,
        "day": day.isoformat(),
        "entry_receipt_sha": expected_entry_receipt_sha,
        "entry_kyi_sha": entry_receipt["raw_sha256"]["KYI"],
        "history_raw_rows_sha": expected_history_sha,
        "history_fast_frame_sha": expected_history_fast_sha,
        "morning_contract": contract,
        "morning_contract_sha": identity_sha(contract),
        "started_at": started,
        "decode_completed_at": ready,
        "authorized_at": authorized,
        "freeze_completed_at": freeze.completed_at,
        "inputs_durable_at": durable,
        "proof_path": "raw-proof-bundle.json",
        "proof_file_sha": _file_sha(proof_path),
        "base_path": "native-base.parquet",
        "base_file_sha": _file_sha(base_path),
        "base_frame_sha": native_frame_sha(base),
        "freeze_path": freeze_path,
        "freeze_manifest_file_sha": _file_sha(store.path(freeze_path)),
        "freeze_frame_sha": native_frame_sha(freeze.frame),
        "strict_seal_path": "strict-seal.json",
        "strict_seal_file_sha": _file_sha(seal_path),
        "field": base[KEYS].to_dict("records"),
        "authorized_rows": len(decisions),
        "legacy_derived_reads": 0,
        "database_reads": 0,
        "http_requests": 0,
        "new_fits": 0,
    }
    envelope["receipt_sha"] = identity_sha(envelope)
    path = store.write_json("morning-input.json", envelope)
    try:
        _now(clock, day, creating=True)
    except ValueError:
        store.write_json(
            "unusable.json",
            {"reason": "MORNING_PUBLICATION_COMPLETED_AFTER_0900", "usable": False},
        )
        raise
    return store.read_json(path), path


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _regular(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "MORNING_PINNED_REGULAR_FILE_REQUIRED",
    )
    return p


def _load_native_morning(
    metadata,
    *,
    history,
    entry_receipt,
    expected_entry_receipt_sha,
    expected_history_sha,
    activation,
    expected_history_fast_sha=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    """Pure verification after raw reads; no new seal is saved and no flags are trusted."""
    path = _regular(metadata["manifest_path"])
    require(_file_sha(path) == metadata["file_sha"], "MORNING_MANIFEST_FILE_CHANGED")
    store = ArtifactStore(path.parent)
    require(not store.path("unusable.json").exists(), "MORNING_PUBLICATION_UNUSABLE")
    env = store.read_json(path)
    require(
        env.get("receipt_sha")
        == identity_sha({k: v for k, v in env.items() if k != "receipt_sha"})
        and env.get("kind") == "SOURCE_EXCLUSIVE180_MORNING_INPUT_V1"
        and env.get("status") == "SEALED_ORIGINAL_NATIVE_INPUT"
        and env.get("source_contract_version") == VERSION
        and env.get("source_contract_sha") == CONTRACT_SHA,
        "MORNING_ENVELOPE_INVALID",
    )
    day = dt.date.fromisoformat(env["day"])
    now = _now(clock, day)
    contract = _contract(activation)
    require(
        env["morning_contract"] == contract
        and env["morning_contract_sha"] == identity_sha(contract),
        "MORNING_REGISTERED_CONTRACT_CHANGED",
    )
    require(
        env["entry_receipt_sha"] == expected_entry_receipt_sha
        and env["entry_kyi_sha"] == entry_receipt["raw_sha256"]["KYI"]
        and env["history_raw_rows_sha"] == expected_history_sha
        and env.get("history_fast_frame_sha") == expected_history_fast_sha,
        "MORNING_NATIVE_CONTEXT_CHANGED",
    )
    times = [
        aware_utc(env[k])
        for k in [
            "started_at",
            "decode_completed_at",
            "authorized_at",
            "freeze_completed_at",
            "inputs_durable_at",
        ]
    ]
    require(
        times == sorted(times)
        and times[0].astimezone(JST).date() == day
        and times[-1] <= morning_cutoff(day)
        and times[-1] <= now,
        "MORNING_TIMING_PROOF_INVALID",
    )
    for key, pin in [
        ("proof_path", "proof_file_sha"),
        ("base_path", "base_file_sha"),
        ("freeze_path", "freeze_manifest_file_sha"),
        ("strict_seal_path", "strict_seal_file_sha"),
    ]:
        require(
            _file_sha(_regular(store.path(env[key]))) == env[pin],
            "MORNING_INPUT_FILE_CHANGED",
        )
    proof = store.read_json(env["proof_path"])
    inputs = {k: proof[k] for k in PROOF_KEYS}
    inputs["blobs"] = {s: store.get_blob(s) for s in proof["blob_shas"]}
    require(
        set(inputs["blobs"]) == _needed(inputs, contract["trusted_t2_review_sha"]),
        "MORNING_PROOF_BLOB_SET_CHANGED",
    )
    base = _base(
        history,
        entry_receipt,
        expected_entry_receipt_sha,
        expected_history_sha,
        day,
        expected_history_fast_sha,
    )
    require(
        base[KEYS].to_dict("records") == env["field"]
        and native_frame_sha(base) == env["base_frame_sha"]
        and native_frame_sha(store.read_parquet(env["base_path"]))
        == env["base_frame_sha"],
        "MORNING_BASE_OR_FIELD_CHANGED",
    )
    obs, decisions = _authorize(
        base,
        entry_receipt,
        inputs,
        times[1],
        times[2],
        contract["trusted_t2_review_sha"],
    )
    rebuilt = _freeze(base, obs, day, times[0], times[3], contract)
    freeze = load_morning_freeze(store, env["freeze_path"])
    require(
        freeze.semantic_sha == rebuilt.semantic_sha
        and freeze.audit == rebuilt.audit
        and native_frame_sha(freeze.frame)
        == native_frame_sha(rebuilt.frame)
        == env["freeze_frame_sha"]
        and len(decisions) == env["authorized_rows"],
        "MORNING_REBUILT_FEATURES_DIFFER",
    )
    original = store.read_json(env["strict_seal_path"])
    seal = strict_morning_seal(
        day=day,
        started_at=freeze.started_at,
        completed_at=freeze.completed_at,
        frame_sha=native_frame_sha(freeze.frame),
        trusted_review_sha=contract["trusted_t2_review_sha"],
        authorization_decisions=decisions,
        existing_seal=original,
    )
    require(seal.status == "SEALED", "MORNING_STRICT_SEAL_CHANGED")
    return {
        "freeze": freeze,
        "seal": seal.manifest,
        "authorization_decisions": decisions,
    }


def load_native_morning(*args, **kwargs):
    """An untrusted optional input fails closed to the qualified native77 path."""
    try:
        return _load_native_morning(*args, **kwargs)
    except MorningNotReady:
        raise
    except Exception:
        raise MorningNotReady("MORNING_INPUT_INVALID") from None


def _read_pinned_json(path, expected_sha):
    import json

    path = _regular(path)
    require(
        SHA.fullmatch(str(expected_sha)) is not None
        and _file_sha(path) == expected_sha,
        "MORNING_EXPLICIT_FILE_PIN_DIFFERS",
    )
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "MORNING_JSON_OBJECT_REQUIRED")
    return value


def prepare_proof_bundle(
    *, capture_path, capture_file_sha, cas_root, anchor_path, anchor_file_sha, out
):
    """Copy only explicit raw/public CAS inputs; never read 179 base/observations/models."""
    capture = _read_pinned_json(capture_path, capture_file_sha)
    anchor = _read_pinned_json(anchor_path, anchor_file_sha)
    require(
        capture.get("status") == "COMPLETE"
        and not capture.get("errors")
        and len(capture.get("member_receipts", [])) == 2,
        "MORNING_COMPLETE_DAILY_CAPTURE_REQUIRED",
    )
    source = ArtifactStore(Path(cas_root).absolute())
    target = ArtifactStore(Path(out).absolute())
    require(not any(target.root.iterdir()), "MORNING_OUTPUT_ALREADY_USED")
    members = {r["kind"]: r for r in capture["member_receipts"]}
    archives = {r["receipt_id"]: r for r in capture["archive_receipts"]}
    require(set(members) == {"KYI", "CYB"}, "MORNING_DAILY_KINDS_REQUIRED")
    inputs = {}
    for kind in ("KYI", "CYB"):
        inputs[kind.lower() + "_member"] = members[kind]
        inputs[kind.lower() + "_archive"] = archives[
            members[kind]["parent_archive_receipt_id"]
        ]
    blobs = {}
    for field, key in [
        ("component_path", "component_audit"),
        ("revision_path", "revision_audit"),
        ("review_path", "independent_review"),
    ]:
        path = _regular(anchor[field])
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        import json

        inputs[key] = json.loads(raw)
        blobs[sha] = raw
    trusted = anchor["trusted_review_sha"]
    require(
        hashlib.sha256(_regular(anchor["review_path"]).read_bytes()).hexdigest()
        == trusted,
        "MORNING_REVIEW_ANCHOR_CHANGED",
    )
    inputs["blobs"] = blobs
    for sha in _needed(inputs, trusted):
        if sha not in blobs:
            blobs[sha] = source.get_blob(sha)
        target.put_blob(_blob(blobs, sha))
    bundle = {k: inputs[k] for k in PROOF_KEYS}
    bundle.update(
        kind="SOURCE_EXCLUSIVE180_RAW_MORNING_PROOF_V1",
        trusted_review_sha=trusted,
        capture_file_sha=capture_file_sha,
        anchor_file_sha=anchor_file_sha,
        blob_files=[
            {"path": str(target.path("blobs/sha256/" + sha)), "sha256": sha}
            for sha in sorted(_needed(inputs, trusted))
        ],
        legacy_derived_reads=0,
        requests_sent=0,
        new_fits=0,
    )
    path = target.write_json("proof-bundle.json", bundle)
    return bundle, path


def read_proof_bundle(path, expected_file_sha):
    value = _read_pinned_json(path, expected_file_sha)
    require(
        value.get("kind") == "SOURCE_EXCLUSIVE180_RAW_MORNING_PROOF_V1",
        "MORNING_RAW_PROOF_BUNDLE_REQUIRED",
    )
    inputs = {k: value[k] for k in PROOF_KEYS}
    blobs = {}
    for ref in value["blob_files"]:
        path = _regular(ref["path"])
        raw = path.read_bytes()
        sha = ref["sha256"]
        require(
            hashlib.sha256(raw).hexdigest() == sha and sha not in blobs,
            "MORNING_PROOF_BLOB_CHANGED",
        )
        blobs[sha] = raw
    inputs["blobs"] = blobs
    require(
        set(blobs) == _needed(inputs, value["trusted_review_sha"]),
        "MORNING_PROOF_BLOB_SET_CHANGED",
    )
    return inputs


def _load_runtime_for_morning(config_path, policy_path, day, clock):
    from .manual import strict_policy
    from .service import load_runtime

    policy, _pin = strict_policy(policy_path)
    return load_runtime(config_path, day=day, policy=policy, clock=clock)


def create_from_config(
    *,
    config_path,
    policy_path,
    day,
    proof_bundle_path,
    proof_bundle_file_sha,
    out,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    day = dt.date.fromisoformat(day) if isinstance(day, str) else day
    _now(clock, day, creating=True)
    runtime = _load_runtime_for_morning(config_path, policy_path, day, clock)
    require(
        day.isoformat() not in runtime["config"].get("morning_inputs", {}),
        "MORNING_DAY_ALREADY_REGISTERED",
    )
    inputs = read_proof_bundle(proof_bundle_path, proof_bundle_file_sha)
    return create_native_morning(
        runtime["history"],
        entry_receipt=runtime["entry"],
        expected_entry_receipt_sha=runtime["entry_sha"],
        expected_history_sha=runtime["config"]["history_raw_rows_sha"],
        expected_history_fast_sha=runtime["history"].audit.get("fast_frame_sha"),
        proof_inputs=inputs,
        activation=runtime["config"],
        out=out,
        clock=clock,
    )


def _register_native_morning(
    *,
    config_path,
    policy_path,
    manifest_path,
    manifest_file_sha,
    output=None,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    """Register a verified same-day seal, retaining byte-exact previous config/fence."""
    import json
    import os
    from horseracing_eval.source_exclusive180 import digest

    config_path = _regular(config_path)
    before = config_path.read_bytes()
    before_sha = hashlib.sha256(before).hexdigest()
    envelope = _read_pinned_json(manifest_path, manifest_file_sha)
    day = dt.date.fromisoformat(envelope["day"])
    _now(clock, day)
    runtime = _load_runtime_for_morning(config_path, policy_path, day, clock)
    require(
        runtime["config_file_sha"] == before_sha, "MORNING_CONFIG_CHANGED_DURING_LOAD"
    )
    metadata = {
        "manifest_path": str(_regular(manifest_path)),
        "file_sha": manifest_file_sha,
    }
    load_native_morning(
        metadata,
        history=runtime["history"],
        entry_receipt=runtime["entry"],
        expected_entry_receipt_sha=runtime["entry_sha"],
        expected_history_sha=runtime["config"]["history_raw_rows_sha"],
        expected_history_fast_sha=runtime["history"].audit.get("fast_frame_sha"),
        activation=runtime["config"],
        clock=clock,
    )
    config = runtime["config"]
    old = config.setdefault("morning_inputs", {}).get(day.isoformat())
    require(old is None or old == metadata, "MORNING_EXISTING_REGISTRATION_IMMUTABLE")
    if old == metadata:
        return config
    config["morning_inputs"][day.isoformat()] = metadata
    config.pop("activation_sha")
    config["activation_sha"] = digest(config)
    archive = ArtifactStore(
        ROOT / "artifacts/source-exclusive180/deployment/config-archive"
    )
    archive.write_bytes(before_sha + ".json", before)
    destination = Path(output).absolute() if output else config_path
    require(
        not any(p.is_symlink() for p in (destination, *destination.parents))
        and config_path.read_bytes() == before,
        "MORNING_CONFIG_CHANGED_BEFORE_REGISTER",
    )
    require(
        destination == config_path or not destination.exists(),
        "MORNING_CONFIG_OUTPUT_ALREADY_EXISTS",
    )
    raw = (
        json.dumps(
            config,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    temporary = destination.with_name(destination.name + ".morning180-tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        require(
            config_path.read_bytes() == before, "MORNING_CONFIG_CHANGED_BEFORE_REGISTER"
        )
        os.replace(temporary, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return config


def register_native_morning(*, config_path, **kwargs):
    """Serialize the manual config update; preserve the original source-mode fence."""
    import fcntl
    import os
    import stat

    path = _regular(config_path)
    lock = path.with_name(path.name + ".morning180.lock")
    require(not lock.is_symlink(), "MORNING_CONFIG_LOCK_SYMLINK")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_nlink == 1
            and info.st_uid == os.getuid()
            and stat.S_IMODE(info.st_mode) == 0o600,
            "MORNING_CONFIG_LOCK_INVALID",
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise MorningNotReady("MORNING_CONFIG_REGISTRATION_BUSY") from None
        return _register_native_morning(config_path=path, **kwargs)
    finally:
        os.close(fd)


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("capture-plan")
    plan.add_argument("--date", required=True, type=dt.date.fromisoformat)
    plan.add_argument("--policy", required=True, type=Path)
    plan.add_argument("--out", required=True, type=Path)
    prepare = sub.add_parser("prepare-proof")
    for name in ("capture", "capture-sha", "cas-root", "anchor", "anchor-sha", "out"):
        prepare.add_argument("--" + name, required=True)
    create = sub.add_parser("create")
    for name in ("date", "config", "policy", "proof-bundle", "proof-bundle-sha", "out"):
        create.add_argument("--" + name, required=True)
    register = sub.add_parser("register")
    for name in ("config", "policy", "manifest", "manifest-sha"):
        register.add_argument("--" + name, required=True)
    register.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.action == "capture-plan":
            from horseracing_scrape.jrdb.research179.collector import build_capture_plan
            from .manual import strict_policy

            policy, _sha = strict_policy(args.policy)
            require(
                args.date.isoformat() in policy.get("capture_only_dates", []),
                "MORNING_CAPTURE_DAY_NOT_APPROVED",
            )
            value = build_capture_plan(
                ["KYI", "CYB"],
                args.date,
                args.date,
                confirmed_daily_dates={"KYI": [args.date], "CYB": [args.date]},
                max_requests=2,
            )
            path = ArtifactStore(args.out.absolute().parent).write_json(
                args.out.name, value
            )
        elif args.action == "prepare-proof":
            value, path = prepare_proof_bundle(
                capture_path=args.capture,
                capture_file_sha=args.capture_sha,
                cas_root=args.cas_root,
                anchor_path=args.anchor,
                anchor_file_sha=args.anchor_sha,
                out=args.out,
            )
        elif args.action == "create":
            value, path = create_from_config(
                config_path=args.config,
                policy_path=args.policy,
                day=args.date,
                proof_bundle_path=args.proof_bundle,
                proof_bundle_file_sha=args.proof_bundle_sha,
                out=args.out,
            )
        else:
            value = register_native_morning(
                config_path=args.config,
                policy_path=args.policy,
                manifest_path=args.manifest,
                manifest_file_sha=args.manifest_sha,
                output=args.output,
            )
            path = Path(args.output or args.config)
        print(
            json.dumps(
                {
                    "status": value.get("status", "PLAN_FIXED"),
                    "path": str(path),
                    "file_sha": _file_sha(path),
                    "requests_sent": 0,
                    "business_rows_written": 0,
                }
            )
        )
        return 0
    except Exception as error:
        from .reasons import PUBLIC_REASON_CODES

        reason = (
            str(error)
            if isinstance(error, MorningNotReady) and str(error) in PUBLIC_REASON_CODES
            else type(error).__name__
        )
        print(
            json.dumps(
                {
                    "status": "NOT_READY",
                    "reason": reason,
                    "requests_sent": 0,
                    "business_rows_written": 0,
                }
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
