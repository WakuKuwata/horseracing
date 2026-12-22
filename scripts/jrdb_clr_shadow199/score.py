"""Local-only settlement of immutable, pre-race YEAR_END_RATE25 paired records.

This module imports no database, HTTP, plotting or model library. Official native
commit receipts supply labels; prediction probabilities are never recomputed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import uuid
from urllib.parse import urlsplit

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-shadow199"
SHA = re.compile("[a-f0-9]{64}")
JST = dt.timezone(dt.timedelta(hours=9))
ARMS = ("control", "shadow", "old112")
KNOWN = {"finished", "stopped", "disqualified", "cancelled", "excluded"}
_HASH_CACHE = {}
SK_VERSION = "mev-ens15-native201-sk-v1"
SK_PAIR_SCHEMA = "jrdb-clr-shadow199-pair-v2-sk-source"
REFERENCE_ROLE = "FROZEN_CLR191_REFERENCE_NOT_DISPLAYED"


class ScoreRefused(ValueError):
    pass


def require(value, reason):
    if not value:
        raise ScoreRefused(reason)


def aware(value):
    stamp = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    require(
        isinstance(stamp, dt.datetime)
        and stamp.tzinfo is not None
        and stamp.utcoffset() is not None,
        "AWARE_TIME_REQUIRED",
    )
    return stamp


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def sha(path):
    p = Path(path).absolute()
    require(
        p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)),
        "REGULAR_EVIDENCE_REQUIRED",
    )

    def statkey():
        s = p.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    before = statkey()
    if str(p) in _HASH_CACHE and _HASH_CACHE[str(p)][0] == before:
        return _HASH_CACHE[str(p)][1]
    with p.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(statkey() == before, "EVIDENCE_CHANGED_DURING_READ")
    _HASH_CACHE[str(p)] = before, digest
    return digest


def read(path, seal=None, expected=None, refs=None):
    p = Path(path).absolute()
    digest = sha(p)
    require(expected is None or digest == expected, "EVIDENCE_FILE_SHA_CHANGED")

    def unique(pairs):
        value = {}
        for k, v in pairs:
            require(k not in value, "DUPLICATE_JSON_KEY")
            value[k] = v
        return value

    value = json.loads(
        p.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "NONFINITE_JSON"),
    )
    require(isinstance(value, dict), "JSON_OBJECT_REQUIRED")
    if seal:
        require(
            value.get(seal)
            == identity_sha({k: v for k, v in value.items() if k != seal}),
            "EVIDENCE_SEMANTIC_SHA_CHANGED",
        )
    if refs is not None:
        refs[str(p)] = digest
    return value


def private_write(path, value, *, immutable):
    path = Path(path).absolute()
    require(
        not any(p.is_symlink() for p in (path, *path.parents)), "OUTPUT_SYMLINK_REFUSED"
    )
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = canonical(value) + b"\n"
    if immutable:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        if path.exists():
            require(path.is_file(), "DAILY_OUTPUT_NOT_REGULAR")
        fd, name = tempfile.mkstemp(prefix=".scoring-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)


def sealed(value, key):
    return {**value, key: identity_sha(value)}


def _key(row):
    hid, n = row.get("horse_id"), row.get("horse_number")
    require(
        isinstance(hid, str)
        and re.fullmatch("[0-9]{10}", hid)
        and type(n) is int
        and 1 <= n <= 99,
        "HORSE_IDENTITY_INVALID",
    )
    return hid, n


def _field(rows):
    require(isinstance(rows, list) and rows, "FULL_FIELD_REQUIRED")
    values = {_key(r): r for r in rows}
    require(
        len(values) == len(rows)
        and len({k[0] for k in values}) == len(rows)
        and len({k[1] for k in values}) == len(rows),
        "DUPLICATE_HORSE_IDENTITY",
    )
    return values


def _contract(value):
    require(
        value.get("source_contract_version") == VERSION
        and value.get("source_contract_sha") == CONTRACT_SHA,
        "NATIVE_SOURCE_CONTRACT_REQUIRED",
    )


def _settlement(day, rid, output, source_path, marker_path, now, refs):
    out = Path(output).absolute()
    source_path = Path(source_path).absolute()
    marker_path = Path(marker_path).absolute()
    require(
        source_path == out / "settlement-source.json"
        and marker_path == out / "settlement-receipt.committed.json",
        "SETTLEMENT_PATH_SCOPE_CHANGED",
    )
    marker = read(marker_path, "commit_sha", refs=refs)
    source = read(
        source_path, "receipt_sha", expected=marker.get("source_file_sha"), refs=refs
    )
    receipt_path = out / "settlement-receipt.json"
    receipt = read(
        receipt_path, "receipt_sha", expected=marker.get("receipt_file_sha"), refs=refs
    )
    for obj, kind, status in (
        (source, "SOURCE_EXCLUSIVE180_SETTLEMENT_SOURCE_V1", "PREPARED"),
        (marker, "SOURCE_EXCLUSIVE180_SETTLEMENT_COMMIT_V1", "COMMITTED"),
        (receipt, "SOURCE_EXCLUSIVE180_SETTLEMENT_WRITE_V1", "STAGED"),
    ):
        _contract(obj)
        require(
            obj.get("kind") == kind
            and obj.get("status") == status
            and obj.get("day") == day,
            "NATIVE_COMMITTED_SETTLEMENT_REQUIRED",
        )
    require(
        marker.get("race_id") == source.get("race_id") == rid
        and receipt.get("race_ids") == [rid]
        and marker.get("source_path") == str(source_path)
        and marker.get("receipt_path") == str(receipt_path)
        and marker.get("receipt_sha") == receipt["receipt_sha"],
        "SETTLEMENT_RACE_OR_BINDING_CHANGED",
    )
    require(
        source.get("entry_receipt_sha") == receipt.get("entry_receipt_sha")
        and source.get("official_receipt_shas") == receipt.get("official_receipt_shas")
        and source.get("source_policy_sha256") == receipt.get("source_policy_sha256"),
        "SETTLEMENT_SOURCE_BINDING_CHANGED",
    )
    commit_time = aware(marker.get("committed_at"))
    require(commit_time <= now, "FUTURE_SETTLEMENT_COMMIT")
    inserted = receipt.get("fact_rows_inserted")
    last_3f_filled = receipt.get("last_3f_rows_filled", 0)
    enriched = receipt.get("result_rows_enriched", last_3f_filled)
    weights_filled = receipt.get("body_weight_rows_filled", 0)
    written = marker.get("written")
    field_rows = receipt.get("field")
    require(
        SHA.fullmatch(str(source.get("entry_receipt_sha")))
        and SHA.fullmatch(str(source.get("source_policy_sha256")))
        and type(inserted) is int
        and inserted >= 0
        and isinstance(field_rows, list)
        and type(last_3f_filled) is int
        and type(enriched) is int
        and 0 <= last_3f_filled <= enriched <= len(field_rows)
        and type(weights_filled) is int
        and 0 <= weights_filled <= len(field_rows)
        and type(written) is int
        and written == inserted + enriched + weights_filled
        and receipt.get("payout_unit") == "JPY_PER_100_YEN"
        and all(
            type(receipt.get(k)) is int and receipt[k] == 0
            for k in (
                "legacy_results_modified",
                "prediction_rows_written",
                "decision_rows_written",
                "purchase_rows_written",
                "horse_rows_written",
                "new_fits",
            )
        ),
        "SETTLEMENT_COMMIT_PROFILE_CHANGED",
    )
    official = source.get("official_receipts")
    pins = source.get("official_receipt_shas")
    require(
        isinstance(official, list) and len(official) == 2 and len(pins) == 2,
        "OFFICIAL_RESULT_PAYOUT_PAIR_REQUIRED",
    )
    kinds = {}
    times = []
    for body, pin in zip(official, pins, strict=True):
        _contract(body)
        kind = body.get("kind")
        url = urlsplit(body.get("source_url", ""))
        require(
            kind in {"results", "payouts"}
            and kind not in kinds
            and identity_sha(body) == pin
            and body.get("source") == "jra_official"
            and body.get("block_state") == "published"
            and body.get("race_id") == rid
            and body.get("race_date") == day
            and body.get("source_policy_sha256") == source["source_policy_sha256"]
            and SHA.fullmatch(str(body.get("body_sha256")))
            and set(body.get("parser_source_sha256", {})) == {kind}
            and SHA.fullmatch(str(body["parser_source_sha256"][kind]))
            and url.scheme == "https"
            and url.hostname in {"jra.go.jp", "www.jra.go.jp"}
            and url.username is None
            and url.password is None
            and url.port in (None, 443),
            "PUBLISHED_OFFICIAL_RESULT_REQUIRED",
        )
        stamp = aware(body.get("observed_at"))
        require(stamp <= commit_time <= now, "FUTURE_OFFICIAL_OBSERVATION")
        times.append(stamp)
        kinds[kind] = body
    post = aware(kinds["results"].get("race_header", {}).get("post_time"))
    require(
        post.astimezone(JST).date().isoformat() == day and all(t > post for t in times),
        "OFFICIAL_RESULT_NOT_AFTER_POST",
    )
    field = _field(field_rows)
    raw = _field(kinds["results"].get("rows"))
    require(
        set(field) == set(raw) and all(r.get("race_id") == rid for r in field.values()),
        "OFFICIAL_FULL_FIELD_DIFFERS",
    )
    for key, row in field.items():
        value = raw[key].get("values", {})
        require(
            row.get("result_status") in KNOWN
            and row.get("result_status") == value.get("result_status")
            and row.get("finish_order") == value.get("finish_order"),
            "OFFICIAL_RESULT_LABELS_DIFFER",
        )
    labels = [
        {
            "horse_id": h,
            "horse_number": n,
            "result_status": field[h, n]["result_status"],
            "finish_order": field[h, n].get("finish_order"),
        }
        for h, n in sorted(field)
    ]
    return {
        "source": source,
        "marker": marker,
        "receipt": receipt,
        "post": post,
        "observed_at": min(times),
        "labels": labels,
        "label_sha": identity_sha(labels),
    }


def _pair(day, rid, settlement, refs):
    path = BASE / day / "pairs" / f"{rid}.json"
    if not path.exists():
        return None, "MISSING_PAIR"
    pair = read(path, "pair_sha", refs=refs)
    require(
        pair.get("schema_version") in {"jrdb-clr-shadow199-pair-v1", SK_PAIR_SCHEMA}
        and pair.get("status") == "CAPTURED"
        and pair.get("day") == day
        and pair.get("race_id") == rid,
        "PAIR_SCOPE_CHANGED",
    )
    pubpath = BASE / day / "pair-publications" / f"{rid}.json"
    if not pubpath.exists():
        return pair, "PAIR_PUBLICATION_NOT_PROVEN"
    pub = read(pubpath, "publication_sha", refs=refs)
    require(
        pub.get("day") == day
        and pub.get("race_id") == rid
        and pub.get("pair_path") == str(path.absolute())
        and pub.get("post_time") == pair.get("post_time")
        and pub.get("pair_file_sha") == refs[str(path.absolute())]
        and pub.get("pair_sha") == pair["pair_sha"],
        "PAIR_PUBLICATION_BINDING_CHANGED",
    )
    if pub.get("status") != "ON_TIME":
        return pair, "PAIR_PUBLICATION_LATE"
    post = aware(pair.get("post_time"))
    published = aware(pub.get("published_at"))
    require(
        aware(pair.get("cutoff"))
        <= aware(pair.get("production_completed_at"))
        <= aware(pair.get("completed_at"))
        <= aware(pair.get("capture_time"))
        <= published
        < post
        < settlement["observed_at"],
        "PAIR_NOT_SAVED_BEFORE_RACE",
    )
    if post != settlement["post"]:
        return pair, "POST_TIME_CHANGED"
    for p, h in pair.get("physical_references", {}).items():
        require(sha(p) == h, "PAIR_SOURCE_BYTES_CHANGED")
        refs[str(Path(p).absolute())] = h
    require(pair.get("physical_references"), "PAIR_PHYSICAL_REFERENCES_REQUIRED")
    config = read(
        pair["config"]["path"],
        "config_sha",
        expected=pair["config"]["file_sha"],
        refs=refs,
    )
    require(
        config["config_sha"] == pair["config"]["config_sha"]
        and config.get("schema_version") == "jrdb-clr-shadow199-config-v1"
        and config.get("condition") == pair.get("condition") == "YEAR_END_RATE25"
        and config.get("weights")
        == {"win112": 0.5, "winCLR": 0.375, "yearend_small": 0.125}
        and config.get("post_blend_normalization") is False
        and pair.get("post_blend_normalization") is False
        and pair.get("automatic_adoption") is False,
        "PAIR_FIXED_CONFIG_CHANGED",
    )
    pdsc = pair["source"]["receipt"]
    cdsc = pair["source"]["commit_marker"]
    production = read(pdsc["path"], "receipt_sha", expected=pdsc["file_sha"], refs=refs)
    commit = read(cdsc["path"], "commit_sha", expected=cdsc["file_sha"], refs=refs)
    _contract(production)
    _contract(commit)
    is_sk = pair["schema_version"] == SK_PAIR_SCHEMA
    require(
        production["receipt_sha"] == pdsc["receipt_sha"]
        and commit["commit_sha"] == cdsc["commit_sha"]
        and production.get("kind") == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1"
        and production.get("status") == "PREPARED"
        and production.get("legacy_model_fallback") is False
        and production.get("probabilities_normalized") is False
        and commit.get("kind") == "SOURCE_EXCLUSIVE180_COMMIT_V1"
        and commit.get("status") == "COMMITTED"
        and production.get("race_id") == commit.get("race_id") == rid
        and production.get("race_date") == day
        and commit.get("receipt_file_sha") == pdsc["file_sha"]
        and commit.get("receipt_sha") == production["receipt_sha"]
        and commit.get("receipt_path") == pdsc["path"]
        and production.get("model_version")
        == commit.get("model_version")
        == (SK_VERSION if is_sk else config.get("production_model_version"))
        and production.get("prediction_audit", {}).get("head")
        == ("winSK" if is_sk else "winCLR")
        and production.get("prediction_audit")
        == pair.get("production_prediction_audit")
        and production.get("entry_receipt_sha")
        == settlement["source"]["entry_receipt_sha"]
        and aware(production.get("computed_at"))
        == aware(pair["production_completed_at"])
        and aware(production["computed_at"])
        <= aware(commit.get("committed_at"))
        <= aware(pair["completed_at"]),
        "PRODUCTION_PAIR_COMMIT_CHANGED",
    )
    active = _field(production.get("predictions"))
    control = _field(pair["predictions"]["displayed" if is_sk else "control"])
    fields = _field(production.get("field"))
    recorded = _field(pair["field"])
    require(
        set(active) == set(control) == set(fields) == set(recorded)
        and all(
            abs(active[k]["p_raw"] - control[k]["p_raw"]) <= 1e-12
            and fields[k]["odds_used"] == recorded[k]["odds"]
            for k in active
        ),
        "ACTUAL_CONTROL_PROBABILITY_OR_QUOTE_CHANGED",
    )
    snapshot = pair["feature_snapshot"]
    snapshot_file_sha = sha(snapshot["path"])
    require(
        snapshot_file_sha == snapshot["file_sha"]
        and snapshot["native_features_sha"]
        == production["prediction_audit"][
            "clr_reference_features_sha" if is_sk else "native_features_sha"
        ],
        "CAPTURED_FEATURE_SNAPSHOT_CHANGED",
    )
    refs[str(Path(snapshot["path"]).absolute())] = snapshot_file_sha
    for key, auditkey in (
        ("win112", "parent112_probability_sha"),
        ("winCLR", "parentCLR_probability_sha"),
    ):
        vector = pair["parent_probabilities"][key]
        digest = hashlib.sha256(
            b"".join(struct.pack("<d", float(p)) for p in vector)
        ).hexdigest()
        require(
            digest == production["prediction_audit"]["clr_blend"][auditkey],
            "ACTUAL_PARENT_VECTOR_CHANGED",
        )
    if is_sk:
        _sk_pair_binding(pair, production, config, refs)
    return pair, None


def _sk_pair_binding(pair, production, config, refs):
    """Real committed SK supplies timing/field; old CLR remains the fixed reference."""
    audit = production["prediction_audit"]
    require(
        pair.get("control_role") == REFERENCE_ROLE
        and pair.get("displayed_role") == "REAL_COMMITTED_SK"
        and pair.get("reference_control_model_version")
        == config.get("production_model_version")
        and pair.get("actual_production_native_features_sha")
        == audit.get("native_features_sha")
        and audit.get("clr_blend", {}).get("reference_only") is True,
        "SK_REFERENCE_MUST_NOT_CLAIM_DISPLAYED_CONTROL",
    )
    activation_path = production["model_config_snapshot_path"]
    activation = read(
        activation_path,
        "activation_sha",
        expected=production["model_config_file_sha"],
        refs=refs,
    )
    descriptor = activation.get("jrdb_sk_adoption")
    require(
        isinstance(descriptor, dict)
        and set(descriptor) == {"promotion_path", "promotion_file_sha"},
        "SK_PROMOTION_DESCRIPTOR_REQUIRED",
    )
    promotion = read(
        descriptor["promotion_path"],
        "promotion_sha",
        expected=descriptor["promotion_file_sha"],
        refs=refs,
    )
    model_shas = audit.get("model_shas", {}).get("winSK")
    binding = pair.get("actual_production_binding", {})
    require(
        promotion.get("schema_version") == "jrdb-sk-promotion201-v1"
        and promotion.get("status") == "PROMOTED"
        and promotion.get("head") == "winSK"
        and promotion.get("model_version") == SK_VERSION
        and promotion.get("weights") == {"win112": 0.5, "winSK": 0.5}
        and promotion.get("parent112_model_shas")
        == config["production_model_shas"]["win112"]
        and isinstance(model_shas, list)
        and len(model_shas) == len(set(model_shas)) == 15
        and all(SHA.fullmatch(str(h)) for h in model_shas)
        and promotion.get("model_shas") == model_shas
        and binding
        == {
            "model_version": SK_VERSION,
            "promotion": descriptor,
            "model_shas": model_shas,
            "activation_snapshot": {
                "path": str(Path(activation_path).absolute()),
                "file_sha": production["model_config_file_sha"],
            },
        }
        and activation.get("jrdb_clr_adoption")
        == config["production_promotions"]["jrdb_clr_adoption"]
        and all(
            audit.get("model_shas", {}).get(k) == v
            for k, v in config["production_model_shas"].items()
        ),
        "SK_PROMOTION_OR_FROZEN_PARENT_BINDING_CHANGED",
    )
    for filename, digest in promotion.get("physical_references", {}).items():
        require(sha(filename) == digest, "SK_PROMOTION_REFERENCE_CHANGED")
        refs[str(Path(filename).absolute())] = digest
    parents = pair["parent_probabilities"]
    sk = audit.get("sk_blend", {})
    p112, psk = parents["win112"], parents.get("winSK")
    require(
        isinstance(psk, list)
        and psk == sk.get("parentSK_probabilities")
        and len(psk) == len(p112) == len(pair["ordered_horse_keys"])
        and all(type(p) in (int, float) and math.isfinite(p) and 0 < p < 1 for p in psk)
        and abs(math.fsum(psk) - 1) <= 1e-12
        and sk.get("weights") == {"win112": 0.5, "winSK": 0.5},
        "SK_PARENT_VECTOR_INVALID",
    )
    for vector, field in (
        (p112, "parent112_probability_sha"),
        (psk, "parentSK_probability_sha"),
    ):
        digest = hashlib.sha256(
            b"".join(struct.pack("<d", float(p)) for p in vector)
        ).hexdigest()
        require(sk.get(field) == digest, "SK_PARENT_VECTOR_CHANGED")
    shown = _field(pair["predictions"]["displayed"])
    require(
        all(
            abs(shown[h, n]["p_raw"] - (0.5 * p112[i] + 0.5 * psk[i])) <= 1e-12
            for i, (_rid, h, n) in enumerate(pair["ordered_horse_keys"])
        ),
        "SK_DISPLAYED_BLEND_CHANGED",
    )


def _rows(pair, labels):
    actual = _field(labels)
    known = _field(pair["field"])
    if set(actual) != set(known):
        return [], "FIELD_CHANGED_AFTER_CAPTURE"
    if any(x["result_status"] in {"cancelled", "excluded"} for x in actual.values()):
        return [], "CANCELLATION_OR_EXCLUSION"
    winners = [
        k
        for k, v in actual.items()
        if v["result_status"] == "finished" and v["finish_order"] == 1
    ]
    if len(winners) != 1:
        return [], "DEAD_HEAT_OR_NON_UNIQUE_WINNER"
    for v in actual.values():
        require(
            v["result_status"] != "finished"
            or type(v["finish_order"]) is int
            and v["finish_order"] >= 1,
            "RESULT_LABEL_STATUS_INVALID",
        )
    predictions = {a: _field(pair["predictions"][a]) for a in ("control", "shadow")}
    require(
        all(set(p) == set(known) for p in predictions.values()),
        "PAIRED_PREDICTION_FIELD_CHANGED",
    )
    ordered = pair["ordered_horse_keys"]
    require(
        len(ordered) == len(known)
        and {tuple(x) for x in ordered} == {(pair["race_id"], h, n) for h, n in known},
        "ORDERED_FIELD_KEYS_CHANGED",
    )
    parents = pair["parent_probabilities"]
    require(
        all(
            isinstance(parents[k], list) and len(parents[k]) == len(ordered)
            for k in ("win112", "winCLR", "yearend_small")
        ),
        "PARENT_VECTOR_LENGTH_CHANGED",
    )

    def prob(v):
        require(
            type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1,
            "FINITE_RAW_PROBABILITY_REQUIRED",
        )
        return float(v)

    require(
        abs(math.fsum(prob(p) for p in parents["winCLR"]) - 1) < 1e-12
        and abs(math.fsum(prob(p) for p in parents["yearend_small"]) - 1) < 1e-12,
        "CONDITIONAL_PARENT_MASS_CHANGED",
    )
    rows = []
    for i, (rid, h, n) in enumerate(ordered):
        key = h, n
        old, clr, small = (
            prob(parents[k][i]) for k in ("win112", "winCLR", "yearend_small")
        )
        control, shadow = (
            prob(predictions[a][key]["p_raw"]) for a in ("control", "shadow")
        )
        require(
            abs(control - (0.5 * old + 0.5 * clr)) <= 1e-12
            and abs(shadow - (0.5 * old + 0.375 * clr + 0.125 * small)) <= 1e-12,
            "SHADOW_FIXED_FORMULA_CHANGED",
        )
        odds = known[key].get("odds")
        require(
            type(odds) in (float, int) and math.isfinite(odds) and odds > 0,
            "PRE_RACE_ODDS_REQUIRED",
        )
        rows.append(
            {
                "horse_id": h,
                "horse_number": n,
                "odds": odds,
                "field_size": len(known),
                "won": int(key == winners[0]),
                "control": control,
                "shadow": shadow,
                "old112": old,
            }
        )
    require(
        abs(
            math.fsum(r["control"] for r in rows) - math.fsum(r["shadow"] for r in rows)
        )
        <= 1e-12,
        "SHADOW_RAW_RACE_MASS_CHANGED",
    )
    return rows, None


def _ece(rows, arm):
    values = sorted(((r[arm], r["won"]) for r in rows), key=lambda x: x[0])
    n = len(values)
    start = 0
    ece = 0.0
    counts = []
    for i in range(1, 11):
        end = i * n // 10
        if end <= start:
            continue
        while end < n and values[end][0] == values[end - 1][0]:
            end += 1
        segment = values[start:end]
        size = end - start
        ece += (
            size
            / n
            * abs(
                math.fsum(p for p, y in segment) / size
                - math.fsum(y for p, y in segment) / size
            )
        )
        counts.append(size)
        start = end
        if start >= n:
            break
    return {"ece": ece, "n_bins": len(counts), "bin_counts": counts}


def metrics(events, arm):
    rows = [r for event in events for r in event["rows"]]
    if not events:
        return None

    def clip(p):
        return min(1.0 - 1e-15, max(1e-15, p))

    losses = []
    wins = []
    sums = []
    for event in events:
        rs = event["rows"]
        total = math.fsum(r[arm] for r in rs)
        require(total > 0, "ZERO_RACE_PROBABILITY_MASS")
        winner = next(r for r in rs if r["won"] == 1)
        losses.append(-math.log(clip(winner[arm] / total)))
        wins.append(min(rs, key=lambda r: (-r[arm], r["horse_number"]))["won"])
        sums.append(total)
    return {
        "winner_nll": math.fsum(losses) / len(losses),
        "logloss": math.fsum(
            -r["won"] * math.log(clip(r[arm]))
            - (1 - r["won"]) * math.log1p(-clip(r[arm]))
            for r in rows
        )
        / len(rows),
        "brier": math.fsum((r[arm] - r["won"]) ** 2 for r in rows) / len(rows),
        **_ece(rows, arm),
        "n_horses": len(rows),
        "n_races": len(events),
        "n_days": 1,
        "mean_sum_p": math.fsum(sums) / len(sums),
        "min_sum_p": min(sums),
        "max_sum_p": max(sums),
        "top1": {
            "correct": sum(wins),
            "races": len(events),
            "rate": sum(wins) / len(events),
        },
    }


def raw_gate(candidate, control):
    limit = max(control["ece"] * 1.5, control["ece"] + 0.001)
    return {
        "pass": candidate["logloss"] - control["logloss"] <= 0.0002
        and candidate["brier"] - control["brier"] <= 0.0001
        and candidate["ece"] <= limit,
        "logloss_delta": candidate["logloss"] - control["logloss"],
        "brier_delta": candidate["brier"] - control["brier"],
        "ece_limit": limit,
    }


def _aggregate(day):
    root = BASE / day
    events = []
    refs = {}
    for p in sorted((root / "settlements").glob("*.json")):
        event = read(p, "score_sha", refs=refs)
        require(
            event["day"] == day and event["status"] in {"SCORED", "EXCLUDED"},
            "DAILY_EVENT_SCOPE_CHANGED",
        )
        for source, digest in event["physical_references"].items():
            require(sha(source) == digest, "IMMUTABLE_SCORE_SOURCE_CHANGED")
            refs[source] = digest
        events.append(event)
    captured = set()
    for p in (root / "pairs").glob("*.json"):
        pair = read(p, "pair_sha", refs=refs)
        require(
            pair.get("day") == day
            and pair.get("race_id") == p.stem
            and pair.get("status") == "CAPTURED",
            "DAILY_PAIR_SCOPE_CHANGED",
        )
        captured.add(p.stem)
    settled = {e["race_id"] for e in events}
    observed = captured | settled
    scopepath = root / "scope.json"
    denominator_label = "OBSERVED_PAIRS_AND_NATIVE_RESULTS_ONLY"
    scheduled = False
    if scopepath.exists():
        scope = read(scopepath, "scope_sha", refs=refs)
        require(
            scope["schema_version"] == "jrdb-clr-shadow199-scope-v1"
            and scope["day"] == day,
            "SCHEDULED_SCOPE_CHANGED",
        )
        for p, h in scope["source_refs"].items():
            require(sha(p) == h, "SCHEDULED_SCOPE_REFERENCE_CHANGED")
            refs[p] = h
        expected = set(scope["scheduled_race_ids"])
        dispatched = set(scope.get("dispatched_race_ids", []))
        require(
            dispatched <= expected and observed <= expected,
            "SCORING_RACE_OUTSIDE_SCHEDULED_SCOPE",
        )
        denominator_label = "REGISTERED_SCHEDULED_RACES"
        observed = expected
        scheduled = True
    excluded = {}
    for e in events:
        if e["status"] == "EXCLUDED":
            excluded[e["reason"]] = excluded.get(e["reason"], 0) + 1
    eligible = [e for e in events if e["status"] == "SCORED"]
    quality = {a: metrics(eligible, a) for a in ARMS}
    primary = raw_gate(quality["shadow"], quality["control"]) if eligible else None
    secondary = raw_gate(quality["shadow"], quality["old112"]) if eligible else None
    value = {
        "schema_version": "jrdb-clr-shadow199-daily-score-v1",
        "day": day,
        "status": "PENDING_RESULTS"
        if observed - settled
        else "OBSERVED_RESULTS_SETTLED",
        "coverage_scope": denominator_label,
        "scheduled_denominator_proven": scheduled,
        "denominator_races": len(observed),
        "captured_pairs": len(captured),
        "settled_races": len(settled),
        "eligible_paired_races": len(eligible),
        "pending_races": sorted(observed - settled),
        "excluded_by_reason": excluded,
        "operational_error_count": len(
            list((root / "operational-errors").glob("*.json"))
        ),
        "metrics": quality,
        "delta_nll": quality["shadow"]["winner_nll"] - quality["control"]["winner_nll"]
        if eligible
        else None,
        "raw_dual": {"control": primary, "old112": secondary},
        "raw_quality_pass": bool(primary["pass"] and secondary["pass"])
        if eligible
        else None,
        "nominal_improvement_supported": None,
        "noninferiority_pass": None,
        "automatic_adoption": False,
        "database_connections": 0,
        "HTTP": 0,
        "new_fits": 0,
        "physical_references": refs,
    }
    reference_count = sum(e.get("control_role") == REFERENCE_ROLE for e in eligible)
    if reference_count:
        value.update(
            control_role="FROZEN_CLR191_REFERENCE",
            control_is_actual_displayed_for_all=False,
            counterfactual_control_races=reference_count,
            displayed_SK_is_not_comparison_control=True,
        )
    value = sealed(value, "daily_sha")
    private_write(root / "daily-score.json", value, immutable=False)
    return value


def settle(
    day,
    race_id,
    output,
    source_path,
    marker_path,
    *,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    """Fail-open hook: validation errors are operational records, never model exclusions."""
    day = day.isoformat() if type(day) is dt.date else day
    require(
        isinstance(day, str) and dt.date.fromisoformat(day).isoformat() == day,
        "DAY_REQUIRED",
    )
    require(
        isinstance(race_id, str)
        and re.fullmatch("[0-9]{12}", race_id)
        and race_id[:4] == day[:4],
        "RACE_ID_REQUIRED",
    )
    root = BASE / day
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    now = aware(clock())
    refs = {}
    try:
        require(
            not any(p.is_symlink() for p in (root, *root.parents)),
            "OUTPUT_SYMLINK_REFUSED",
        )
        with (root / "scoring.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            official = _settlement(
                day, race_id, output, source_path, marker_path, now, refs
            )
            path = root / "settlements" / f"{race_id}.json"
            if path.exists():
                event = read(path, "score_sha")
                require(
                    event["day"] == day
                    and event["race_id"] == race_id
                    and event["official_label_sha"] == official["label_sha"],
                    "SETTLED_RESULT_CORRECTION_REFUSED",
                )
                status = "SHADOW_ALREADY_SETTLED"
            else:
                pair, reason = _pair(day, race_id, official, refs)
                rows = []
                if pair is not None and reason is None:
                    rows, reason = _rows(pair, official["labels"])
                event = sealed(
                    {
                        "schema_version": "jrdb-clr-shadow199-race-score-v1",
                        "day": day,
                        "race_id": race_id,
                        "status": "EXCLUDED" if reason else "SCORED",
                        "reason": reason,
                        "scored_at": now.isoformat(),
                        "pair_sha": pair["pair_sha"] if pair else None,
                        "pair_file_sha": refs.get(
                            str((root / "pairs" / f"{race_id}.json").absolute())
                        ),
                        "official_label_sha": official["label_sha"],
                        "official_commit_sha": official["marker"]["commit_sha"],
                        "official_observed_at": official["observed_at"].isoformat(),
                        "rows": rows,
                        "physical_references": refs,
                        "HTTP": 0,
                        "database_connections": 0,
                        "new_fits": 0,
                    },
                    "score_sha",
                )
                if pair is not None and pair.get("schema_version") == SK_PAIR_SCHEMA:
                    event.pop("score_sha")
                    event.update(
                        control_role=REFERENCE_ROLE,
                        actual_displayed_model_version=SK_VERSION,
                        actual_displayed_is_not_comparison_control=True,
                    )
                    event = sealed(event, "score_sha")
                private_write(path, event, immutable=True)
                status = "SHADOW_EXCLUDED" if reason else "SHADOW_SCORED"
            daily = _aggregate(day)
            return {
                "status": status,
                "race_id": race_id,
                "reason": event["reason"],
                "score_path": str(path),
                "score_file_sha": sha(path),
                "daily_score_path": str(root / "daily-score.json"),
                "daily_sha": daily["daily_sha"],
                "new_fits": 0,
                "HTTP": 0,
                "database_connections": 0,
            }
    except Exception as error:
        reason = (
            str(error)
            if isinstance(error, ScoreRefused)
            and re.fullmatch("[A-Z0-9_]+", str(error))
            else "UNEXPECTED_SCORER_ERROR"
        )
        value = sealed(
            {
                "schema_version": "jrdb-clr-shadow199-scoring-error-v1",
                "status": "SHADOW_SCORE_ERROR",
                "day": day,
                "race_id": race_id,
                "at": now.isoformat(),
                "reason": reason,
                "error_type": type(error).__name__,
                "physical_references": refs,
                "automatic_retry_by_scorer": False,
                "HTTP": 0,
                "database_connections": 0,
                "new_fits": 0,
            },
            "error_sha",
        )
        private_write(
            root / "operational-errors" / f"{uuid.uuid4().hex}.json",
            value,
            immutable=True,
        )
        return {
            "status": "SHADOW_SCORE_ERROR",
            "race_id": race_id,
            "reason": reason,
            "new_fits": 0,
            "HTTP": 0,
            "database_connections": 0,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day", required=True)
    p.add_argument("--race-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--marker", type=Path, required=True)
    a = p.parse_args()
    result = settle(a.day, a.race_id, a.output, a.source, a.marker)
    print(json.dumps(result, sort_keys=True))
    return 2 if result["status"] == "SHADOW_SCORE_ERROR" else 0


if __name__ == "__main__":
    raise SystemExit(main())
