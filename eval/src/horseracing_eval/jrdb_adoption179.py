"""Stdlib-only activation and row-lineage contract for the user-adopted JRDB head.

This module never infers probabilities or imports the training stack. An invalid or
missing activation/receipt leaves the existing V5 series effective.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from .independent_heads import binding as _winner_binding
from .independent_heads import repository_root

ROOT = repository_root()
VERSION = "mev-ens15-jrdb179-t2m1-v1"
FALLBACK_VERSION = "mev-ens15-jrdb-v5"
DEFAULT_ACTIVATION = ROOT / "config/jrdb-production179.json"
JST = dt.timezone(dt.timedelta(hours=9))
SHA = re.compile(r"[0-9a-f]{64}")
RACE_ID = re.compile(r"[0-9]{12}")


def digest(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_path(value: str | Path) -> Path:
    original = Path(value)
    original = (
        original if original.is_absolute() else ROOT / "artifacts/jrdb-feature-cycle179" / original
    )
    root = (ROOT / "artifacts").resolve()
    resolved = original.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("artifact outside canonical storage")
    for part in (original, *original.parents):
        if part.is_symlink():
            raise ValueError("artifact symlink refused")
        if part == ROOT:
            break
    return resolved


def _read(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("object required")
    return value


def _body(value: dict, key: str) -> dict:
    return {k: v for k, v in value.items() if k != key}


def _aware(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("aware time required")
    return parsed.astimezone(dt.UTC)


def load_activation(path: Path | None = None) -> dict | None:
    """Return a validated active decision, or None so callers keep the V5 series."""
    try:
        source = Path(path) if path is not None else DEFAULT_ACTIVATION
        if source.is_symlink() or any(p.is_symlink() for p in source.parents):
            return None
        value = _read(source)
        if (
            value.get("schema_version") != 1
            or value.get("enabled") is not True
            or value.get("version") != VERSION
            or value.get("fallback_version") != FALLBACK_VERSION
            or value.get("authorization", {}).get("basis") != "USER_EXPLICIT_EXCEPTION"
            or value.get("activation_sha") != digest(_body(value, "activation_sha"))
        ):
            return None
        runtime = artifact_path(value["runtime_path"])
        manifest = artifact_path(value["model_manifest_path"])
        if (
            _sha(runtime) != value["runtime_file_sha"]
            or _read(runtime).get("operational_registration_sha")
            != value["runtime_registration_sha"]
            or not SHA.fullmatch(value["runtime_registration_sha"])
            or _sha(manifest) != value["model_manifest_sha"]
        ):
            return None
        model = _read(manifest)
        if model.get("year") != 2026 or model.get("version") != VERSION:
            return None
        return value
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def receipt_path(race_id: str) -> Path:
    if not RACE_ID.fullmatch(race_id):
        raise ValueError("invalid race ID")
    return ROOT / "artifacts/jrdb-production179/receipts" / f"{race_id}.json"


def _get(row: Any, key: str) -> Any:
    return row[key] if isinstance(row, dict) else getattr(row, key)


def binding(rows: list[Any]) -> dict:
    """Bind every displayed value and the price/pending provenance to its stored run."""
    value = _winner_binding(rows)
    provenance = []
    for row in rows:
        observed = _get(row, "odds_observed_at")
        observed = observed.isoformat() if isinstance(observed, dt.datetime) else observed
        expected = Decimal(str(_get(row, "expected_return")))
        if not expected.is_finite():
            raise ValueError("invalid expected return")
        provenance.append(
            {
                "horse_id": str(_get(row, "horse_id")),
                "expected_return": format(expected.normalize(), "f"),
                "odds_observed_at": _aware(observed).isoformat(),
                "result_pending_at_compute": _get(row, "result_pending_at_compute"),
                "logic_version": str(_get(row, "logic_version")),
            }
        )
    value["price_provenance"] = sorted(provenance, key=lambda r: r["horse_id"])
    return value


def field_keys(rows: list[Any]) -> list[dict]:
    return sorted(
        [
            {"horse_id": str(_get(r, "horse_id")), "horse_number": int(_get(r, "horse_number"))}
            for r in rows
        ],
        key=lambda r: (r["horse_id"], r["horse_number"]),
    )


def validate_receipt(
    rows: list[Any], activation: dict, fallback_rows: list[Any] | None = None
) -> bool:
    """Validate immutable input lineage and the exact currently stored, whole-race run."""
    try:
        bound = binding(rows)
        race_id = bound["race_id"]
        receipt = _read(artifact_path(receipt_path(race_id)))
        if not fallback_rows:
            return False
        baseline = binding(fallback_rows)
        if (
            receipt.get("baseline_binding") != baseline
            or baseline["winner_model_version"] != FALLBACK_VERSION
            or baseline["race_id"] != race_id
            or field_keys(fallback_rows) != field_keys(rows)
            or {r["horse_id"]: r["odds_used"] for r in baseline["rows"]}
            != {r["horse_id"]: r["odds_used"] for r in bound["rows"]}
        ):
            return False
        if (
            receipt.get("schema_version") != 1
            or bound["winner_model_version"] != VERSION
            or receipt.get("activation_sha") != activation["activation_sha"]
            or receipt.get("runtime_registration_sha") != activation["runtime_registration_sha"]
            or receipt.get("receipt_sha") != digest(_body(receipt, "receipt_sha"))
            or receipt.get("binding") != bound
            or receipt.get("field_keys") != field_keys(rows)
            or len(rows) < 2
        ):
            return False
        day = dt.date.fromisoformat(receipt["race_date"])
        if not dt.date(2026, 11, 9) <= day <= dt.date(2026, 12, 31):
            return False
        computed = _aware(bound["win_computed_at"])
        if computed.astimezone(JST).date() != day:
            return False
        if len({int(_get(r, "horse_number")) for r in rows}) != len(rows):
            return False
        for row in rows:
            probability = Decimal(str(_get(row, "win_prob")))
            odds = Decimal(str(_get(row, "odds_used")))
            expected = Decimal(str(_get(row, "expected_return")))
            if (
                not probability.is_finite()
                or not odds.is_finite()
                or not expected.is_finite()
                or not 0 <= probability <= 1
                or odds < 1
                or expected != probability * odds
                or _get(row, "booster") != "ensemble_2026.json"
                or _get(row, "booster_sha256") != activation["model_manifest_sha"]
            ):
                return False
        path = artifact_path(receipt["input_manifest"])
        manifest = _read(path)
        witness_path = artifact_path(path.parent / "completion-witness.json")
        witness = _read(witness_path)
        if (
            _sha(path) != receipt["input_manifest_file_sha"]
            or _sha(witness_path) != receipt["completion_witness_sha"]
            or manifest.get("input_seal_sha") != receipt["input_seal_sha"]
            or manifest.get("input_seal_sha") != digest(_body(manifest, "input_seal_sha"))
            or manifest.get("status") != "SEALED_ORIGINAL_INPUT"
            or manifest.get("day") != day.isoformat()
            or manifest.get("operational_registration_sha")
            != activation["runtime_registration_sha"]
            or witness.get("input_manifest_file_sha") != _sha(path)
            or witness.get("input_seal_sha") != receipt["input_seal_sha"]
            or witness.get("operational_registration_sha") != activation["runtime_registration_sha"]
        ):
            return False
        cutoff = dt.datetime.combine(day, dt.time(9), JST).astimezone(dt.UTC)
        if not (
            _aware(manifest["observed_base_at"])
            <= _aware(manifest["input_artifacts_durable_at"])
            <= _aware(witness["input_manifest_durable_at"])
            <= min(cutoff, computed)
        ):
            return False
        for name in (
            "base",
            "core_freeze",
            "strict_seal",
            "index_authorizations",
            "capture",
            "decode",
        ):
            if _sha(artifact_path(manifest[name + "_path"])) != manifest[name + "_file_sha"]:
                return False
        reference = manifest["identity_bridges"][race_id]
        bridge_path = artifact_path(reference["path"])
        bridge = _read(bridge_path)
        sealed_field = sorted(
            bridge["model_field"], key=lambda r: (r["horse_id"], r["horse_number"])
        )
        if (
            _sha(bridge_path) != reference["file_sha"]
            or bridge.get("bridge_sha") != reference["bridge_sha"]
            or sealed_field != field_keys(rows)
        ):
            return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError):
        return False
