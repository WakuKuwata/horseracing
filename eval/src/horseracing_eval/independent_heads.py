"""Stdlib-only activation/cache contract for accuracy-adopted independent place heads.

The API reads immutable model identities and a latest-only per-race cache. No model inference,
legacy probability fallback or probability normalization is permitted in this module.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


def repository_root() -> Path:
    root = Path(__file__).resolve().parents[3]
    marker = root / ".git"
    if marker.is_file():
        value = marker.read_text().strip()
        if value.startswith("gitdir:"):
            gitdir = Path(value.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = root / gitdir
            common = gitdir / "commondir"
            if common.is_file():
                common_dir = (gitdir / common.read_text().strip()).resolve()
                if common_dir.name == ".git":
                    return common_dir.parent
    return root


ROOT = repository_root()
DEFAULT_MANIFEST = ROOT / "config/market-place-heads.json"
DEFAULT_CACHE = ROOT / "artifacts/market-place-heads/current"
RACE_ID = re.compile(r"^[0-9]{12}$")
HEADS = ("top2", "top3")


def manifest_path() -> Path:
    return Path(os.environ.get("MARKET_PLACE_HEADS_MANIFEST", str(DEFAULT_MANIFEST)))


def cache_root() -> Path:
    return Path(os.environ.get("MARKET_PLACE_HEADS_CACHE_DIR", str(DEFAULT_CACHE)))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def artifact_path(value: str) -> Path:
    path = Path(value)
    result = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    if not result.is_relative_to((ROOT / "artifacts").resolve()):
        raise ValueError("head artifact must live under canonical artifacts")
    return result


def load_activation(path: Path | None = None) -> tuple[dict, str]:
    source = path or manifest_path()
    content = source.read_bytes()
    activation = json.loads(content)
    if (
        not isinstance(activation, dict)
        or activation.get("schema_version") != 1
        or activation.get("enabled") is not True
        or activation.get("basis") != "accuracy_display"
        or activation.get("roi_validation") != "not_confirmed"
        or not isinstance(activation.get("version"), str)
        or not isinstance(activation.get("winner_model_version"), str)
        or not isinstance(activation.get("features"), list)
        or len(activation["features"]) != 77
        or len(set(activation["features"])) != 77
    ):
        raise ValueError("invalid independent-head activation")
    if digest(activation["features"]) != activation.get("feature_schema_sha256"):
        raise ValueError("independent-head feature identity differs")
    years = activation.get("years")
    if not isinstance(years, dict) or not years:
        raise ValueError("missing independent-head years")
    for year, heads in years.items():
        if not str(year).isdigit() or not isinstance(heads, dict) or set(heads) != set(HEADS):
            raise ValueError("invalid independent-head year/heads")
        cutoff = dt.date(int(year), 1, 1)
        for head, spec in heads.items():
            if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("version"), str)
                or spec.get("head") != head
            ):
                raise ValueError("invalid head identity")
            members = spec.get("members", [])
            if (
                not isinstance(members, list)
                or len(members) != 3
                or not all(isinstance(member, dict) for member in members)
                or [m.get("seed") for m in members] != [1, 2, 3]
            ):
                raise ValueError("independent heads require exactly seeds 1/2/3")
            for member in members:
                if dt.date.fromisoformat(member["training_cutoff"]) >= cutoff:
                    raise ValueError("future independent-head training cutoff")
                for name in ("model", "feature_spec"):
                    artifact_path(member[name])
                    checksum = member[name + "_sha256"]
                    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                        raise ValueError("invalid model/spec checksum")
    return activation, hashlib.sha256(content).hexdigest()


def _number(value: Any) -> str:
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid stored number") from exc
    if not number.is_finite():
        raise ValueError("nonfinite stored number")
    return format(number.normalize(), "f")


def _iso(value: Any) -> str:
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            raise ValueError("naive stored time")
        return value.astimezone(dt.UTC).isoformat()
    if isinstance(value, str):
        return _iso(dt.datetime.fromisoformat(value))
    raise ValueError("invalid stored time")


def _get(row: Any, key: str) -> Any:
    return row[key] if isinstance(row, dict) else getattr(row, key)


def binding(rows: list[Any]) -> dict:
    if not rows:
        raise ValueError("empty winner rows")
    races = {str(_get(row, "race_id")) for row in rows}
    versions = {str(_get(row, "model_version")) for row in rows}
    runs = {str(_get(row, "run_id")) for row in rows}
    times = {_iso(_get(row, "computed_at")) for row in rows}
    if any(len(values) != 1 for values in (races, versions, runs, times)):
        raise ValueError("winner lineage is not race-atomic")
    race_id = next(iter(races))
    if not RACE_ID.fullmatch(race_id):
        raise ValueError("invalid race ID")
    identities = []
    for row in rows:
        identities.append(
            {
                "horse_id": str(_get(row, "horse_id")),
                "horse_number": _get(row, "horse_number"),
                "win_prob": _number(_get(row, "win_prob")),
                "odds_used": _number(_get(row, "odds_used")),
                "booster": str(_get(row, "booster")),
                "booster_sha256": str(_get(row, "booster_sha256")),
            }
        )
    identities.sort(key=lambda row: row["horse_id"])
    if len({row["horse_id"] for row in identities}) != len(rows):
        raise ValueError("duplicate stored horse")
    body = {
        "race_id": race_id,
        "winner_model_version": next(iter(versions)),
        "win_run_id": next(iter(runs)),
        "win_computed_at": next(iter(times)),
        "rows": identities,
    }
    return {**body, "win_binding_sha256": digest(body)}


def unavailable(reason: str, *, version: str | None = None, checksum: str | None = None) -> dict:
    return {
        "info": {
            "status": "unavailable",
            "model_version": version,
            "reason": reason,
            "computed_at": None,
            "activation_sha256": checksum,
            "basis": "accuracy_display",
            "roi_validation": "not_confirmed",
        },
        "horses": {},
    }


def validate_record(
    record: dict, activation: dict, checksum: str, rows: list[Any], race_date: dt.date
) -> dict:
    version = activation["version"]
    expected = binding(rows)
    if expected["winner_model_version"] != activation["winner_model_version"]:
        return unavailable("model_mismatch", version=version, checksum=checksum)
    if str(race_date.year) not in activation["years"]:
        return unavailable("unsupported_year", version=version, checksum=checksum)
    if (
        record.get("schema_version") != 1
        or record.get("activation_sha256") != checksum
        or record.get("model_version") != version
    ):
        return unavailable("activation_mismatch", version=version, checksum=checksum)
    for key in ("race_id", "winner_model_version", "win_run_id", "win_binding_sha256"):
        if record.get(key) != expected[key]:
            return unavailable("stale_prediction", version=version, checksum=checksum)
    if record.get("race_date") != race_date.isoformat():
        return unavailable("date_mismatch", version=version, checksum=checksum)
    if record.get("feature_basis") != "same_compute_features":
        return unavailable("original_features_unavailable", version=version, checksum=checksum)
    if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("feature_sha256", ""))):
        return unavailable("invalid_feature_identity", version=version, checksum=checksum)
    values = record.get("horses")
    if not isinstance(values, list) or len(values) != len(rows):
        return unavailable("field_mismatch", version=version, checksum=checksum)
    by_id = {str(row["horse_id"]): row for row in values}
    if len(by_id) != len(values) or set(by_id) != {str(_get(row, "horse_id")) for row in rows}:
        return unavailable("field_mismatch", version=version, checksum=checksum)
    horses = {}
    blocked = 0
    for row in rows:
        hid = str(_get(row, "horse_id"))
        value = by_id[hid]
        p2, p3, win = value.get("top2_prob"), value.get("top3_prob"), float(_get(row, "win_prob"))
        valid = (
            value.get("horse_number") == _get(row, "horse_number")
            and isinstance(p2, (int, float))
            and not isinstance(p2, bool)
            and isinstance(p3, (int, float))
            and not isinstance(p3, bool)
            and math.isfinite(p2)
            and math.isfinite(p3)
            and 0 <= win <= p2 <= p3 <= 1
        )
        reason = None if valid else "inconsistent_probabilities"
        blocked += int(not valid)
        horses[hid] = {
            "top2_prob": float(p2) if valid else None,
            "top3_prob": float(p3) if valid else None,
            "heads_reason": reason,
        }
    computed_at = _iso(record["computed_at"])
    return {
        "info": {
            "status": "partial" if blocked else "available",
            "model_version": version,
            "reason": "inconsistent_probabilities" if blocked else None,
            "computed_at": computed_at,
            "activation_sha256": checksum,
            "basis": "accuracy_display",
            "roi_validation": "not_confirmed",
        },
        "horses": horses,
    }


def read_record(
    race_id: str,
    rows: list[Any],
    race_date: dt.date | None,
    *,
    activation_file: Path | None = None,
    cache: Path | None = None,
) -> dict:
    if not race_date:
        return unavailable("date_unavailable")
    try:
        activation, checksum = load_activation(activation_file)
    except FileNotFoundError:
        return unavailable("not_configured")
    except (OSError, ValueError, KeyError, TypeError):
        return unavailable("invalid_activation")
    if not RACE_ID.fullmatch(race_id):
        return unavailable("invalid_race_id")
    try:
        record = json.loads(((cache or cache_root()) / f"{race_id}.json").read_bytes())
    except FileNotFoundError:
        return unavailable("not_computed", version=activation["version"], checksum=checksum)
    except (OSError, ValueError, TypeError):
        return unavailable("invalid_cache", version=activation["version"], checksum=checksum)
    try:
        return validate_record(record, activation, checksum, rows, race_date)
    except (ValueError, KeyError, TypeError, AttributeError):
        return unavailable("invalid_cache", version=activation["version"], checksum=checksum)


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".heads-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
