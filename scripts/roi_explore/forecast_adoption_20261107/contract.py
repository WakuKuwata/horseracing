"""Immutable registration, durable files and native model loading; no result reads."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(os.getenv("HORSERACING_FORECAST_WORKSPACE", str(SOURCE_ROOT))).resolve()
STUDY = ROOT / "artifacts/forecast-adoption-20261107"
REGISTRATION = STUDY / "registration.json"
for _name in ("db", "eval", "features", "training", "probability", "serving"):
    sys.path.insert(0, str(SOURCE_ROOT / _name / "src"))
sys.path.insert(0, str(SOURCE_ROOT / "scripts"))
KIND = "forecast_fixed_ensemble_prospective_v1"
JST = dt.timezone(dt.timedelta(hours=9))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _json(value):
    if isinstance(value, (dt.datetime, dt.date, Path)):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def publish(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
            default=_json,
        )
        + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if path.read_bytes() != data:
        raise ValueError("durable_json_readback_failed")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def publish_frame(path, frame):
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        frame.to_parquet(stream, index=False)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    digest = sha(path)
    reread = pd.read_parquet(path)
    if (
        len(reread) != len(frame)
        or list(reread.columns) != list(frame.columns)
        or sha(path) != digest
    ):
        raise ValueError("durable_parquet_readback_failed")
    return {
        "sha256": digest,
        "rows": len(frame),
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def resolve(path):
    value = Path(path)
    value = value if value.is_absolute() else ROOT / value
    if value.is_symlink() or not value.resolve().is_relative_to(ROOT):
        raise ValueError("registration_path_outside_workspace_or_symlink")
    return value.resolve()


def runtime_versions():
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "pandas",
            "lightgbm",
            "scipy",
            "pyarrow",
            "sqlalchemy",
            "psycopg",
            "scikit-learn",
            "joblib",
        )
    }
    return {
        "python": platform.python_version(),
        "packages": versions,
        "python_executable_sha256": sha(sys.executable),
    }


def assert_runtime(reg):
    if reg["workspace_root"] != str(ROOT):
        raise ValueError("registered_workspace_changed")
    if SOURCE_ROOT.resolve() != resolve(reg["frozen_source_root"]):
        raise ValueError("frozen_runtime_required")
    if runtime_versions() != reg["runtime_versions"]:
        raise ValueError("frozen_runtime_versions_changed")
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if name.startswith("horseracing_") and filename:
            if not Path(filename).resolve().is_relative_to(SOURCE_ROOT):
                raise ValueError("nonfrozen_package_imported:" + name)
            relative = str(Path(filename).resolve().relative_to(ROOT))
            if relative not in reg["source_and_artifact_sha256"]:
                raise ValueError("unregistered_package_imported:" + name)


def load_registration(path=REGISTRATION):
    path = Path(path).resolve()
    reg = read_json(path)
    if reg.get("kind") != KIND or reg.get("schema_version") != 1:
        raise ValueError("wrong_registration_kind")
    assert_runtime(reg)
    start, end = (dt.date.fromisoformat(reg["window"][k]) for k in ("from", "to"))
    frozen = dt.datetime.fromisoformat(reg["frozen_at"])
    if frozen.tzinfo is None or not frozen.astimezone(JST).date() < start <= end:
        raise ValueError("invalid_future_registration_dates")
    if dt.date.fromisoformat(reg["selection_used_through"]) >= start:
        raise ValueError("selection_overlaps_confirmation")
    if reg["bootstrap"] != {
        "b": 4000,
        "alpha": 0.0125,
        "seed": 20261108,
        "unit": "race_day",
    }:
        raise ValueError("confirmation_bootstrap_changed")
    if reg["deployment"]["kind"] != "fixed_all_seed_mixture" or reg["deployment"][
        "seeds"
    ] != [42, 43, 44]:
        raise ValueError("ensemble_deployment_changed")
    if "selected_seed" in reg["deployment"] or reg["window"]["min_eval_days"] != 24:
        raise ValueError("invalid_single_seed_or_min_days")
    bindings = reg["source_and_artifact_sha256"]
    if not bindings:
        raise ValueError("empty_bindings")
    for name, expected in bindings.items():
        if sha(resolve(name)) != expected:
            raise ValueError("frozen_dependency_changed:" + name)
    # Verify the shared annual ledger on every run.
    from small_gain_budget import _hash, _read_ledger

    reservation = reg["reservation"]
    ledger = _read_ledger(resolve(reservation["ledger"]), reservation["policy_sha256"])
    matches = [
        entry
        for entry in ledger["reservations"]
        if entry["registration_sha256"] == reservation["manifest_sha256"]
    ]
    if len(matches) != 1 or matches[0]["manifest"] != reg["reservation_manifest"]:
        raise ValueError("shared_reservation_missing_or_changed")
    if matches[0]["year"] != start.year or matches[0]["slot"] != reservation["slot"]:
        raise ValueError("shared_reservation_slot_changed")
    if _hash(reg["reservation_manifest"]) != reservation["manifest_sha256"]:
        raise ValueError("reservation_manifest_changed")
    payload = {
        key: value
        for key, value in reg.items()
        if key not in ("reservation_manifest", "reservation")
    }
    if _hash(payload) != reg["reservation_manifest"]["protocol_payload_sha256"]:
        raise ValueError("registered_configuration_changed")
    return reg


def load_models(reg):
    from horseracing_serving.mixture_serving import load_mixture_serving_model

    loaded = {}
    for arm, details in reg["arms"].items():
        directory = resolve(details["package_dir"])
        if sha(directory / "bundle.json") != details["bundle_sha256"]:
            raise ValueError("frozen_bundle_changed")
        loaded[arm] = load_mixture_serving_model(
            details["model_version"], directory, read_json(directory / "metadata.json")
        )
        if loaded[arm].coefficient_grace_years != 1:
            raise ValueError("coefficient_grace_changed")
    if (
        len(loaded["control"].bundle.members) != 6
        or len(loaded["candidate"].bundle.members) != 12
    ):
        raise ValueError("wrong_member_counts")
    return loaded


def stages(reg):
    from horseracing_eval.stage_discount import StageDiscount

    document = read_json(resolve(reg["stage"]["path"]))
    if sha(resolve(reg["stage"]["path"])) != reg["stage"]["sha256"]:
        raise ValueError("frozen_stage_changed")
    values = {}
    for regime in ("preweight", "full"):
        record = document["regimes"][regime]
        l2, l3 = float(record["lambda2"]), float(record["lambda3"])
        if not math.isfinite(l2) or not math.isfinite(l3) or l2 <= 0 or l3 <= 0:
            raise ValueError("invalid_fixed_stage")
        values[regime] = StageDiscount(
            l2,
            l3,
            int(record.get("n_races_l2", record.get("n_stage2", 0))),
            int(record.get("n_races_l3", record.get("n_stage3", 0))),
            False,
        )
    return values
