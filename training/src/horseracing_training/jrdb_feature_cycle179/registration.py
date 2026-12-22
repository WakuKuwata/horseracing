"""Frozen experiment definitions and verifiable append-only lifecycle."""

from __future__ import annotations

import copy
import datetime as dt
import fcntl

from .records import ContractError, ExperimentState, aware_utc, identity_sha, require_sha

DEFAULT_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "max_bin": 255,
    "num_threads": 1,
    "deterministic": True,
    "force_row_wise": True,
    "num_boost_round": 300,
}
DEFAULT_LIMITS = {
    "max_successful_fits": 552,
    "max_attempts": 564,
    "max_smoke_fits": 12,
    "max_workers": 2,
    "threads_per_worker": 1,
    "max_rss_gib": 16,
    "max_worker_seconds": 43200,
}
GROUP_ORDER = ("T1", "T2", "M1", "M2", "E1")
_FIELDS = {
    "schema_version",
    "mode",
    "years",
    "ready_groups",
    "feature_groups",
    "params",
    "limits",
    "dataset_manifest_sha",
    "dataset_path",
    "code_hashes",
    "runtime",
    "created_at",
    "read_exposure",
    "seeds_screen",
    "seeds_full",
    "through",
    "train_from",
    "baseline_version",
    "metadata",
    "registration_sha",
    "batch_id",
    "status",
    "candidate",
    "horizon",
    "source_manifest_sha",
}


def _no_secrets(value):
    if isinstance(value, dict):
        for key, sub in value.items():
            if any(
                token in key.lower()
                for token in ("password", "credential", "database_url", "authorization")
            ):
                raise ContractError("secret-bearing experiment field refused")
            _no_secrets(sub)
    elif isinstance(value, list):
        for sub in value:
            _no_secrets(sub)


def validate_registration(reg: dict) -> dict:
    if not isinstance(reg, dict) or set(reg) - _FIELDS:
        raise ContractError("unknown registration field")
    _no_secrets(reg)
    required = {
        "schema_version",
        "mode",
        "years",
        "ready_groups",
        "feature_groups",
        "params",
        "limits",
        "dataset_manifest_sha",
        "dataset_path",
        "code_hashes",
        "runtime",
        "created_at",
        "read_exposure",
        "seeds_screen",
        "seeds_full",
    }
    if required - set(reg):
        raise ContractError("incomplete experiment registration")
    if reg["schema_version"] != "179-v1" or reg["mode"] not in {
        "historical_revised",
        "point_in_time",
    }:
        raise ContractError("unsupported registration version/mode")
    years = reg["years"]
    if (
        not isinstance(years, list)
        or not years
        or years != sorted(set(years))
        or any(type(y) is not int or not 2019 <= y <= 2026 for y in years)
    ):
        raise ContractError("invalid common evaluation years")
    if reg.get("train_from", 2007) != 2007 or reg.get("through", "2026-11-08") > "2026-11-08":
        raise ContractError("training/evaluation date boundary changed")
    groups = reg["ready_groups"]
    if not groups or len(set(groups)) != len(groups) or not set(groups) <= set(GROUP_ORDER):
        raise ContractError("DATA_NOT_READY: invalid ready group set")
    if reg["seeds_screen"] != [1, 2, 3] or reg["seeds_full"] != list(range(1, 16)):
        raise ContractError("fixed seed contract changed")
    if reg["params"] != DEFAULT_PARAMS:
        raise ContractError("fixed learning parameters changed")
    if set(reg["limits"]) != set(DEFAULT_LIMITS):
        raise ContractError("incomplete budget")
    if any(
        type(v) not in (int, float) or v <= 0 or v > DEFAULT_LIMITS[k]
        for k, v in reg["limits"].items()
    ):
        raise ContractError("unsafe resource budget")
    require_sha(reg["dataset_manifest_sha"])
    if not reg["code_hashes"] or not reg["runtime"]:
        raise ContractError("runtime/source identity required")
    for sha in reg["code_hashes"].values():
        require_sha(sha)
    aware_utc(reg["created_at"])
    for group in groups:
        columns = reg["feature_groups"].get(group)
        if not isinstance(columns, list) or not columns or len(columns) != len(set(columns)):
            raise ContractError("explicit feature order required")
        if not all(isinstance(c, str) and c.startswith("jrdb179_") for c in columns):
            raise ContractError("feature allowlist required")
    return reg


def registration_identity(reg: dict) -> str:
    return identity_sha({k: v for k, v in reg.items() if k not in {"registration_sha", "batch_id"}})


def freeze_registration(payload: dict, store, relative_path) -> dict:
    frozen = copy.deepcopy(payload)
    validate_registration(frozen)
    digest = registration_identity(frozen)
    if frozen.get("registration_sha", digest) != digest:
        raise ContractError("registration sha mismatch")
    frozen["registration_sha"] = digest
    frozen["batch_id"] = digest[:24]
    store.write_json(relative_path, frozen)
    return frozen


def load_registration(store, path) -> dict:
    reg = store.read_json(path)
    validate_registration(reg)
    if reg.get("registration_sha") != registration_identity(reg):
        raise ContractError("frozen registration identity mismatch")
    return reg


_TRANSITIONS = {
    None: {"REGISTERED", "DATA_NOT_READY", "INCOMPARABLE"},
    "REGISTERED": {"RUNNING", "DATA_NOT_READY", "INCOMPARABLE", "FAILED"},
    "RUNNING": {"RUNNING", "CONFIRM", "SCREEN_STOP", "FAILED", "REJECT", "SHADOW"},
    "CONFIRM": {"RUNNING", "SHADOW", "REJECT", "FAILED"},
    "FAILED": {"RUNNING"},
    "SHADOW": {"SHADOW", "FAILED"},
    "DATA_NOT_READY": set(),
    "INCOMPARABLE": set(),
    "SCREEN_STOP": set(),
    "REJECT": set(),
}


class ExperimentLedger:
    def __init__(self, store, batch_dir):
        self.store = store
        self.directory = store.path(batch_dir) / "events"
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def events(self) -> list[dict]:
        out = []
        previous = None
        for number, path in enumerate(sorted(self.directory.glob("*.json")), 1):
            event = self.store.read_json(path)
            digest = event.get("event_sha")
            body = {k: v for k, v in event.items() if k != "event_sha"}
            if (
                event.get("seq") != number
                or event.get("previous_event_sha") != previous
                or digest != identity_sha(body)
            ):
                raise ContractError("broken event chain")
            out.append(event)
            previous = digest
        return out

    @property
    def state(self):
        events = self.events()
        return events[-1]["to"] if events else None

    def append(self, state, reason, payload=None, *, at=None):
        target = ExperimentState(state).value
        with (self.directory / ".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prior = self.events()
            current = prior[-1]["to"] if prior else None
            if target not in _TRANSITIONS[current] or current == "FAILED" and reason != "RESUME":
                raise ContractError("illegal experiment state transition")
            event = {
                "seq": len(prior) + 1,
                "previous_event_sha": prior[-1]["event_sha"] if prior else None,
                "time": aware_utc(at or dt.datetime.now(dt.UTC)),
                "from": current,
                "to": target,
                "reason": str(reason),
                "payload": payload or {},
            }
            _no_secrets(event)
            event["event_sha"] = identity_sha(event)
            self.store.write_json(
                self.directory / f"{event['seq']:06d}-{event['event_sha'][:12]}.json", event
            )
            return event
