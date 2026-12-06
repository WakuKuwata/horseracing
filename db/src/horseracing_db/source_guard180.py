"""CLI-only source boundary. Standard library only; no database or ML operations."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

VERSION = "jrdb-jra-native180-v1"
ROOT = Path(__file__).resolve().parents[3]
POLICY_ENV = "HORSERACING_SOURCE_POLICY_PATH"


class SourceRouteRefused(ValueError):
    pass


def _require(condition, reason):
    if not condition:
        raise SourceRouteRefused(reason)


def _read_mode(path, binding):
    path = Path(path).absolute()
    _require(
        path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
        "SOURCE_POLICY_UNAVAILABLE",
    )
    _require(path.stat().st_size <= 64_000, "SOURCE_POLICY_INVALID")

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "SOURCE_POLICY_DUPLICATE_KEY")
            result[key] = value
        return result

    try:
        policy = json.loads(
            path.read_bytes(),
            object_pairs_hook=pairs,
            parse_constant=lambda _: _require(False, "SOURCE_POLICY_INVALID"),
        )
    except (OSError, ValueError):
        raise SourceRouteRefused("SOURCE_POLICY_INVALID") from None
    _require(isinstance(policy, dict), "SOURCE_POLICY_INVALID")
    keys = [name in policy for name in ("source_contract_version", "allowed_sources")]
    _require(keys[0] == keys[1], "SOURCE_CONTRACT_KEYS_INCOMPLETE")
    if not keys[0]:
        _require(binding is None, "SOURCE_CONTRACT_ENV_POLICY_DIFFERS")
        return False
    _require(
        policy["source_contract_version"] == VERSION
        and policy["allowed_sources"] == ["jrdb", "jra_official"],
        "SOURCE_CONTRACT_POLICY_DIFFERS",
    )
    _require(
        policy.get("netkeiba_enabled") is False
        and policy.get("jrdb_enabled") is True
        and policy.get("near_post_source") == "jra_official"
        and policy.get("shared_limiter_enabled") is True,
        "SOURCE_POLICY_NOT_EXCLUSIVE",
    )
    # JRA official floor 10 -> 5 s: user decision 2026-12-05 (spec 206 overrides 176).
    for key, minimum in (("jrdb_interval_seconds", 5), ("jra_official_interval_seconds", 5)):
        value = policy.get(key)
        _require(
            type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            "SOURCE_INTERVAL_INVALID",
        )
    _require(binding is None or binding == VERSION, "SOURCE_CONTRACT_ENV_DIFFERS")
    return True


def native_mode(*, explicit_policy=None, env=None):
    env = os.environ if env is None else env
    binding = env.get("HORSERACING_SOURCE_CONTRACT")
    path = Path(env.get(POLICY_ENV, ROOT / "config/source-operations.json"))
    native = _read_mode(path, binding)
    if explicit_policy is not None and Path(explicit_policy).absolute() != path.absolute():
        other = _read_mode(explicit_policy, binding)
        _require(not native or other, "SOURCE_POLICY_OVERRIDE_NOT_EXCLUSIVE")
        native = native or other
    return native


def _read_only_or_raw(layer, command, args, argv):
    if layer in {"scrape", "jrdb", "jra"}:
        return command in {
            "exotic-quote-coverage",
            "jra-fetch",
            "jra-audit",
            "jrdb-fetch",
            "jrdb-audit",
            "jrdb-parity",
            "jrdb-show-held",
        }
    if layer == "training":
        if command in {"verify-manifest", "coverage-audit", "accuracy-readout"}:
            return True
        if command == "chaos-bands":
            return getattr(args, "chaos_bands_command", None) in {
                "coverage",
                "diagnose",
                "prospective-report",
            }
        if command == "dispersion-pcal":
            return bool(getattr(args, "inspect_manifest", None))
        if command == "attention-checkpoints":
            return getattr(args, "dry_run", False) is True
    if layer == "live":
        return command in {"list-pending", "source-probe"}
    if layer == "training179":
        return command in {"inventory", "capture", "decode", "verify", "score"}
    if layer == "forward179":
        return command in {"verify-runtime", "forward-status"}
    if layer == "adopt179":
        return command == "status"
    if layer == "betting":
        return command in {
            "backtest",
            "exotic-backtest",
            "exotic-gate",
            "kelly-backtest",
            "kelly-calibration-compare",
            "exotic-divergence",
            "stage-discount-backtest-compare",
        }
    if layer == "features":
        return (
            command == "build-features" and not getattr(args, "out", None) and "--out" not in argv
        )
    return False


def cli_gate(layer, args=None, *, argv=None, env=None):
    """Return an exit status only on refusal; caller otherwise retains its exact old dispatch."""
    values = list(sys.argv[1:] if argv is None else argv)
    command = (
        getattr(args, "command", None) if args is not None else (values[0] if values else None)
    )
    if command is None or command in {"-h", "--help", "--version"}:
        return None
    explicit = getattr(args, "policy", None) if args is not None else None
    if explicit is None and "--policy" in values:
        index = values.index("--policy")
        if index + 1 < len(values):
            explicit = values[index + 1]
    reason = None
    try:
        if not native_mode(explicit_policy=explicit, env=env):
            return None
        if _read_only_or_raw(layer, command, args, values):
            return None
        reason = "LEGACY_ROUTE_NOT_SOURCE_EXCLUSIVE"
    except (SourceRouteRefused, OSError, TypeError, ValueError) as error:
        reason = str(error) if isinstance(error, SourceRouteRefused) else "SOURCE_POLICY_INVALID"
    result = {
        "status": "REFUSED",
        "reason": reason,
        "source_contract_version": VERSION,
        "replacement": (
            "scripts/source_exclusive_ops.sh or python -m scripts.source_exclusive180.service"
        ),
        "http_requests": 0,
        "database_writes": 0,
        "new_fits": 0,
        "exit_code": 2,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 2
