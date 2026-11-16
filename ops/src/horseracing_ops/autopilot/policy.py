"""The autopilot's switches from ``config/source-operations.json`` (research D12), read every tick.

Absent keys mean "stopped": ``autopilot_enabled`` false, ``autopilot_mode`` record, every stage
off. ``collection_paused: true`` stops the autopilot as a whole too. The 172 wrapper validates the
same keys at service start; this reader refuses a malformed document the same way (a typed
:class:`PolicyUnreadable`) so a typo never reads as "on"."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import JRDB_ENV_PATH, POLICY_PATH, STAGES

MODES = ("record", "live")


class PolicyUnreadable(Exception):
    pass


@dataclass(frozen=True)
class AutopilotPolicy:
    enabled: bool
    mode: str
    stages: dict[str, bool]
    collection_paused: bool
    netkeiba_enabled: bool

    @property
    def active(self) -> bool:
        return self.enabled and not self.collection_paused

    def stage_on(self, stage: str) -> bool:
        return self.active and bool(self.stages.get(stage, False))


def load_policy(path: Path = POLICY_PATH) -> AutopilotPolicy:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyUnreadable(f"policy unreadable: {path.name}: {type(exc).__name__}") from None
    if not isinstance(doc, dict):
        raise PolicyUnreadable("policy is not an object")
    enabled = doc.get("autopilot_enabled", False)
    mode = doc.get("autopilot_mode", "record")
    stages = doc.get("autopilot_stages", {s: False for s in STAGES})
    paused = doc.get("collection_paused", False)
    netkeiba = doc.get("netkeiba_enabled", True)
    if not isinstance(enabled, bool) or not isinstance(paused, bool):
        raise PolicyUnreadable("autopilot_enabled / collection_paused must be booleans")
    if not isinstance(netkeiba, bool):
        raise PolicyUnreadable("netkeiba_enabled must be a boolean")
    if mode not in MODES:
        raise PolicyUnreadable("autopilot_mode must be record or live")
    if (
        not isinstance(stages, dict)
        or set(stages) != set(STAGES)
        or not all(isinstance(v, bool) for v in stages.values())
    ):
        raise PolicyUnreadable("autopilot_stages must name the seven stages with booleans")
    return AutopilotPolicy(
        enabled=enabled,
        mode=mode,
        stages=dict(stages),
        collection_paused=paused,
        netkeiba_enabled=netkeiba,
    )


def config_fingerprint(paths: tuple[Path, ...] = (POLICY_PATH, JRDB_ENV_PATH)) -> list[list]:
    """``[[basename, mtime_ns|None], …]`` — which files and which version, never their content
    (research D11: a refused stage is retried only once the configuration changed)."""

    out = []
    for p in paths:
        try:
            out.append([p.name, p.stat().st_mtime_ns])
        except OSError:
            out.append([p.name, None])
    return out


__all__ = ["AutopilotPolicy", "MODES", "PolicyUnreadable", "config_fingerprint", "load_policy"]
