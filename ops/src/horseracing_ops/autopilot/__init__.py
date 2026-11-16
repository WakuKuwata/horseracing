"""Feature 180: the source autopilot — a launchd-started, state-converging judge that runs the
existing JRDB / JRA official procedures and the ops race refresh when (and only when) a stage is
due and not yet applied (specs/180-source-autopilot). One tick judges once and exits; nothing here
is resident, nothing writes the DB except through the existing CLIs and ``enqueue_race``."""

from __future__ import annotations

import datetime
from pathlib import Path

JST = datetime.timezone(datetime.timedelta(hours=9))
REPO_ROOT = Path(__file__).resolve().parents[4]
STATE_DIR = REPO_ROOT / "artifacts" / "autopilot"
POLICY_PATH = REPO_ROOT / "config" / "source-operations.json"
JRDB_ENV_PATH = REPO_ROOT / "config" / ".env.jrdb"
JRDB_ARTIFACTS = REPO_ROOT / "artifacts" / "jrdb"
WRAPPERS = {
    "jrdb_ops.sh": REPO_ROOT / "scripts" / "jrdb_ops.sh",
    "jra_ops.sh": REPO_ROOT / "scripts" / "jra_ops.sh",
}
STAGES = (
    "entries",
    "race_refresh",
    "official_results",
    "payouts",
    "sokuho",
    "formal",
    "masters",
)
