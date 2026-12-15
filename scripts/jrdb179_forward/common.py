"""Private create-once receipts and explicit source identities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/jrdb-feature-cycle179"
PREPARATION = ART / "operations/forward-preparation-20261115"


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, value):
    return ArtifactStore(ART, owner_root=ROOT).write_json(Path(path), value)
