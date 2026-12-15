#!/usr/bin/env bash
# JRDB/JRA-only manual operations. No profile/DSN fallback and no implicit --send.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec "$ROOT/live/.venv/bin/python" -m scripts.source_exclusive180.manual "$@"
