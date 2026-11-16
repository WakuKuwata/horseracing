#!/usr/bin/env bash
# 180 自動取得の wrapper(specs/180-source-autopilot/contracts/cli.md)。jrdb_ops.sh と同型。
#
#   scripts/autopilot.sh tick [--record]                     1 回判断して実行し、記録して終わる(launchd が 10 分ごとに呼ぶ)
#   scripts/autopilot.sh status [--date YYYY-MM-DD] [--json]  日付×段の判定表(DB から計算・書込みなし)
#   scripts/autopilot.sh render-plist --out PATH             launchd の plist を書き出すだけ(読み込まない)
#
# 停止スイッチ・記録だけのモードは config/source-operations.json の autopilot_* (tick ごとに読む・再起動不要)。
# 認証情報はここでは読まない(JRDB の取得は scripts/jrdb_ops.sh が config/.env.jrdb を読む)。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DATABASE_URL="${DATABASE_URL:-postgresql+psycopg://aiuma:aiuma@localhost:15432/horseracing}"
cd "$ROOT"
exec "$ROOT/ops/.venv/bin/python" -m horseracing_ops.autopilot "$@"
