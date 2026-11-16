"""``python -m horseracing_ops.autopilot tick | status | render-plist`` (contracts/cli.md).

Exit codes: 0 = judged (stages may be stopped), 2 = the policy or the DB could not be read, or a
test-mode argument would touch production."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from . import REPO_ROOT, STATE_DIR
from .actions import FixtureExecutor, SubprocessExecutor
from .tick import TickDeps, run_tick

PLIST_TEMPLATE = REPO_ROOT / "ops" / "launchd" / "jp.horseracing.source-autopilot.plist.template"
DEFAULT_URL = "postgresql+psycopg://aiuma:aiuma@localhost:15432/horseracing"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="horseracing_ops.autopilot")
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("tick", help="1 回判断して実行し、記録して終わる")
    t.add_argument("--record", action="store_true", help="記録だけのモード(要求 0・DB 書込み 0)")
    t.add_argument("--now", default=None, help="試験専用: 時刻を固定(ISO 8601)")
    t.add_argument("--database-url", default=None, help="試験専用: 試験用 DB(本番と同じなら拒否)")
    t.add_argument("--commands-dir", default=None, help="試験専用: 偽の wrapper を置いた場所")
    t.add_argument("--state-dir", default=None, help="試験専用: 状態ファイルの置き場所")
    s = sub.add_parser("status", help="日付×段の判定表(DB から計算・書込みなし)")
    s.add_argument("--date", default=None, help="この日だけ(YYYY-MM-DD)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--database-url", default=None)
    r = sub.add_parser("render-plist", help="launchd の plist を書き出すだけ(読み込まない)")
    r.add_argument("--out", required=True)
    return p


def production_url() -> str:
    return os.environ.get("DATABASE_URL") or DEFAULT_URL


def _child_env(url: str) -> dict[str, str]:
    env = dict(os.environ)
    env["DATABASE_URL"] = url
    return env


def _install_signal_handlers() -> None:
    import signal

    from .actions import kill_current

    def handler(signum, _frame):
        kill_current()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def cmd_tick(args) -> int:
    _install_signal_handlers()
    prod = production_url()
    if args.now or args.database_url or args.commands_dir or args.state_dir:
        # test mode: all four, never production, never the real wrappers
        if not (args.now and args.database_url and args.commands_dir and args.state_dir):
            print("test mode needs --now --database-url --commands-dir --state-dir",
                  file=sys.stderr)
            return 2
        if args.database_url == prod:
            print("refused: --database-url is the production database", file=sys.stderr)
            return 2
        now = datetime.datetime.fromisoformat(args.now)
        deps = TickDeps(
            database_url=args.database_url,
            state_dir=Path(args.state_dir),
            executor=FixtureExecutor(commands_dir=Path(args.commands_dir),
                                     env=_child_env(args.database_url)),
            sender=lambda m: None,
            clock=lambda: now,
        )
    else:
        deps = TickDeps(database_url=prod, executor=SubprocessExecutor(env=_child_env(prod)))
    result = run_tick(deps, record=args.record)
    print(json.dumps({k: result.record.get(k) for k in
                      ("tick_id", "mode", "enabled", "error", "skipped", "duration_s")},
                     ensure_ascii=False))
    return result.exit_code


def cmd_status(args) -> int:
    url = args.database_url or production_url()
    deps = TickDeps(database_url=url, executor=None, sender=lambda m: None, write_state=False)
    result = run_tick(deps, record=True)
    if result.exit_code:
        print(json.dumps(result.record, ensure_ascii=False))
        return result.exit_code
    from .state import StateFile

    state = StateFile(STATE_DIR / "state.json").load()
    views = [v.view() for v in result.verdicts]
    if args.date:
        views = [v for v in views if v["date"] == args.date]
    if args.json:
        print(json.dumps({"days": result.record["days"], "verdicts": views,
                          "notified": state["notified"], "attempts": state["attempts"],
                          "outages": state["outages"]}, ensure_ascii=False, indent=1))
        return 0
    for d, view in sorted(result.record["days"].items()):
        if args.date and d != args.date:
            continue
        print(f"{d}  {view['kind']}  expected={view['expected']} ({view['expected_source']})"
              + (f"  [{view['reason']}]" if view["reason"] else ""))
    for v in views:
        line = f"  {v['date']} {v['stage']:<16} {v['state']:<8} {v.get('reason') or ''}"
        if v.get("race_id"):
            line += f" {v['race_id']}"
        if v.get("todo"):
            line += f"  → {v['todo']}"
        print(line)
    return 0


def render_plist(out: Path) -> Path:
    text = PLIST_TEMPLATE.read_text(encoding="utf-8").replace("@REPO@", str(REPO_ROOT))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "tick":
        return cmd_tick(args)
    if args.command == "status":
        return cmd_status(args)
    if args.command == "render-plist":
        print(render_plist(Path(args.out).expanduser()))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
