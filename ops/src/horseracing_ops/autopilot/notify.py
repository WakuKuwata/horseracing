"""Desktop notifications without repeats (research D13・FR-020).

Three kinds, each its own notice: the first ``stop`` when a (day, stage, reason) starts needing
the operator, one ``reminder`` 12 h later if it still does, and ``resume`` after an outage.
A key that stops needing attention is marked cleared; if it comes back it is a new first notice.
The text names the day, the stage, the reason code and what to do — never a URL, a credential or
a delivered file's content."""

from __future__ import annotations

import datetime
import subprocess
from collections.abc import Callable, Iterable

REMIND_AFTER = datetime.timedelta(hours=12)
TITLE = "競馬 自動取得"

STAGE_LABEL = {
    "entries": "前日の出馬表",
    "race_refresh": "当日の更新",
    "official_results": "公式の成績",
    "payouts": "払戻",
    "sokuho": "速報版",
    "formal": "正式版",
    "masters": "騎手・調教師マスタ",
}


def _key(v) -> str:
    return f"{v.day.isoformat()}/{v.stage}/{v.reason}"


def plan(verdicts: Iterable, ledger: dict, now: datetime.datetime) -> list[dict]:
    """Messages to send now; ``ledger`` (``state.json["notified"]``) is updated in place."""

    active: dict[str, list] = {}
    for v in verdicts:
        if v.notify:
            active.setdefault(_key(v), []).append(v)
    out: list[dict] = []
    for key, vs in sorted(active.items()):
        entry = ledger.get(key)
        first = vs[0]
        n = len(vs)
        body = f"{first.day:%m/%d} {STAGE_LABEL.get(first.stage, first.stage)}: {first.reason}"
        if n > 1:
            body += f"({n} レース)"
        if first.todo:
            body += f" — {first.todo}"
        if entry is None or entry.get("cleared_at"):
            ledger[key] = {"first_at": now.isoformat(), "reminded_at": None, "cleared_at": None}
            out.append({"key": key, "kind": "stop", "body": body})
        elif not entry.get("reminded_at") and now - datetime.datetime.fromisoformat(
            entry["first_at"]
        ) >= REMIND_AFTER:
            entry["reminded_at"] = now.isoformat()
            out.append({"key": key, "kind": "reminder", "body": "(督促)" + body})
    for key, entry in ledger.items():
        if key not in active and not entry.get("cleared_at"):
            entry["cleared_at"] = now.isoformat()
    return out


def resume_message(outage: dict) -> dict:
    missed = len(outage.get("races_missed") or [])
    body = (
        f"停止していた時間帯 {outage['from'][11:16]}〜{outage['to'][11:16]}"
        f"({outage['race_day']}・更新できなかったレース {missed})"
    )
    return {"key": f"{outage['race_day']}/outage/{outage['from']}", "kind": "resume", "body": body}


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def osascript_sender(msg: dict) -> None:
    script = f'display notification "{_escape(msg["body"])}" with title "{_escape(TITLE)}"'
    subprocess.run(["osascript", "-e", script], check=False, timeout=10,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def send_all(messages: list[dict], sender: Callable[[dict], None] = osascript_sender) -> None:
    for m in messages:
        try:
            sender(m)
        except Exception:  # noqa: BLE001 — a notification never fails the tick
            pass


__all__ = ["REMIND_AFTER", "STAGE_LABEL", "TITLE", "osascript_sender", "plan", "resume_message",
           "send_all"]
