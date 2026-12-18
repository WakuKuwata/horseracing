"""検証の台帳:過去のどの期間を、どの判断に、何回使ったかを記録し、次の判断の扱いを決める(2026-12-17)。

過去データで「提案→検証→判断」を回すとき、同じ期間を何度も使うと、合格が実際より出やすくなる
(選んだ期間で確かめる偏りと、比べる回数の多さ)。台帳はそれを数えて、判定に札を付ける。

台帳(`docs/validation-ledger/ledger.json`)の中身:
- entries:1 件 = 1 つの検証。系統(family)・面(surface)・役割(role)・期間・比べた数・手順の sha・結果。
  - role:selection(複数の候補から選んだ・結果を見て次を決めた)/ decision(採否や道を決めた本判定)/
    confirmation(決まった候補を別の期間で確かめた)/ diagnostic(採否に使わない読み取り)。
  - 遡って記入したもの(backfill)は approximate を立て、出典を書く。
- reservations:確認用に取り置いた期間。決まった候補の confirmation にだけ使い、使うたびに数える。

規則(README に同じ文):
1. 採否や道を決める検証は、点数を出す前に `register` で登録する(手順の sha・期間・役割・比べる数)。
2. 判定の札(`close` が付ける):
   - CLEAN:判定に使った期間の半期が、同じ系統・面で一度も selection に使われていない。
   - SEEN:既読の期間での判定。採用には、取り置いた期間での confirmation の合格が別に要る。
   - MARGINAL:合格だが、どれかの指標の 95% 区間の上端が点推定の 1/4 より 0 に近い。SEEN と同じく確認が要る。
3. 取り置いた期間は 1 回の判定・確認で使い切る(max_uses。同じ固定の手順で一緒に採点した束は 1 回)。使った後は普通の既読の期間として数える。

    live/.venv/bin/python -m scripts.validation_ledger check
    live/.venv/bin/python -m scripts.validation_ledger usage --family stable-flat [--surface dirt]
    live/.venv/bin/python -m scripts.validation_ledger status --family stable-flat --surface dirt --from 2019-01-01 --until 2021-01-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/validation-ledger/ledger.json"
SCHEMA = "validation-ledger-v1"
FAMILIES = {
    "stable-flat": ("turf", "dirt"),
    "stable-obstacle": ("obstacle",),
    "native-place-heads": ("flat",),
    "native-win": ("flat",),
    "roi": ("win", "place", "exotic", "flat"),
}
ROLES = ("selection", "decision", "confirmation", "diagnostic")
VERDICTS = ("IMPROVES", "NOT_CONFIRMED", "INCONCLUSIVE", "HARM", "ADOPTED", "NOT_ADOPTED", "RETAINED", "OTHER")
MARGINAL_SHARE = 0.25
ENTRY_KEYS = {
    "id", "recorded", "family", "surfaces", "role", "question", "periods", "comparisons", "protocol",
    "frozen_before_scoring", "result", "decision", "source", "approximate", "note",
}


class LedgerError(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise LedgerError(code)


def _day(value):
    try:
        day = dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        day = None
    require(day is not None and day.isoformat() == value, f"LEDGER_DATE: {value!r}")
    return day


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path=LEDGER):
    ledger = json.loads(Path(path).read_text())
    require("ledger_sha" in ledger, "LEDGER_SHA_MISSING")
    validate(ledger)
    return ledger


def write(ledger, path=LEDGER):
    body = {k: v for k, v in ledger.items() if k != "ledger_sha"}
    validate(body)
    Path(path).write_text(json.dumps({**body, "ledger_sha": digest(body)}, ensure_ascii=False, indent=1) + "\n")


def halves(period):
    """Half-years ("2024H1") touched by [from, until)."""
    start, end = _day(period["from"]), _day(period["until"])
    require(start < end, "LEDGER_PERIOD_EMPTY")
    out, year, half = [], start.year, 1 if start.month <= 6 else 2
    while True:
        first = dt.date(year, 1 if half == 1 else 7, 1)
        if first >= end:
            return out
        out.append(f"{year}H{half}")
        year, half = (year, 2) if half == 1 else (year + 1, 1)


def validate(ledger):
    require(ledger.get("schema") == SCHEMA, "LEDGER_SCHEMA")
    if "ledger_sha" in ledger:
        require(ledger["ledger_sha"] == digest({k: v for k, v in ledger.items() if k != "ledger_sha"}), "LEDGER_SHA")
    ids = set()
    for entry in ledger["entries"]:
        require(set(entry) == ENTRY_KEYS, f"LEDGER_ENTRY_KEYS: {entry.get('id')}")
        require(entry["id"] not in ids, f"LEDGER_DUPLICATE: {entry['id']}")
        ids.add(entry["id"])
        _day(entry["recorded"])
        require(entry["family"] in FAMILIES and entry["surfaces"]
                and set(entry["surfaces"]) <= set(FAMILIES[entry["family"]]), f"LEDGER_FAMILY: {entry['id']}")
        require(entry["role"] in ROLES, f"LEDGER_ROLE: {entry['id']}")
        require(entry["periods"] and all(set(p) <= {"from", "until", "races", "note"} for p in entry["periods"]),
                f"LEDGER_PERIODS: {entry['id']}")
        for period in entry["periods"]:
            halves(period)
        require(entry["comparisons"] is None or (type(entry["comparisons"]) is int and entry["comparisons"] >= 1),
                f"LEDGER_COMPARISONS: {entry['id']}")
        require(entry["approximate"] in (True, False), f"LEDGER_APPROXIMATE: {entry['id']}")
        result = entry["result"]
        if result is not None:
            require(result.get("verdict") in VERDICTS and result.get("label") in (None, "CLEAN", "SEEN", "MARGINAL", "SEEN+MARGINAL"),
                    f"LEDGER_RESULT: {entry['id']}")
    for item in ledger["reservations"]:
        require(set(item) == {"id", "family", "surfaces", "from", "until", "reserved_on", "max_uses", "reason"}
                and item["family"] in FAMILIES and set(item["surfaces"]) <= set(FAMILIES[item["family"]])
                and type(item["max_uses"]) is int and item["max_uses"] >= 1, f"LEDGER_RESERVATION: {item.get('id')}")
        halves(item)
        _day(item["reserved_on"])
    return True


def usage(ledger, family, surface=None, *, before=None):
    """{half: {role: [entry ids]}} for one family (and surface); `before`: only entries recorded earlier."""
    out = defaultdict(lambda: defaultdict(list))
    for entry in ledger["entries"]:
        if entry["family"] != family or (surface and surface not in entry["surfaces"]):
            continue
        if before is not None and entry["recorded"] >= before:
            continue
        for period in entry["periods"]:
            for half in halves(period):
                out[half][entry["role"]].append(entry["id"])
    return {h: dict(r) for h, r in sorted(out.items())}


def reservation_uses(ledger, item):
    """Uses of a reserved period: decision or confirmation entries on it (any overlap, same family and surface).

    Entries that share one frozen protocol (a bundle scored together) are one use; the use is named by the
    protocol sha, or by the entry id when there is no protocol.
    """
    wanted = set(halves(item))
    uses = []
    for e in ledger["entries"]:
        if (e["family"] == item["family"] and e["role"] in ("decision", "confirmation")
                and set(e["surfaces"]) & set(item["surfaces"]) and e["recorded"] >= item["reserved_on"]
                and any(wanted & set(halves(p)) for p in e["periods"])):
            key = e["protocol"] or e["id"]
            if key not in uses:
                uses.append(key)
    return uses


def status(ledger, family, surface, start, until):
    """Prior use of a period: selection/decision ids per half, and whether it is reserved."""
    wanted = halves({"from": start, "until": until})
    used = usage(ledger, family, surface)
    reserved = [
        {"id": r["id"], "uses": reservation_uses(ledger, r), "max_uses": r["max_uses"]}
        for r in ledger["reservations"]
        if r["family"] == family and surface in r["surfaces"] and set(wanted) & set(halves(r))
    ]
    return {"halves": {h: used.get(h, {}) for h in wanted}, "reserved": reserved,
            "clean": all(not used.get(h, {}).get("selection") for h in wanted)}


def label(ledger, entry, metrics):
    """The judgement label for a passing result: CLEAN / SEEN / MARGINAL / SEEN+MARGINAL.
    `metrics`: {name: [point, low, high]} for the primary comparison (negative is better)."""
    seen = False
    for surface in entry["surfaces"]:
        prior = usage(ledger, entry["family"], surface, before=entry["recorded"])
        for period in entry["periods"]:
            seen |= any(prior.get(h, {}).get("selection") or prior.get(h, {}).get("decision") for h in halves(period))
    marginal = any(high > -MARGINAL_SHARE * abs(point) for point, _, high in metrics.values())
    return "SEEN+MARGINAL" if seen and marginal else "SEEN" if seen else "MARGINAL" if marginal else "CLEAN"


def register(entry, path=LEDGER):
    """Add a not-yet-scored entry (result null). Run before any score is computed."""
    ledger = read(path)
    require(entry["result"] is None and entry["frozen_before_scoring"] is True, "LEDGER_REGISTER_AFTER_SCORING")
    ledger["entries"].append(entry)
    write(ledger, path)
    return entry["id"]


def note(entry, path=LEDGER):
    """Add a development (selection) or diagnostic entry, with its result if any. Never for decisions."""
    ledger = read(path)
    require(entry["role"] in ("selection", "diagnostic") and entry["frozen_before_scoring"] is False,
            "LEDGER_NOTE_ROLE")
    ledger["entries"].append(entry)
    write(ledger, path)
    return entry["id"]


def close(entry_id, verdict, metrics, decision, path=LEDGER):
    """Fill the result of a registered entry once; returns the label."""
    ledger = read(path)
    (entry,) = (e for e in ledger["entries"] if e["id"] == entry_id)
    require(entry["result"] is None, "LEDGER_ALREADY_CLOSED")
    require(verdict in VERDICTS, "LEDGER_VERDICT")
    tag = label(ledger, entry, metrics) if verdict == "IMPROVES" else None
    entry["result"] = {"verdict": verdict, "label": tag, "metrics": metrics}
    entry["decision"] = decision
    write(ledger, path)
    return tag


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    u = sub.add_parser("usage")
    u.add_argument("--family", required=True, choices=tuple(FAMILIES))
    u.add_argument("--surface")
    s = sub.add_parser("status")
    s.add_argument("--family", required=True, choices=tuple(FAMILIES))
    s.add_argument("--surface", required=True)
    s.add_argument("--from", dest="start", required=True)
    s.add_argument("--until", required=True)
    args = p.parse_args(argv)
    ledger = read()
    if args.action == "check":
        validate(ledger)
        out = {"entries": len(ledger["entries"]), "reservations": len(ledger["reservations"]), "ledger_sha": ledger["ledger_sha"]}
    elif args.action == "usage":
        size = {e["id"]: e["comparisons"] or 1 for e in ledger["entries"]}
        out = {h: {r: {"entries": len(ids), "comparisons": sum(size[i] for i in ids)} for r, ids in roles.items()}
               for h, roles in usage(ledger, args.family, args.surface).items()}
    else:
        out = status(ledger, args.family, args.surface, args.start, args.until)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
