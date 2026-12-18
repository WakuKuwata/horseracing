"""219 第 2 段 b: G3 を通った年次版の一覧を完成させる(PENDING_G3 → COMPLETE)。

元の一覧(annual-2027.json)は変えず、隣に annual-2027.complete.json を書く。完成させてよいのは次のときだけ。

- 元の一覧の検査(封印・全ファイル・証拠・コードの sha)が問題なし、状態が PENDING_G3。
- G3 の結果が台帳(docs/validation-ledger/ledger.json)に登録した手順の結果であること:
  台帳の項目は、見る前に固定した手順(`protocol` のパスと sha・`frozen_before_scoring` true)を持ち、
  手順はこの一覧の annual_sha・比べる期間・止める規則(下の STOP_RULE)をそのまま書いている。結果はその手順の期間・一覧のもの。
- 止める規則に当たらないこと。規則は結果の数字から計算し直す(結果に書かれた判定の文字は信じない):
  勝ち馬の負の対数尤度の差(2027 年版 − 2026 年版・正が悪い)の 95% 区間の下限が 0 を超え、かつ点推定が +0.01 を超えたら止める。
  2 着以内・3 着以内の差は記述として一覧に写すだけ(判断には使わない・§15.5)。

  live/.venv/bin/python -m scripts.rollover219.annual.complete <run>/annual-2027.json <g3-result.json>
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from scripts.rollover219.annual import manifest as M

LEDGER = M.ROOT / "docs/validation-ledger/ledger.json"
RESULT_KIND = "ANNUAL219_G3_V1"
PROTOCOL_KIND = "ANNUAL219_G3_PROTOCOL_V1"
WINDOW = {"from": "2026-11-09", "through": "2026-12-27"}
TARGETS = ("winner_nll", "top2_bce", "top3_bce")
STOP_RULE = {
    "target": "winner_nll",
    "difference": "candidate_minus_baseline",
    "stop_when": "ci95_low > 0 and point > 0.01",
}


class NotComplete(ValueError):
    pass


def require(condition, code):
    if not condition:
        raise NotComplete(code)


def _read(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _interval(value):
    return (
        isinstance(value, dict)
        and set(value) == {"point", "ci95_low", "ci95_high"}
        and all(type(value[k]) in (int, float) and math.isfinite(value[k]) for k in value)
        and value["ci95_low"] <= value["point"] <= value["ci95_high"]
    )


def stops(result):
    win = result["differences"]["winner_nll"]
    return win["ci95_low"] > 0 and win["point"] > 0.01


def _ledger_entry(entry_id, ledger_path):
    from scripts import validation_ledger as L

    ledger = L.read(ledger_path)
    found = [e for e in ledger["entries"] if e.get("id") == entry_id]
    require(len(found) == 1, "ANNUAL_G3_NOT_IN_LEDGER")
    return found[0]


def check_result(result, result_sha, pending, *, ledger_path=LEDGER):
    """G3 の結果を確かめ、止める規則に当たれば止める。一覧に写す要約を返す。"""
    require(
        isinstance(result, dict)
        and result.get("kind") == RESULT_KIND
        and result.get("result_sha") == M.digest({k: v for k, v in result.items() if k != "result_sha"})
        and result.get("manifest_annual_sha") == pending["annual_sha"]
        and result.get("window") == WINDOW
        and result.get("baseline") == "2026" and result.get("candidate") == str(pending["serving_year"])
        and type(result.get("meeting_days")) is int and result["meeting_days"] > 0
        and type(result.get("races")) is int and result["races"] > 0
        and isinstance(result.get("differences"), dict)
        and set(result["differences"]) == set(TARGETS)
        and all(_interval(result["differences"][t]) for t in TARGETS),
        "ANNUAL_G3_RESULT_INVALID",
    )
    computed = dt.datetime.fromisoformat(result["computed_at"])
    entry = _ledger_entry(result.get("ledger_entry"), ledger_path)
    protocol = entry.get("protocol") or {}
    require(entry.get("frozen_before_scoring") is True and set(protocol) == {"path", "sha"}, "ANNUAL_G3_NOT_PREREGISTERED")
    doc, protocol_sha = _read(M.ROOT / protocol["path"])
    require(protocol_sha == protocol["sha"], "ANNUAL_G3_PROTOCOL_CHANGED")
    require(
        doc.get("kind") == PROTOCOL_KIND
        and doc.get("manifest_annual_sha") == pending["annual_sha"]
        and doc.get("window") == WINDOW
        and doc.get("stop_rule") == STOP_RULE
        and dt.date.fromisoformat(entry["recorded"]) <= computed.date(),
        "ANNUAL_G3_PROTOCOL_DIFFERS",
    )
    require(not stops(result), "ANNUAL_G3_STOP")
    return {
        "verdict": "PASS",
        "result_sha": result_sha,
        "ledger_entry": entry["id"],
        "protocol": protocol,
        "stop_rule": STOP_RULE,
        "window": WINDOW,
        "meeting_days": result["meeting_days"],
        "races": result["races"],
        "differences": result["differences"],
        "computed_at": result["computed_at"],
    }


def complete(pending_path, result_path, *, ledger_path=LEDGER):
    pending_path = Path(pending_path)
    out = pending_path.with_name(pending_path.stem + ".complete.json")
    require(not out.exists(), "ANNUAL_COMPLETE_EXISTS")
    pending, problems = M.check(pending_path)
    require(not problems, "ANNUAL_MANIFEST_NOT_VALID")
    require(pending.get("status") == "PENDING_G3" and pending.get("g3") is None, "ANNUAL_MANIFEST_NOT_PENDING")
    result, result_file_sha = _read(result_path)
    g3 = check_result(result, result["result_sha"], pending, ledger_path=ledger_path)
    g3["path"] = M.rel(result_path)
    g3["file_sha"] = result_file_sha
    doc = {k: v for k, v in pending.items() if k != "annual_sha"}
    doc.update(
        g3=g3,
        status="COMPLETE",
        completes={"path": M.rel(pending_path), "file_sha": M.sha(pending_path), "annual_sha": pending["annual_sha"]},
    )
    doc["annual_sha"] = M.digest(doc)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    checked, problems = M.check(out)
    require(not problems and checked["status"] == "COMPLETE", "ANNUAL_COMPLETE_NOT_VALID")
    return out, doc


def check_complete(path):
    """完成した一覧: 一覧の検査・元の一覧・G3 の結果のファイルがそのままであること。"""
    doc, problems = M.check(path)
    if doc.get("status") != "COMPLETE" or not isinstance(doc.get("g3"), dict):
        problems.append("ANNUAL_NOT_COMPLETE")
        return doc, problems
    for ref in (doc["completes"], doc["g3"]):
        p = M.ROOT / ref["path"]
        if not p.is_file() or M.sha(p) != ref["file_sha"]:
            problems.append(f"ANNUAL_REF_CHANGED:{ref['path']}")
    return doc, problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pending", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    out, doc = complete(a.pending, a.result)
    print(json.dumps({"out": str(out), "annual_sha": doc["annual_sha"], "status": doc["status"]}))


if __name__ == "__main__":
    main()
