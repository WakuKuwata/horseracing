"""226: 発走 30 分前の期待値(limited-v1 と同じ補正 f・同じ帯の表)。お金は動かさない。本番 DB は読みも書きもしない。

  training/.venv/bin/python scripts/roi_loop/limited/t30.py cycle [--now ISO]    # launchd から 1 分ごと(登録は承認後)
  training/.venv/bin/python scripts/roi_loop/limited/t30.py replay 2026-12-19    # 当日の受領で作り直し、G1・G2 を測る(出力は別の置き場)
  training/.venv/bin/python scripts/roi_loop/limited/t30.py settle 2026-12-19
  training/.venv/bin/python scripts/roi_loop/limited/t30.py lock                  # 自分の lock(t30-lock.json)を書き直す

spec: specs/226-live-roi-t30/spec.md。
- 入力は 2 つだけで、どちらも読むだけ:
  1. limited-v1 が朝に固定した特徴(artifacts/roi_loop/limited/<日>/features.parquet・prior5.parquet。morning.json の sha と照合)。
  2. jrdb-morning184 の自動予測のスロットが残す JRA 公式の受領(artifacts/source-exclusive180/service/<日>/automatic184/)。
     - 単勝オッズ・出走の状態: 30 分前のスロットの official-win-place-odds.json(quote_sha の封印を照合)。
       予測の計算が失敗しても先に書かれて残る(12-19 は 30 分前の 21 スロット中 8 で計算が失敗し、受領が封印されなかった)。
     - 馬体重・増減: 60・30 分前のスロットの compute-receipt.json のうち、compute-receipt.committed.json の sha と一致し、
       馬体重のある新しいもの(JRA 公式のオッズのページから読んだ値。12-19 は TYB の馬体重と 64 頭全部一致)。
- 自動スロットが失敗したときは、発走30〜15分前に取得・保存した手動更新のJRA公式オッズと全出走馬の馬体重を使う。
- 補正 f・p・期待値は limited-v1 の run.decide と同じ式(lock の中のファイルは import するだけで変えない)。
- レースごとに 1 回だけ決める。発走 15 分前までに受領が来なければ、理由つきで「出せず」と記録する。
- 前向きの記録は監視用。採否・停止・変更には使わない(過去データだけで決める)。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402  (limited-v1。読み出しだけ使う)

L, Y, D, J, DC = R.L, R.Y, R.D, R.J, R.DC
ROOT = R.ROOT
OUT = ROOT / "artifacts/roi_loop/limited-t30"
LIMITED = R.OUT
SERVICE = ROOT / "artifacts/source-exclusive180/service"
SELF_LOCK = HERE / "t30-lock.json"
VERSION = "limited-t30-v1"
OFFSET = 30  # 本番の自動予測のスロット(分前)
DEADLINE = 15.0  # 発走のこの分数前までに受領が来なければ出さない
MIN_FIELD = R.MIN_FIELD
JST = R.JST
SELF_FILES = ["scripts/roi_loop/limited/t30.py"]


# ---------- 30 分前の受領 ----------
class ReceiptError(ValueError):
    pass


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ReceiptError(why)


def _digest(value) -> str:
    """jrdb-morning184 の common.digest と同じ(正規化した JSON の sha256)。束縛ファイルは import しない。"""
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _t(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(JST)


def slot_dirs(day: dt.date, race_id: str, offset: int, service: Path = SERVICE) -> list[Path]:
    return sorted((service / day.isoformat() / "automatic184").glob(f"prediction-{race_id}-*-{offset}"))


def read_odds(d: Path, race_id: str, day: dt.date) -> dict | None:
    """30 分前のスロットの公式単勝オッズ(official-win-place-odds.json・封印つき)。まだ無ければ None。
    予測の計算が失敗しても、このファイルは先に書かれて残る(12-19 は 21 中 8 スロットで予測が失敗)。"""
    p = d / "official-win-place-odds.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    _need(s.get("quote_sha") == _digest({k: v for k, v in s.items() if k != "quote_sha"}), "T30_ODDS_SEAL")
    _need(s.get("race_id") == race_id and s.get("race_date") == day.isoformat() and s.get("source") == "jra_official"
          and s.get("kind") == "win_place_odds" and s.get("nominal_offset_minutes") == OFFSET, "T30_ODDS_IDENTITY")
    f = pd.DataFrame([{"horse_number": int(x["horse_number"]), "horse_id": x["horse_id"],
                       "entry_status": x["values"].get("entry_status"), "odds": x["values"].get("win_odds")} for x in s["rows"]])
    _need(not f.horse_number.duplicated().any(), "T30_ODDS_ROWS")
    f["odds"] = pd.to_numeric(f.odds, errors="coerce").astype(float)
    return {"frame": f.sort_values("horse_number").reset_index(drop=True), "post_at": _t(s["scheduled_post_at"]),
            "observed_at": _t(s["observed_at"]), "official_at": s.get("official_at"), "quote_sha": s["quote_sha"],
            "file_sha": R.sha(p), "dir": d.name}


def read_weights(d: Path, race_id: str, day: dt.date) -> dict | None:
    """封印済みの計算の受領(compute-receipt.json)から、JRA 公式のオッズのページの馬体重・増減。未封印なら None。"""
    marker = d / "compute-receipt.committed.json"
    if not marker.exists():
        return None
    m = json.loads(marker.read_text())
    p = d / "compute-receipt.json"
    _need(m.get("status") == "COMMITTED" and m.get("race_id") == race_id, "T30_MARKER_INVALID")
    _need(p.exists() and R.sha(p) == m.get("receipt_file_sha"), "T30_RECEIPT_SHA")
    c = json.loads(p.read_text())
    _need(c.get("race_id") == race_id and c.get("race_date") == day.isoformat(), "T30_RECEIPT_IDENTITY")
    recs = c.get("official_receipts") or []
    _need(all(r.get("source") == "jra_official" and r.get("race_id") == race_id for r in recs), "T30_RECEIPT_SOURCE")
    odds = [r for r in recs if r.get("kind") == "odds"]
    _need(len(odds) >= 1, "T30_RECEIPT_NO_ODDS_PAGE")
    o = max(odds, key=lambda r: r["observed_at"])
    ch = [r for r in recs if r.get("kind") == "changes" and r.get("body_sha256") == o["body_sha256"]]
    _need(len(ch) == 1, "T30_RECEIPT_NO_CHANGES")
    rows = [{"horse_number": int(x["horse_number"]), "horse_id": x["horse_id"],
             "weight": np.nan if x["values"].get("weight") is None else float(x["values"]["weight"]),
             "weight_diff": np.nan if x["values"].get("weight_diff") is None else float(x["values"]["weight_diff"])}
            for x in ch[0]["rows"]]
    w = pd.DataFrame(rows)
    _need(not w.horse_number.duplicated().any(), "T30_RECEIPT_ROWS")
    return {"frame": w, "committed_at": _t(m["committed_at"]), "observed_at": _t(o["observed_at"]),
            "receipt_file_sha": m["receipt_file_sha"], "receipt_sha": m.get("receipt_sha"), "dir": d.name,
            "has_weight": bool(w.weight.notna().any())}


def _automatic_receipt(day: dt.date, race_id: str, service: Path, seen_by: dt.datetime | None
                ) -> tuple[dict | None, str | None]:
    """(入力, 理由)。オッズは 30 分前のスロット、馬体重は 60・30 分前のスロットの封印済みの受領のうち、seen_by までに
    封印された新しいもの(馬体重のあるもの)。まだそろわなければ (None, None)。形の違い・重複は (None, 理由)。"""
    try:
        ds = slot_dirs(day, race_id, OFFSET, service)
        if len(ds) > 1:
            return None, "T30_SLOT_AMBIGUOUS"
        odds = read_odds(ds[0], race_id, day) if ds else None
        if odds is None or (seen_by is not None and odds["observed_at"] > seen_by):
            return None, None
        ws = []
        for off in (60, OFFSET):
            for d in slot_dirs(day, race_id, off, service):
                w = read_weights(d, race_id, day)
                if w is not None and w["has_weight"] and (seen_by is None or w["committed_at"] <= seen_by):
                    ws.append({**w, "offset": off})
    except ReceiptError as e:
        return None, str(e)
    if not ws:
        return None, None
    w = max(ws, key=lambda r: r["observed_at"])
    f = odds["frame"].merge(w["frame"], on="horse_number", how="left", suffixes=("", "_w"), validate="one_to_one")
    started = f.entry_status == "started"
    if (started & (f.horse_id_w.isna() | (f.horse_id != f.horse_id_w))).any():
        return None, "T30_WEIGHT_ROWS_DIFFER"
    avail = max(odds["observed_at"], w["committed_at"])
    return {"frame": f.drop(columns="horse_id_w"), "post_at": odds["post_at"], "odds_observed_at": odds["observed_at"],
            "official_at": odds["official_at"], "available_at": avail,
            "odds": {k: odds[k] for k in ("dir", "file_sha", "quote_sha")},
            "weights": {k: w[k] for k in ("dir", "receipt_file_sha", "receipt_sha", "offset")}
            | {"observed_at": w["observed_at"].isoformat(timespec="seconds")}}, None


def _manual_time(value: str) -> dt.datetime:
    stamp = dt.datetime.fromisoformat(value)
    _need(stamp.utcoffset() is not None, "T30_MANUAL_TIME")
    return stamp.astimezone(JST)


def _manual_json(path: Path, digest: str | None = None) -> dict:
    _need(not any(p.is_symlink() for p in (path, *path.parents)), "T30_MANUAL_PATH")
    _need(path.stat().st_size <= 2_000_000, "T30_MANUAL_SIZE")
    raw = path.read_bytes()
    _need(digest is None or hashlib.sha256(raw).hexdigest() == digest, "T30_MANUAL_FILE_SHA")
    value = json.loads(raw)
    _need(isinstance(value, dict), "T30_MANUAL_BODY")
    return value


def _automatic_failed_at(service: Path, day: dt.date, race_id: str, slot: Path) -> dt.datetime | None:
    events = service.parents[1] / "jrdb-morning184" / "runs" / day.isoformat() / "events"
    try:
        event = _manual_json(events / slot.name / "result.json")
        if (
            event["event_sha"] == _digest({k: v for k, v in event.items() if k != "event_sha"})
            and event["event_key"] == slot.name
            and event["race_id"] == race_id
            and event["offset_minutes"] == OFFSET
            and (
                event["status"] == "NOT_READY" and bool(event["reasons"])
                or event["official_win_place_snapshot"]["status"] == "ODDS_CAPTURE_UNAVAILABLE"
            )
        ):
            started, completed = (_manual_time(event[key]) for key in ("started_at", "completed_at"))
            if started.date() == completed.date() == day and started <= completed:
                return completed
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        pass
    return None


def _manual_receipt(path: Path, day: dt.date, race_id: str, service: Path, seen_by: dt.datetime) -> dict:
    index = _manual_json(path)
    job, attempt = index["job_id"], index["attempt_id"]
    _need(
        index["kind"] == "NATIVE180_MANUAL_REFRESH_V1"
        and index["day"] == day.isoformat()
        and index["race_id"] == race_id
        and re.fullmatch(r"[0-9a-f-]{36}", job) is not None
        and re.fullmatch(r"[0-9a-f]{32}", attempt) is not None
        and all(re.fullmatch(r"[0-9a-f]{64}", index[key]) is not None
                for key in ("result_file_sha", "compute_file_sha", "commit_file_sha"))
        and path.name == f"{job}-{attempt}.json",
        "T30_MANUAL_IDENTITY",
    )
    root = service.parent / "ops" / job / attempt
    result = _manual_json(root / "result.json", index["result_file_sha"])
    commit = _manual_json(root / "compute-receipt.committed.json", index["commit_file_sha"])
    body = _manual_json(root / "compute-receipt.json", index["compute_file_sha"])
    _need(
        result["kind"] == "SOURCE_EXCLUSIVE180_SERVICE_V1"
        and result["action"] == "refresh"
        and result["status"] == "NATIVE_REFRESH_COMMITTED"
        and result["day"] == body["race_date"] == day.isoformat()
        and all(record["run_id"] == index["run_id"] and record["race_id"] == race_id
                for record in (result, commit, body))
        and commit["kind"] == "SOURCE_EXCLUSIVE180_COMMIT_V1"
        and commit["status"] == "COMMITTED"
        and body["kind"] == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1"
        and body["status"] == "PREPARED"
        and commit["receipt_file_sha"] == result["receipt_file_sha"] == index["compute_file_sha"]
        and commit["receipt_sha"] == body["receipt_sha"]
        and body["receipt_sha"] == _digest({k: v for k, v in body.items() if k != "receipt_sha"})
        and commit["commit_sha"] == _digest({k: v for k, v in commit.items() if k != "commit_sha"}),
        "T30_MANUAL_COMMIT",
    )
    official = body["official_receipts"]
    _need(
        [_digest(r) for r in official] == body["official_receipt_shas"]
        and all(r["source"] == "jra_official" and r["race_id"] == race_id
                and r["race_date"] == day.isoformat() for r in official),
        "T30_MANUAL_SOURCE",
    )
    odds, = [r for r in official if r["kind"] == "odds"]
    weights, = [
        r for r in official
        if r["kind"] == "changes" and r["body_sha256"] == odds["body_sha256"]
        and r["observed_at"] == odds["observed_at"]
    ]
    post = _manual_time(body["projection_audit"]["post_times"][race_id])
    observed = _manual_time(odds["observed_at"])
    official_at = _manual_time(odds["official_at"])
    committed = _manual_time(commit["committed_at"])
    _need(
        post.date() == official_at.date() == day and official_at <= observed
        and post - dt.timedelta(minutes=OFFSET) <= observed <= _manual_time(body["computed_at"])
        <= committed <= post - dt.timedelta(minutes=DEADLINE)
        and committed <= _manual_time(index["published_at"]) <= seen_by,
        "T30_MANUAL_WINDOW",
    )

    def keyed(receipt):
        values = {(r["horse_number"], r["horse_id"]): r["values"] for r in receipt["rows"]}
        _need(len(values) == len(receipt["rows"]) == len({n for n, _ in values}), "T30_MANUAL_FIELD")
        return values

    prices, body_weights = keyed(odds), keyed(weights)
    _need(bool(prices) and prices.keys() == body_weights.keys(), "T30_MANUAL_FIELD")
    rows = []
    for (number, horse_id), values in prices.items():
        weight_values = body_weights[number, horse_id]
        status = weight_values["entry_status"]
        price, weight = values.get("odds"), weight_values.get("weight")
        _need(status in {"started", "cancelled", "excluded"}, "T30_MANUAL_FIELD")
        if status == "started":
            _need(
                type(price) in (int, float) and np.isfinite(price) and price >= 1
                and type(weight) in (int, float) and 300 <= weight <= 700,
                "T30_MANUAL_INPUT_INCOMPLETE",
            )
        rows.append({"horse_number": number, "horse_id": horse_id, "entry_status": status,
                     "odds": price, "weight": weight, "weight_diff": weight_values.get("weight_diff")})
    proof = {"kind": "manual_refresh", "job_id": job, "run_id": index["run_id"],
             "receipt_file_sha": index["compute_file_sha"], "commit_file_sha": index["commit_file_sha"]}
    return {"frame": pd.DataFrame(rows), "post_at": post, "odds_observed_at": observed,
            "official_at": odds["official_at"], "available_at": _manual_time(index["published_at"]),
            "odds": proof, "weights": proof}


def receipt_for(day: dt.date, race_id: str, service: Path = SERVICE, seen_by: dt.datetime | None = None
                ) -> tuple[dict | None, str | None]:
    automatic, reason = _automatic_receipt(day, race_id, service, seen_by)
    if automatic is not None or reason is not None:
        return automatic, reason
    seen_by = seen_by or R.now_jst()
    slots = slot_dirs(day, race_id, OFFSET, service)
    failed = _automatic_failed_at(service, day, race_id, slots[0]) if slots else None
    if failed is None or failed > seen_by:
        return None, None

    candidates = []
    for path in (service / day.isoformat() / "manual-refresh" / race_id).glob("*.json"):
        try:
            candidate = _manual_receipt(path, day, race_id, service, seen_by)
            candidate["available_at"] = max(candidate["available_at"], failed)
            candidates.append(candidate)
        except (ValueError, OSError, TypeError, KeyError, AttributeError):
            continue  # an incomplete or invalid manual update must not block a later eligible one
    return min(candidates, key=lambda r: (r["available_at"], r["odds"]["job_id"]), default=None), None


# ---------- 計算(limited-v1 の run.decide と同じ式) ----------
def compute(ff: pd.DataFrame, live: pd.DataFrame, prior5: pd.Series, man: dict, b) -> dict:
    """ff: 朝の特徴(馬番順)。live: horse_number・weight・weight_diff・odds(同じ馬番順)。"""
    tgt = ff[["race_id", "horse_id"]].assign(weight=live.weight.to_numpy(float), weight_diff=live.weight_diff.to_numpy(float))
    w = tgt.weight.where(tgt.weight.between(300, 700))
    wc = tgt[["race_id", "horse_id"]].assign(weight=w.to_numpy(float), weight_diff=tgt.weight_diff.to_numpy(float),
                                             w_dev5=(w - tgt.horse_id.map(prior5)).to_numpy(float),
                                             w_rate=(tgt.weight_diff / (w - tgt.weight_diff)).to_numpy(float))
    x = L.matrix(ff, wc, man)
    raw = L.raw_scores(x, man, b)
    f = raw.mean(axis=1).to_numpy() + R.MR.add(ff, man) + R.RD.add(ff, man)  # 文章と過去走の分は、封入のある束(2026-12-25〜)だけ
    odds = live.odds.to_numpy(float)
    inv = pd.Series(1.0 / odds)
    logq = np.log((inv / inv.groupby(np.zeros(len(inv))).transform("sum")).to_numpy())
    p = DC.softmax(logq + f)
    return {"f": f, "p": p, "ev": p * odds, "odds": odds, "weight_missing": int(np.isnan(wc.weight).sum()),
            "raw": raw.to_numpy()}


# ---------- 判断 ----------
def _morning(day: dt.date, limited: Path, b) -> tuple[pd.DataFrame, pd.Series]:
    root = limited / day.isoformat()
    J.require(R._morning_ok(root, b), "LIMITED_MORNING_NOT_FROZEN_OR_CHANGED")
    feats = pd.read_parquet(root / "features.parquet")
    prior5 = pd.read_parquet(root / "prior5.parquet").set_index("horse_id").prior5
    return feats, prior5


def decide(day: dt.date, now: dt.datetime, out: Path = OUT, limited: Path = LIMITED, service: Path = SERVICE,
           clock=None, seen_by: dt.datetime | None = None) -> list[dict]:
    """now: 判断の時計。seen_by: 見てよい受領の封印時刻の上限(再生用。既定は now)。公開の印は書き込み後の時計(clock)で。"""
    clock = clock or R.now_jst
    seen_by = seen_by or now
    b = R._bundle(day)
    man = L.manifest(b)
    J.require(day.year == man["predict_year"], f"PREDICT_YEAR_MISMATCH:{man['predict_year']}")
    feats, prior5 = _morning(day, limited, b)
    root = out / day.isoformat()
    path = root / "decisions.jsonl"
    done = {r["race_id"] for r in R._rows(path)}
    new = []
    for race_id in sorted(feats.race_id.unique()):
        if race_id in done:
            continue
        fr = feats[feats.race_id == race_id]
        base = {"race_id": race_id, "date": day.isoformat(), "version": VERSION, "decided_at": now.isoformat(timespec="seconds")}
        rec, why = receipt_for(day, race_id, service, seen_by)
        if rec is None:
            post = fr.post_min.dropna()
            closed = len(post) and now >= DC._at(day, float(post.iloc[0])) - dt.timedelta(minutes=DEADLINE)
            if why or closed:
                r = {**base, "status": why or "T30_NO_RECEIPT"}
                R._append(path, r)
                new.append(r)
            continue
        live = rec["frame"]
        row = {**base, "odds_source": rec["odds"], "weight_source": rec["weights"],
               "odds_observed_at": rec["odds_observed_at"].isoformat(timespec="seconds"), "official_at": rec["official_at"],
               "available_at": rec["available_at"].isoformat(timespec="seconds"),
               "post_at": rec["post_at"].isoformat(timespec="minutes")}
        manual = rec["odds"].get("kind") == "manual_refresh"
        cutoff = rec["post_at"] if manual else rec["post_at"] - dt.timedelta(minutes=DEADLINE)
        if now >= cutoff:
            row["status"] = "T30_TOO_LATE"  # 封印が遅れ、15 分前を過ぎた(直前の版と区別がつかなくなるので出さない)
            R._append(path, row)
            new.append(row)
            continue
        started = live[live.entry_status == "started"]
        roster = set(fr.horse_number.astype(int))
        status = None
        if (manual and set(live.horse_number) != roster) or not set(started.horse_number) <= roster:
            status = "T30_HORSE_NOT_IN_MORNING"
        elif len(started) < MIN_FIELD:
            status = "FIELD_UNDER_5"
        elif not (started.odds > 0).all() or not np.isfinite(started.odds).all():
            status = "T30_ODDS_INCOMPLETE"
        else:
            ids = fr.set_index("horse_number").horse_id
            if any(ids[n] != h for n, h in zip(started.horse_number, started.horse_id)):
                status = "T30_HORSE_ID_DIFFERS"
        if status:
            row["status"] = status
            R._append(path, row)
            new.append(row)
            continue
        started = started.sort_values("horse_number")
        nums = started.horse_number.astype(int).to_numpy()
        ff = fr.set_index("horse_number").loc[nums].reset_index()
        c = compute(ff, started, prior5, man, b)
        row.update({"status": "OK", "horses": [int(n) for n in nums], "odds": [float(o) for o in c["odds"]],
                    "f": [float(v) for v in c["f"]], "p": [float(q) for q in c["p"]], "ev": [float(e) for e in c["ev"]],
                    "candidates": [int(n) for n, e in zip(nums, c["ev"]) if e > 1.0],
                    "weight_missing": c["weight_missing"]})
        R._append(path, row)
        published_at = clock()
        pub = {"race_id": race_id, "date": day.isoformat(), "version": VERSION, "status": "PUBLISHED",
               "published_at": published_at.isoformat(timespec="seconds"),
               "published_before_post": bool(published_at < rec["post_at"])}
        R._append(path, pub)
        new.append({**row, **pub, "status": "OK"})
    return new


# ---------- 整合と状態 ----------
def self_integrity(lock_path: Path = SELF_LOCK) -> list[str]:
    if not lock_path.exists():
        return ["T30_LOCK_MISSING"]
    try:
        files = dict(json.loads(lock_path.read_text())["files"])
    except (ValueError, KeyError, TypeError):
        return ["T30_LOCK_INVALID"]
    bad = [f"SHA:{rel}" for rel, want in files.items() if not (ROOT / rel).exists() or R.sha(ROOT / rel) != want]
    if set(files) != set(SELF_FILES):
        bad.append("T30_LOCK_FILES")
    return bad


def write_lock(lock_path: Path = SELF_LOCK) -> dict:
    obj = {"version": VERSION, "files": {rel: R.sha(ROOT / rel) for rel in SELF_FILES}}
    lock_path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")
    return obj


def state(out: Path, reasons: list[str], rec: dict | None, now: dt.datetime) -> dict:
    if rec is None:
        reasons = reasons + ["RECORD_UNAVAILABLE"]
        rec = {"since": R.RECORD_FROM.isoformat(), "bets": 0, "hits": 0, "stake": 0.0, "return": 0.0, "pnl": 0.0,
               "pending": 0, "roi": None}
    st = {"version": VERSION, "heartbeat": now.isoformat(timespec="seconds"), "integrity": reasons,
          "display": not reasons, "record": rec}
    out.mkdir(parents=True, exist_ok=True)
    R._write_atomic(out / "state.json", st)
    return st


def _record(out: Path) -> dict | None:
    try:
        return R.record(out)
    except Exception:  # noqa: BLE001
        return None


def cycle(now: dt.datetime | None = None, out: Path = OUT) -> dict:
    now = now or R.now_jst()
    try:
        with R._Lock(out):
            return _cycle(now, out)
    except BlockingIOError:
        return {"action": "skip_locked"}
    except Exception as e:  # noqa: BLE001
        try:
            state(out, [f"ERROR:{type(e).__name__}"], None, now)
        except Exception:  # noqa: BLE001
            (out / "state.json").unlink(missing_ok=True)
        R._append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
        return {"error": type(e).__name__}


def _cycle(now: dt.datetime, out: Path, limited: Path = LIMITED, service: Path = SERVICE) -> dict:
    day = now.date()
    did = {}
    reasons = R.integrity() + self_integrity()
    if not reasons and Y.for_year(day.year) is None:
        reasons = [f"NO_MODEL_FOR_YEAR:{day.year}"]
    st = state(out, reasons, _record(out), now)
    try:
        if st["display"] and (limited / day.isoformat() / "morning.json").exists():
            did["decided"] = len(decide(day, now, out, limited, service))
        if now.hour >= 21 and now.minute < 5:
            for k in range(14):
                d = day - dt.timedelta(days=k)
                if (out / d.isoformat() / "decisions.jsonl").exists():
                    did["settled"] = did.get("settled", 0) + len(R.settle(d, out))
    except Exception as e:  # noqa: BLE001
        reasons = reasons + [f"ERROR:{type(e).__name__}:{str(e)[:200]}"]
        R._append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "error": traceback.format_exc()[-2000:]})
    st = state(out, reasons, _record(out), now)
    if did or reasons:
        R._append(out / "run.jsonl", {"at": now.isoformat(timespec="seconds"), "did": did, "integrity": reasons,
                                      "display": st["display"]})
    return {"did": did, "display": st["display"], "integrity": reasons}


# ---------- 再生(G1・G2) ----------
def replay(day: dt.date, out: Path) -> dict:
    """当日の封印済み受領を、封印された時刻の 1 分後の判断として順に再生する(本番の出力には書かない)。
    G1: TYB で決まった limited-v1 の判断と、馬体重が同じレースで f(raw の平均)がビット一致するか。
    G2: 何分前に出せたか。"""
    import shutil
    root = out / day.isoformat()
    if root.exists():
        shutil.rmtree(root)
    feats = pd.read_parquet(LIMITED / day.isoformat() / "features.parquet")
    events = []
    for race_id in sorted(feats.race_id.unique()):
        rec, why = receipt_for(day, race_id)
        if rec is not None:  # 1 分ごとの回のうち、オッズが届いた後とそろった後の最初の回
            events += [rec["odds_observed_at"] + dt.timedelta(minutes=1), rec["available_at"] + dt.timedelta(minutes=1)]
    ends = sorted(set(events))
    for t in ends:
        decide(day, t, out, clock=lambda t=t: t, seen_by=t)
    last = min(DC._at(day, float(feats.post_min.max())), R.now_jst())  # まだ発走していないレースは「出せず」にしない
    decide(day, last, out, clock=lambda: last, seen_by=last)
    rows = R.decisions(root / "decisions.jsonl")
    lim = {r["race_id"]: r for r in R.decisions(LIMITED / day.isoformat() / "decisions.jsonl") if r.get("status") == "OK"}
    g1, g2 = [], []
    for r in rows:
        if r.get("status") != "OK":
            g2.append({"race_id": r["race_id"], "status": r["status"]})
            continue
        post = dt.datetime.fromisoformat(r["post_at"])
        g2.append({"race_id": r["race_id"], "status": "OK", "lead_min": round((post - dt.datetime.fromisoformat(r["published_at"])).total_seconds() / 60, 1),
                   "odds_lead_min": round((post - dt.datetime.fromisoformat(r["odds_observed_at"])).total_seconds() / 60, 1)})
        x = lim.get(r["race_id"])
        if x is None:
            continue
        # limited の f は記録に無いので、p と TYB のオッズから戻す(log p − log q の、レースの中での差)
        if x["horses"] != r["horses"]:
            g1.append({"race_id": r["race_id"], "same": False, "why": "HORSES_DIFFER"})
            continue
        q = 1 / np.array(x["odds"])
        f_lim = np.log(np.array(x["p"])) - np.log(q / q.sum())
        f_t30 = np.array(r["f"])
        d = (f_lim - f_lim.mean()) - (f_t30 - f_t30.mean())
        g1.append({"race_id": r["race_id"], "max_abs_diff": float(np.abs(d).max()), "candidates_lim": x["candidates"],
                   "candidates_t30": r["candidates"]})
    ok = [g for g in g2 if g["status"] == "OK"]
    rep = {"date": day.isoformat(), "races": int(feats.race_id.nunique()), "decided_ok": len(ok),
           "status_counts": pd.Series([g["status"] for g in g2]).value_counts().to_dict(),
           "published_lead_min": {"min": min((g["lead_min"] for g in ok), default=None),
                                  "median": float(np.median([g["lead_min"] for g in ok])) if ok else None},
           "share_published_ge_25min": float(np.mean([g["lead_min"] >= 25 for g in ok])) if ok else None,
           "g1": g1, "g1_max_abs_diff": max((g["max_abs_diff"] for g in g1 if "max_abs_diff" in g), default=None),
           "g2": g2}
    return rep


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cycle":
        t = dt.datetime.fromisoformat(sys.argv[3]).astimezone(JST) if len(sys.argv) > 3 and sys.argv[2] == "--now" else None
        print(json.dumps(cycle(t), ensure_ascii=False))
    elif cmd == "replay":
        day = dt.date.fromisoformat(sys.argv[2])
        dest = ROOT / "artifacts/roi_loop/limited-t30-replay"
        rep = replay(day, dest)
        (dest / f"replay-{day}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str) + "\n")
        print(json.dumps({k: v for k, v in rep.items() if k not in ("g1", "g2")}, ensure_ascii=False, default=str))
    elif cmd == "lock":
        print(json.dumps(write_lock(), ensure_ascii=False))
    elif cmd == "settle":
        with R._Lock(OUT):
            print(len(R.settle(dt.date.fromisoformat(sys.argv[2]), OUT)))
