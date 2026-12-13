"""forward-v1: 直前情報 TYB(当日 zip)を自前で取る 1 回分(launchd から 1 分ごとに呼ぶ想定・登録は利用者の承認後)。

  live/.venv/bin/python -m scripts.roi_loop.forward.capture            # 計画だけ(送らない)
  live/.venv/bin/python -m scripts.roi_loop.forward.capture --send     # 送る

なぜ: 既存の archive200 は発走 8〜12 分前に 1 回取るだけで、JRDB の掲載(オッズ取得の 5〜8 分後)に
間に合わないレースが半分あった(12/05・06 は 36 中 15 が判断窓に入らない)。
規則(追補 1 に固定):
- 開催日だけ。発走時刻は本番の登録(scheduler.registered_races)を読むだけ。無ければ送らない。
- 自前の最新版に未収録で、発走まで 3.25〜12 分のレースがあれば送る候補。
- 本番の予測スロット(いずれかのレースの発走 4〜6 分前・14〜16 分前)の間は送らない(archive200 と同じ)。
- 自前の送信間隔 60 秒以上・1 日 240 リクエスト(実際に送った数)まで。共有ロック(artifacts/jrdb/control・5 秒間隔)を通す。
- 毎回 GET 1 回(最大 13.6KB。HEAD の更新時刻・長さは中身の変化を取りこぼしうるため使わない)。
  zip と中身の形を確かめ、前の版と sha が違えば保存。受領時刻は GET の本文を受け取り終えた時計。
- 止める条件は「判断に使える版をもう持っている」こと(載っているだけでは止めない): 窓内(発走の 3〜30 分前)に受領した版で、
  取消でない馬の単勝オッズがすべて > 0・JRDB のオッズ取得時刻が発走の 3〜30 分前・発走時刻が全馬で同じ。
- 送る直前(資格情報の読み込み後)にもう一度時刻を確かめ、本番のスロットに入っていたら送らない。
- 401/403/429/503 は停止ファイル(STOP)を書き、手で消すまで送らない。
保存(0700・JRDB の中身は push しない): artifacts/roi_loop/forward/tyb/<日>/
- blobs/<sha>.zip・receipts.jsonl(保存した版。前の行の sha をつなぐ)・attempts.jsonl(送ったもの全部)
- ticks.jsonl(開催日の第 1 レース 30 分前〜最終レース後の各回の判断。取りこぼしの説明用)
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "artifacts/roi_loop/forward/tyb"
SETTINGS = ROOT / "config/jrdb-morning184-20261128.json"
JST = dt.timezone(dt.timedelta(hours=9))
NEED = (3.25, 12.0)  # 発走までの分。下限は判断窓(3 分)に共有ロックの待ちの余裕を足したもの
RESERVED = ((4.0, 6.0), (14.0, 16.0))  # 本番の予測スロット
MIN_GAP = dt.timedelta(seconds=60)
MAX_PER_DAY = 240
RECORD = 126
STOP_CODES = (401, 403, 429, 503)


def clock() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def _append(path: Path, row: dict) -> str:
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    with open(path, "a") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return hashlib.sha256(line.encode()).hexdigest()


def _num(d: bytes, pos: int, length: int) -> float | None:
    """JRDB の仕様書の位置(1 始まり)。decide と同じ。"""
    text = d[pos - 1:pos - 1 + length].decode("ascii", "replace").strip()
    try:
        return float(text)
    except ValueError:
        return None


def parse(raw: bytes, day: dt.date) -> dict[str, list[dict]]:
    """zip の TYB をレースごとの馬の行に(decide.read_version と同じ位置)。形が違えば ValueError。"""
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key

    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = [n for n in z.namelist() if n.upper().startswith("TYB")]
        if len(names) != 1:
            raise ValueError("TYB_ARCHIVE_MEMBERS")
        body = z.read(names[0])
    recs, rejected, _ = split_records(body, RECORD)
    if rejected:
        raise ValueError("TYB_FRAMING_REJECTED")
    out: dict[str, list[dict]] = {}
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if not rid:
            continue
        taken, post = _num(d, 85, 4), _num(d, 100, 4)
        out.setdefault(rid, []).append({
            "horse_number": _num(d, 9, 2), "odds": _num(d, 73, 6), "cancelled": d[47:48] == b"1",  # 位置 48
            "taken_min": None if taken is None else (taken // 100) * 60 + taken % 100,
            "post_min": None if post is None else (post // 100) * 60 + post % 100})
    return out


def eligible(races: dict[str, list[dict]], acquired: dt.datetime,
             rosters: dict[str, set[int]] | None = None) -> list[str]:
    """この版で判断に使えるレース(decide.pick と同じ条件。馬番の照合は本番の登録の馬番で)。"""
    at = acquired.hour * 60 + acquired.minute + acquired.second / 60
    ok = []
    for rid, rows in races.items():
        if rosters is not None and {int(r["horse_number"]) for r in rows if r["horse_number"]} != rosters.get(rid):
            continue
        posts = {r["post_min"] for r in rows}
        if len(posts) != 1 or None in posts:
            continue
        post = posts.pop()
        live = [r for r in rows if not r["cancelled"]]
        if not (3 <= post - at <= 30) or not live:
            continue
        if all(r["odds"] and r["odds"] > 0 and r["taken_min"] is not None and 3 <= post - r["taken_min"] <= 30
               and r["taken_min"] <= at + 1 for r in live):
            ok.append(rid)
    return sorted(ok)


def plan(now: dt.datetime, posts: dict[str, dt.datetime], have: set[str], attempts: list[dict]) -> tuple[str, list[str]]:
    """送るかどうか(理由, 対象レース)。純粋関数(テスト用)。"""
    if not posts:
        return "NO_REGISTERED_POSTS", []
    lead = {rid: (post - now).total_seconds() / 60 for rid, post in posts.items()}
    need = sorted(r for r, m in lead.items() if r not in have and NEED[0] <= m <= NEED[1])
    if not need:
        return "NOTHING_DUE", []
    if any(lo <= m <= hi for m in lead.values() for lo, hi in RESERVED):
        return "PRODUCTION_SLOT", need
    if attempts and now - dt.datetime.fromisoformat(attempts[-1]["started_at"]) < MIN_GAP:
        return "OWN_INTERVAL", need
    if sum(a.get("requests", 1) for a in attempts) >= MAX_PER_DAY:
        return "DAILY_CAP", need
    return "SEND", need


def _in_day_span(now: dt.datetime, posts: dict[str, dt.datetime]) -> bool:
    return bool(posts) and min(posts.values()) - dt.timedelta(minutes=30) <= now <= max(posts.values()) + dt.timedelta(minutes=5)


def tick(*, send: bool = False, now_clock=clock) -> dict:
    os.umask(0o077)
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    stop = BASE / "STOP"
    with (BASE / "capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "ALREADY_RUNNING"}
        now = now_clock().astimezone(JST)
        from scripts.jrdb_morning184 import common, scheduler

        settings, config, _ = common.load_settings(SETTINGS)
        day = now.date()
        if day.isoformat() not in config["official_calendar"]["venues_by_day"]:
            return {"status": "NOT_RACE_DAY", "at": now.isoformat(timespec="seconds")}
        posts = scheduler.registered_races(config, day)
        rosters: dict[str, set[int]] = {}
        if posts:  # registered_races が sha を確かめた同じ登録から、レースごとの馬番
            for row in common.read(config["entry_receipts"][day.isoformat()]["path"])["native_rows"]:
                rosters.setdefault(row["race_id"], set()).add(int(row["horse_number"]))
        root = BASE / day.isoformat()
        (root / "blobs").mkdir(parents=True, exist_ok=True, mode=0o700)
        receipts, attempts = _lines(root / "receipts.jsonl"), _lines(root / "attempts.jsonl")
        have = {r for x in receipts for r in x["eligible"]}
        status, need = plan(now, posts, have, attempts)
        if status == "SEND" and stop.exists():
            status = "STOPPED"
        out = {"status": status, "at": now.isoformat(timespec="seconds"), "need": need,
               "have": len(have), "registered": len(posts), "attempts_today": len(attempts),
               "need_posts": {r: posts[r].astimezone(JST).isoformat(timespec="minutes") for r in need},
               "posts_sha256": hashlib.sha256(json.dumps({r: p.isoformat() for r, p in sorted(posts.items())}).encode()).hexdigest()}
        if status == "SEND" and send:
            out.update(_send(day, root, receipts, attempts, need, posts, have, settings, config, now_clock, stop, rosters))
        if _in_day_span(now, posts) or status == "NO_REGISTERED_POSTS":
            _append(root / "ticks.jsonl", {k: out[k] for k in ("status", "at", "need", "have", "registered",
                                                                "need_posts", "posts_sha256")}
                    | {"send": send, "result": out.get("result"), "stopped": stop.exists()})
        return out


def _send(day, root, receipts, attempts, need, posts, have, settings, config, now_clock, stop, rosters=None) -> dict:
    import httpx
    from horseracing_scrape.fetch import FetchError, FetchRefused
    from horseracing_scrape.jrdb.errors import JrdbNotFound, JrdbStartupRefused
    from horseracing_scrape.jrdb.fetch import JrdbFetcher, url_tyokuzen
    from horseracing_scrape.jrdb.request_gate import RequestGate
    from scripts.jrdb179_forward.capture import _credentials, _quiet_http_logs
    from scripts.jrdb_archive200.runner import USER_AGENT, allow_policy

    policy_path = Path(settings["policy_path"])
    allow_policy(policy_path)
    started = now_clock().astimezone(JST)
    attempt = {"started_at": started.isoformat(), "need": need, "requests": 0}
    try:
        startup, env = _credentials(policy_path, now_clock)
        gate = RequestGate(ROOT / "artifacts/jrdb/control", policy_path, owner_root=ROOT, clock=now_clock, env=env,
                           race_days={dt.date.fromisoformat(d) for d in config["official_calendar"]["venues_by_day"]})
        with _quiet_http_logs(), httpx.Client(timeout=10.0, follow_redirects=False,
                                              headers={"User-Agent": USER_AGENT}) as client:
            fetcher = JrdbFetcher(credentials=startup.credentials, min_interval_s=startup.interval_s,
                                  client=client, clock=now_clock, request_gate=gate)
            again, _ = plan(now_clock().astimezone(JST), posts, have, attempts)
            if again != "SEND":  # 資格情報の読み込みの間に本番のスロットに入った等
                attempt["result"] = f"SKIPPED_AT_SEND:{again}"
                got = None
            else:
                attempt["requests"] = 1
                got = fetcher.get(url_tyokuzen(day))
        if got is not None:
            acquired = got.fetched_at.astimezone(JST)
            sha = hashlib.sha256(got.raw).hexdigest()
            attempt.update(raw_sha256=sha, seconds=round((got.fetched_at - started).total_seconds(), 2))
            try:
                races = parse(got.raw, day)
            except (ValueError, zipfile.BadZipFile) as error:
                attempt["result"] = f"BODY_INVALID:{error}"
                races = None
            if races is not None and receipts and receipts[-1]["raw_sha256"] == sha:
                attempt["result"] = "UNCHANGED"
            elif races is not None:
                blob = root / "blobs" / f"{sha}.zip"
                if not blob.exists():
                    tmp = blob.with_suffix(".tmp")
                    tmp.write_bytes(got.raw)
                    os.replace(tmp, blob)
                prev = hashlib.sha256(json.dumps(receipts[-1], ensure_ascii=False, sort_keys=True).encode()).hexdigest() \
                    if receipts else None
                ok = eligible(races, acquired, rosters)
                _append(root / "receipts.jsonl", {
                    "day": day.isoformat(), "acquired_at": acquired.isoformat(), "requested_at": started.isoformat(),
                    "raw_sha256": sha, "name": got.name, "content_length": got.content_length,
                    "last_modified": got.last_modified.isoformat() if got.last_modified else None,
                    "races": sorted(races), "eligible": ok, "trigger": need, "prev_receipt_sha": prev})
                attempt.update(result="STORED", new_eligible=sorted(set(ok) - have))
    except JrdbNotFound:
        attempt.update(result="NOT_PUBLISHED")
    except FetchRefused as error:
        attempt.update(result=f"REFUSED_{error.status_code}")
        if error.status_code in STOP_CODES:
            _append(stop, {"at": now_clock().astimezone(JST).isoformat(), "code": error.status_code})
    except JrdbStartupRefused as error:
        attempt.update(result=f"GATE_REFUSED:{getattr(error, 'code', type(error).__name__)}")
    except FetchError:
        attempt.update(result="FETCH_ERROR")
    except Exception as error:  # noqa: BLE001 — 資格情報・方針の拒否なども試行として残す(送っていない)
        attempt.update(result=f"ERROR:{type(error).__name__}")
    attempt["finished_at"] = now_clock().astimezone(JST).isoformat()
    _append(root / "attempts.jsonl", attempt)
    return {"result": attempt["result"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    print(json.dumps(tick(send=parser.parse_args().send), ensure_ascii=False))


if __name__ == "__main__":
    main()
