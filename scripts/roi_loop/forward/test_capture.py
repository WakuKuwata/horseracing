"""forward-v1 の TYB 自前取得(live/.venv/bin/python -m pytest -q scripts/roi_loop/forward/test_capture.py)。

ネットワークも本番の設定も使わない: 送る部分は偽の fetcher・偽の共有ロックで置き換える。
"""
import datetime as dt
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scripts.roi_loop.forward import capture as C  # noqa: E402

JST = C.JST
DAY = dt.date(2026, 12, 19)
RID = "202606050101"
KEY = b"06265101"


def at(hh, mm, ss=0):
    return dt.datetime.combine(DAY, dt.time(hh, mm, ss), tzinfo=JST)


def record(num, odds, taken, post, cancelled=False):
    d = bytearray(b" " * 126)
    d[0:8] = KEY
    d[8:10] = f"{num:2d}".encode()
    d[47:48] = b"1" if cancelled else b"0"
    if odds is not None:
        d[72:78] = f"{odds:6.1f}".encode()
    if taken is not None:
        d[84:88] = taken.encode()
    d[99:103] = post.encode()
    return bytes(d) + b"\r\n"


def tyb_zip(rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("TYB261219.txt", b"".join(record(*r) for r in rows))
    return buf.getvalue()


FULL = [(1, 2.5, "0942", "1000"), (2, 6.0, "0942", "1000"), (3, 11.0, "0942", "1000")]


# ---------- 送るかどうか ----------
def test_plan_window_bounds():
    posts = {RID: at(10, 0)}
    assert C.plan(at(9, 47, 30), posts, set(), [])[0] == "NOTHING_DUE"  # 12.5 分前
    assert C.plan(at(9, 50), posts, set(), [])[0] == "SEND"  # 10 分前
    assert C.plan(at(9, 56, 50), posts, set(), [])[0] == "NOTHING_DUE"  # 3.17 分前 < 3.25
    assert C.plan(at(9, 50), posts, {RID}, [])[0] == "NOTHING_DUE"  # 使える版をもう持っている


def test_plan_leaves_production_slots_free():
    posts = {RID: at(10, 0), "202605050101": at(9, 55)}  # もう一方は 5 分前 = 本番の予測
    assert C.plan(at(9, 50), posts, set(), [])[0] == "PRODUCTION_SLOT"
    posts = {RID: at(10, 0), "202605050101": at(10, 5)}  # 15 分前
    assert C.plan(at(9, 50), posts, set(), [])[0] == "PRODUCTION_SLOT"
    assert C.plan(at(9, 55, 30), {RID: at(10, 0)}, set(), [])[0] == "PRODUCTION_SLOT"  # 自分の 4.5 分前


def test_plan_interval_and_cap_count_requests():
    posts = {RID: at(10, 0)}
    recent = [{"started_at": at(9, 49, 30).isoformat(), "requests": 1}]
    assert C.plan(at(9, 50), posts, set(), recent)[0] == "OWN_INTERVAL"
    many = [{"started_at": at(8, 0).isoformat(), "requests": 1}] * C.MAX_PER_DAY
    assert C.plan(at(9, 50), posts, set(), many)[0] == "DAILY_CAP"
    skipped = [{"started_at": at(8, 0).isoformat(), "requests": 0}] * C.MAX_PER_DAY  # 送っていない試行は数えない
    assert C.plan(at(9, 50), posts, set(), skipped)[0] == "SEND"
    assert C.plan(at(9, 50), {}, set(), [])[0] == "NO_REGISTERED_POSTS"


# ---------- 判断に使える版か ----------
def test_eligible_requires_all_live_odds_and_taken_window():
    races = C.parse(tyb_zip(FULL), DAY)
    assert C.eligible(races, at(9, 50)) == [RID]
    assert C.eligible(races, at(9, 57, 30)) == []  # 受領が 2.5 分前
    partial = C.parse(tyb_zip(FULL[:2] + [(3, None, None, "1000")]), DAY)
    assert C.eligible(partial, at(9, 50)) == []  # 1 頭のオッズが未掲載
    scratched = C.parse(tyb_zip(FULL[:2] + [(3, None, None, "1000", True)]), DAY)
    assert C.eligible(scratched, at(9, 50)) == [RID]  # 取消は外して続ける
    stale = C.parse(tyb_zip([(n, o, "0920", p) for n, o, _t, p in FULL]), DAY)
    assert C.eligible(stale, at(9, 50)) == []  # オッズが 40 分前
    two = C.parse(tyb_zip(FULL[:2]), DAY)
    assert C.eligible(two, at(9, 50), {RID: {1, 2, 3}}) == []  # 馬が欠けた版では止めない
    assert C.eligible(races, at(9, 50), {RID: {1, 2, 3}}) == [RID]


# ---------- 送る部分(偽の fetcher) ----------
class FakeFetcher:
    bodies: list = []
    calls = 0

    def __init__(self, **kw):
        self.clock = kw["clock"]

    def get(self, url, known=None):
        assert known is None  # HEAD は使わない
        FakeFetcher.calls += 1
        body = FakeFetcher.bodies.pop(0)
        if isinstance(body, Exception):
            raise body
        return SimpleNamespace(raw=body, fetched_at=self.clock(), name="TYB261219.zip",
                               last_modified=None, content_length=len(body))


@pytest.fixture
def sender(monkeypatch, tmp_path):
    import horseracing_scrape.jrdb.fetch as F
    import horseracing_scrape.jrdb.request_gate as G
    import scripts.jrdb179_forward.capture as K
    import scripts.jrdb_archive200.runner as R

    monkeypatch.setattr(F, "JrdbFetcher", FakeFetcher)
    monkeypatch.setattr(G, "RequestGate", lambda *a, **k: None)
    monkeypatch.setattr(K, "_credentials", lambda p, c: (SimpleNamespace(credentials=None, interval_s=5.0), {}))
    monkeypatch.setattr(R, "allow_policy", lambda p: None)
    FakeFetcher.calls = 0
    root = tmp_path / DAY.isoformat()
    (root / "blobs").mkdir(parents=True)
    settings = {"policy_path": str(tmp_path / "policy.json")}
    config = {"official_calendar": {"venues_by_day": {DAY.isoformat(): ["06"]}}}

    def run(now, bodies, posts=None):
        FakeFetcher.bodies = list(bodies)
        receipts, attempts = C._lines(root / "receipts.jsonl"), C._lines(root / "attempts.jsonl")
        have = {r for x in receipts for r in x["eligible"]}
        return C._send(DAY, root, receipts, attempts, [RID], posts or {RID: at(10, 0)}, have, settings, config,
                       lambda: now, tmp_path / "STOP", {RID: {1, 2, 3}})

    return run, root, tmp_path


def test_send_stores_changed_versions_with_chain(sender):
    run, root, _ = sender
    early = tyb_zip(FULL[:2])
    assert run(at(9, 48), [early]) == {"result": "STORED"}
    assert run(at(9, 49, 30), [early]) == {"result": "UNCHANGED"}
    assert run(at(9, 51), [tyb_zip(FULL)]) == {"result": "STORED"}
    rec = C._lines(root / "receipts.jsonl")
    assert [r["eligible"] for r in rec] == [[], [RID]]
    assert rec[0]["prev_receipt_sha"] is None and rec[1]["prev_receipt_sha"]
    assert rec[1]["acquired_at"] == at(9, 51).isoformat()
    att = C._lines(root / "attempts.jsonl")
    assert [a["requests"] for a in att] == [1, 1, 1] and FakeFetcher.calls == 3


def test_send_rechecks_slot_and_stops_on_refusal(sender):
    run, root, tmp = sender
    # 送る直前に別レースの 5 分前に入っている → 送らない
    assert run(at(9, 50), [], posts={RID: at(10, 0), "202605050101": at(9, 55)}) == {"result": "SKIPPED_AT_SEND:PRODUCTION_SLOT"}
    assert FakeFetcher.calls == 0
    from horseracing_scrape.fetch import FetchRefused

    assert run(at(9, 52), [FetchRefused(403, "x")]) == {"result": "REFUSED_403"}
    assert (tmp / "STOP").exists()
    assert run(at(9, 53), [b"not a zip"])["result"].startswith("BODY_INVALID")
    assert not C._lines(root / "receipts.jsonl")


def test_decide_reads_own_receipts_and_checks_chain(sender):
    import decide as X

    run, root, tmp = sender
    run(at(9, 51), [tyb_zip(FULL)])
    v = X.own_versions(DAY, tmp)
    assert len(v) == 1 and v[0]["variant"] == "own" and v[0]["acquired_at"] == at(9, 51)
    t = X.read_version(v[0], DAY)
    assert X.pick([(v[0], t)], RID, {1, 2, 3})[2] == "OK"
    lines = (root / "receipts.jsonl").read_text().splitlines()
    (root / "receipts.jsonl").write_text(lines[0].replace('"prev_receipt_sha": null', '"prev_receipt_sha": "x"') + "\n")
    with pytest.raises(Exception, match="OWN_TYB_RECEIPT_CHAIN_BROKEN"):
        X.own_versions(DAY, tmp)
