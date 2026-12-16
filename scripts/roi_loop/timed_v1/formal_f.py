"""年末の確定版 SED(F = 2026 年最後の開催日)を 187 と同じ受領の形で 1 回だけ取り込む(rollover-2027.md §4・U1・2026-12-16 作成)。

  live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py check   2026-12-26,2026-12-27          # 送らない・何も書かない
  live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py capture 2026-12-26,2026-12-27 --approved U1
  live/.venv/bin/python scripts/roi_loop/timed_v1/formal_f.py verify  2026-12-26,2026-12-27          # 書いた受領を読み手の検査に通す

なぜ要るか: 187 の朝の処理(prepare_day)は、開催日の 08:55 までに「その日の 7 日前以前」の欠けた日を取る。F の確定版は
12-31(木)16:00 から出るので、187 が F を取れる最初は 2027-01-04 の朝になる。timed の 1-03 23:30 の前日の判断には間に合わない。

置き場と形は 187 と同じ(artifacts/source-adoption187/formal-sources/<日>/ の source.json・control.json・attempts/<回>/)。
187 の _capture_one と同じロック(<日>/source.lock)を取り、source.json があれば取らない。1-04 の朝に 187 は、ここで書いた
source.json を自分の検査(_source_replay)で読む(219 第 2 段 a の後)。どちらが先でも、同じ日に GET は 1 回だけになる。

- GET の直前に control を「STARTED・attempts+1」にして同期して書く(落ちても同じ回をもう一度送らない。187 も再送しない)。
- 404 は NOT_PUBLISHED、詳細(前半・後半 3F)の無い速報は NOT_PUBLISHED_DETAIL(どちらも後でもう一度取れる)。
- 供給元の拒否(401・403・429・503)とゲートの拒否は 187 と同じく TERMINAL(もう送らない)。
- 封をする前の検査(187 の _capture_locked の検査に加えて):
  - DB の出走馬(レース×馬番)と DB のレースがすべて SED にある(timed の history_check と同じ照合)。
  - その日の行を持つ一番新しい 184 の朝の履歴があれば、187 の facts_from_sed で全頭が SED にある。
  - 検査に落ちたら source.json は書かず NOT_PUBLISHED_DETAIL(理由つき)にする。TERMINAL にはしない
    (DB の取り込みが遅れているだけのことがあり、187 の 1-04 の朝の取り直しを塞がない)。
- 条件: 送る前に、F のすべての日で確定版の時刻を過ぎている・今日が開催日でない・`--approved U1`・資格情報は表示しない。
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
JST = dt.timezone(dt.timedelta(hours=9))
FORMAL = ROOT / "artifacts/source-adoption187/formal-sources"
POLICY = ROOT / "config/source-operations.json"
RUN_LOG = ROOT / "artifacts/roi_loop/timed-v1/formal-f"
HOLD = RUN_LOG / "hold"  # 検査の前の原本(limited の raw_union・daily が拾う attempts/ の外)
CALENDAR = ROOT / "config/source-exclusive-model180.json"
FIRST_2027 = dt.date(2027, 1, 4)
SENDABLE = {"READY", "NOT_PUBLISHED", "NOT_PUBLISHED_DETAIL"}
F_DAYS = {dt.date(2026, 12, 26), dt.date(2026, 12, 27)}  # 公式の暦(model180 の official_calendar)で 2026 年最後の 2 日
#: 219 第 2 段 a の crossing が前提にする past.py のバイトと、その置き換え(scripts/rollover219/crossing.patch と同じ)
PAST_SHA = "925d50aee576ff94fc2af4bb842d03bce5665ced6b36fdfd80780de1d73d37e9"
YEAR_LINE = ("        and day.year == target_day.year\n", "        and BASE_THROUGH < day\n")


class Refused(Exception):
    """送らない(何も変えていない)。"""


def _p():
    import scripts.jrdb_production187.past as P
    return P


def _run():
    """timed の本番の run.py(読むだけ。DB の照合と受領の検査の部品)。"""
    sys.path.insert(0, str(HERE))
    import run as R
    return R


def formal_from(day: dt.date) -> dt.datetime:
    from horseracing_scrape.jrdb.files import SED_FORMAL_WEEKDAY
    offset = (SED_FORMAL_WEEKDAY - day.weekday()) % 7 or 7
    return dt.datetime.combine(day + dt.timedelta(days=offset), dt.time(16, 0), tzinfo=JST)


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def calendar() -> dict[str, list]:
    c = json.loads(CALENDAR.read_text())["official_calendar"]
    assert c["status"] == "OFFICIAL_CALENDAR_VERIFIED" and c["source"] == "jra_official"
    return c["venues_by_day"]


class Env:
    """外とのやりとり(時計・DB・取得器・184 の履歴)。予行とテストで差し替える。"""

    formal = FORMAL
    hold = HOLD
    approved = False  # capture の --approved U1 で True

    def now(self) -> dt.datetime:
        return _utc_now()

    def race_day(self, day: dt.date) -> bool:
        """公式の暦か DB のどちらかで開催日なら開催日。読めなければ開催日として扱う(送らない)。"""
        try:
            if day.isoformat() in calendar():
                return True
        except Exception:  # noqa: BLE001
            return True
        try:
            import psycopg
            R = _run()
            with psycopg.connect(R.ST.DSN) as con, con.cursor() as cur:
                cur.execute("select count(*) from races where race_date = %s", (day,))
                return cur.fetchone()[0] > 0
        except Exception:  # noqa: BLE001
            return True  # 読めなければ開催日として扱う(送らない)

    def db_rows(self, day: dt.date):
        return _run().db_history(day, day)

    def native(self, day: dt.date):
        """その日の行を持つ一番新しい 184 の朝の履歴(187 の native と同じもの)の、その日の行。無ければ None。"""
        import pandas as pd
        runs = sorted((ROOT / "artifacts/jrdb-morning184/runs").glob("*/morning/history/*/raw.parquet"), reverse=True)
        for path in runs[:6]:
            raw = pd.read_parquet(path)
            sel = raw.loc[pd.to_datetime(raw.race_date).dt.date.eq(day)]
            if len(sel):
                return sel.copy(), str(path)
        return None, None

    @contextlib.contextmanager
    def fetcher(self):
        from horseracing_scrape.jrdb.request_gate import RequestGate
        from scripts.jrdb179_forward.capture import _credentials, _fetcher, _quiet_http_logs
        startup, env = _credentials(POLICY, _utc_now)
        gate = RequestGate(ROOT / "artifacts/jrdb/control", POLICY, owner_root=ROOT, clock=_utc_now, env=env)
        with _quiet_http_logs(), _fetcher(startup, gate, _utc_now, lambda _url: None) as active:
            yield active


def _control(env: Env, day: dt.date) -> dict:
    from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single
    P = _p()
    path = env.formal / day.isoformat() / "control.json"
    if path.exists():
        return P.sealed(P.read(path), "control_sha")
    return {"kind": "SED", "source_day": day.isoformat(), "source_url_sha256": source_url_sha256(url_single("SED", day)),
            "attempts": 0, "status": "READY"}


def check(env: Env, days: list[dt.date], sending: bool = False) -> dict:
    """送れるか(送らない)。sending=True なら条件を満たさないとき Refused。"""
    now = env.now()
    local = now.astimezone(JST)
    out = {"now": local.isoformat(timespec="seconds"), "days": {}}
    problems = []
    if env.race_day(local.date()):
        problems.append(f"RACE_DAY_TODAY:{local.date()}")
    for d in days:
        f = formal_from(d)
        info = {"formal_from": f.isoformat(timespec="minutes"), "db_rows": None}
        if local < f:
            problems.append(f"NOT_FORMAL_YET:{d}")
        if d.year != 2026 or not env.race_day(d):
            problems.append(f"NOT_A_2026_RACE_DAY:{d}")
        try:
            rows = env.db_rows(d)
            info["db_rows"] = int(len(rows))
            if rows.empty:
                problems.append(f"DB_ROWS_MISSING:{d}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"DB_UNREADABLE:{d}:{type(e).__name__}")
        target = env.formal / d.isoformat()
        info["source"] = (target / "source.json").exists()
        if not info["source"]:
            c = _control(env, d)
            info["control"] = {k: c.get(k) for k in ("status", "attempts", "reason")}
            if c["status"] not in SENDABLE or c["attempts"] >= 4:
                problems.append(f"CONTROL_NOT_SENDABLE:{d}:{c['status']}:{c['attempts']}")
        out["days"][d.isoformat()] = info
    out["problems"] = problems
    if sending and problems:
        raise Refused(";".join(problems))
    return out


def send_ok(env: Env, day: dt.date) -> None:
    """送る直前の再確認(実際の時計): F の日だけ・承認あり・確定版の時刻の後・今日は開催日でない・取得が止められていない。"""
    P = _p()
    now = env.now()
    P.require(day in getattr(env, "f_days", F_DAYS), "F_ONLY")
    P.require(env.approved is True, "F_APPROVAL_REQUIRED")
    P.require(now >= formal_from(day), "PAST_FORMAL_NOT_YET_AVAILABLE")
    P.require(not env.race_day(now.astimezone(JST).date()), "F_TODAY_IS_RACE_DAY")
    pol = json.loads(POLICY.read_text())
    P.require(pol.get("jrdb_enabled") is True and pol.get("collection_paused") is not True, "F_COLLECTION_POLICY_REFUSED")


def preseal(env: Env, day: dt.date, member: Path, decoded) -> list[str]:
    """封をする前の検査(DB・公式の暦・184 の履歴との照合)。理由の一覧(空なら合格)。
    DB の出走馬 ⊆ SED(timed の history_check と同じ向き)に加え、逆向き(SED のレース = DB のレース・SED の馬番 ⊆ DB の出馬)と、
    DB の開催場の数 = 公式の暦の開催場の数も見る(DB が一部しか無いのに通るのを防ぐ)。"""
    R = _run()
    bad = []
    db = env.db_rows(day)
    s = R.D.read_sed_facts([(day, member)])
    if db.empty:
        bad.append("DB_ROWS_MISSING")
    else:
        st = db[db.entry_status == "started"]
        want = set(zip(st.race_id, st.horse_number.astype(int)))
        have = set(zip(s.race_id, s.horse_number.astype(int)))
        miss = (want - have) | {(r, -1) for r in set(db.race_id) - set(s.race_id)}
        if miss:
            bad.append(f"DB_NOT_IN_SED:{len(miss)}/{len(want)}")
        extra = (have - set(zip(db.race_id, db.horse_number.astype(int)))) | {(r, -1) for r in set(s.race_id) - set(db.race_id)}
        if extra:
            bad.append(f"SED_NOT_IN_DB:{len(extra)}")  # DB の取り込みが足りない(SED を取り直すのでなく DB を待つ)
        try:
            venues = calendar().get(day.isoformat())
            have_v = sorted(set(db.race_id.astype(str).str[4:6]))  # race_id = 年 4 桁・場 2 桁・回・日・R
            if venues is not None and have_v != sorted(venues):
                bad.append(f"DB_VENUES:{have_v}!={sorted(venues)}")
        except Exception as e:  # noqa: BLE001
            bad.append(f"CALENDAR_UNREADABLE:{type(e).__name__}")
    native, _src = env.native(day)
    if native is not None:
        facts = _p().facts_from_sed(native, decoded)
        if not facts.source_exists.all():
            bad.append(f"NATIVE_NOT_IN_SED:{int((~facts.source_exists).sum())}")
    return bad


def capture_one(env: Env, day: dt.date, fetcher) -> dict:
    """1 日分。187 の _capture_one・_capture_locked と同じ受領・同じ control の遷移。"""
    from horseracing_scrape.fetch import FetchRefused
    from horseracing_scrape.jrdb.errors import JrdbNotFound
    from horseracing_scrape.jrdb.fetch import source_url_sha256, url_single
    from horseracing_scrape.jrdb.files import sed_edition
    from horseracing_scrape.jrdb.request_gate import GateRefused
    import pandas as pd
    P = _p()
    C = P.C
    target = env.formal / day.isoformat()
    with C.lock(target / "source.lock"):
        if (target / "source.json").exists():
            return {"day": day.isoformat(), "status": "ALREADY_CAPTURED", "sent": 0}
        item = _control(env, day)
        P.require(item["kind"] == "SED" and item["source_day"] == day.isoformat()
                  and item["source_url_sha256"] == source_url_sha256(url_single("SED", day))
                  and type(item["attempts"]) is int and 0 <= item["attempts"] < 4
                  and item["status"] in SENDABLE and (item["status"] != "READY" or item["attempts"] == 0),
                  "F_CONTROL_NOT_SENDABLE")
        send_ok(env, day)
        url = url_single("SED", day)
        times = []
        original = getattr(fetcher, "_before_send", None)

        def before_send(actual):
            P.require(actual == url and not times, "PAST_UNREGISTERED_OR_REPEATED_SEND")
            send_ok(env, day)  # 間隔の待ちの後にもう一度
            now = env.now()
            P.require(sed_edition(day, now) == "formal", "PAST_FORMAL_NOT_YET_AVAILABLE")
            if original is not None:
                original(actual)
            item.update(attempts=item["attempts"] + 1, status="STARTED", requested_at=now.isoformat())
            item.pop("reason", None)
            P._save_source_control(target, item)  # 送る前に同期して書く(落ちても同じ回を送り直さない)
            times.append(now)

        fetcher._before_send = before_send
        count = fetcher.requests_sent
        result = {"day": day.isoformat()}
        try:
            response = fetcher.get(url)
            P.require(len(times) == 1 and fetcher.requests_sent - count == 1, "PAST_EXACTLY_ONE_GET_REQUIRED")
            P.require(response is not None and response.url_sha256 == source_url_sha256(url), "PAST_RESPONSE_ENDPOINT_DIFFERS")
            attempt = f"{env.now().astimezone(JST).date().isoformat()}-{item['attempts']}"
            # 検査の前は attempts/ の外に置く(raw_union・daily は attempts/ の最後の回の SED を確定版として読むため)
            held = P.ArtifactStore(env.hold / day.isoformat() / attempt)
            held.write_bytes("archive.zip", response.raw)
            member = P._unpack_sed(response.raw, response.name, day)
            held_member = held.write_bytes(f"SED{day:%y%m%d}.txt", member)
            processed = env.now()
            fetched = P.aware_utc(response.fetched_at)
            P.require(times[0] <= fetched <= processed and sed_edition(day, fetched) == "formal", "PAST_FORMAL_FETCH_TIMING_INVALID")
            decoded = P.decode_sed(member, day)
            details = (pd.to_numeric(decoded.first_3f, errors="coerce").gt(0).any()
                       and pd.to_numeric(decoded.last_3f, errors="coerce").gt(0).any())
            bad = [] if details else ["PAST_FORMAL_DETAIL_UNAVAILABLE"]
            bad = bad or preseal(env, day, held_member, decoded)
            if bad:
                reason = ";".join(bad)[:300]
                held.write_json("capture.json", {"day": day.isoformat(), "reason": reason, "member_sha": P.file_sha(held_member),
                                                 "fetched_at": fetched.isoformat()})
                item.update(status="NOT_PUBLISHED_DETAIL", reason=reason)
                return {**result, "status": "NOT_SEALED", "reason": reason, "sent": 1}
            # 検査に通ったものだけを 187 と同じ場所・同じ形で置き、最後に source.json で封をする
            store = P.ArtifactStore(target / f"attempts/{attempt}")
            archive = store.write_bytes("archive.zip", response.raw)
            member_path = store.write_bytes(f"SED{day:%y%m%d}.txt", member)
            doc = {"status": "CAPTURED_FORMAL_NATIVE_SED", "kind": "SED", "source": "jrdb", "schema_sha": P.SCHEMA_SHA,
                   "data_date": day.isoformat(), "archive_name": response.name, "source_url_sha256": response.url_sha256,
                   "requested_at": times[0].isoformat(), "fetched_at": fetched.isoformat(), "processed_at": processed.isoformat(),
                   "archive_path": str(archive), "archive_sha": P.file_sha(archive),
                   "member_path": str(member_path), "member_sha": P.file_sha(member_path)}
            doc["receipt_sha"] = P.identity_sha(doc)
            path = target / "source.json"
            C.write(path, doc, immutable=True)
            item.update(status="CAPTURED", source_path=str(path), source_file_sha=P.file_sha(path))
            return {**result, "status": "CAPTURED", "receipt_sha": doc["receipt_sha"], "member_sha": doc["member_sha"], "sent": 1}
        except JrdbNotFound:
            item.update(status="NOT_PUBLISHED")
            return {**result, "status": "NOT_PUBLISHED", "sent": len(times)}
        except (FetchRefused, GateRefused):
            item.update(status="TERMINAL", reason="PAST_SUPPLIER_REFUSED")
            return {**result, "status": "TERMINAL", "reason": "PAST_SUPPLIER_REFUSED", "sent": len(times)}
        except Exception as e:  # noqa: BLE001
            if not times:  # 送っていない(条件で止まった)なら control は元のまま
                raise
            item.update(status="TERMINAL", reason="PAST_CAPTURE_UNCONFIRMED")
            return {**result, "status": "TERMINAL", "reason": f"PAST_CAPTURE_UNCONFIRMED:{type(e).__name__}:{str(e)[:120]}", "sent": 1}
        finally:
            fetcher._before_send = original
            if times:
                P._save_source_control(target, item)


def crossing_replay():
    """187 の _source_replay を、219 第 2 段 a の crossing と同じ置き換え(年の一致 → BASE_THROUGH < day)をした
    メモリ上の写しで返す(検査だけに使う)。past.py が crossing の前提のバイトでなければ止める。"""
    raw = (ROOT / "scripts/jrdb_production187/past.py").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PAST_SHA, "past.py is not the bytes crossing219 is defined against"
    src = raw.decode()
    assert src.count(YEAR_LINE[0]) == 1, "past.py changed"
    spec = importlib.util.spec_from_loader("scripts.jrdb_production187.past_crossing_check", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "scripts.jrdb_production187"
    mod.__file__ = str(ROOT / "scripts/jrdb_production187/past.py")
    exec(compile(src.replace(*YEAR_LINE), mod.__file__, "exec"), mod.__dict__)  # noqa: S102
    return mod._source_replay


def verify(env: Env, days: list[dt.date], target_day: dt.date = FIRST_2027, replay=None) -> dict:
    """書いた受領を読み手の検査に通す: timed の formal_receipt・187 の _source_replay(年をまたぐ写し)・limited の raw_union。"""
    R = _run()
    replay = replay or crossing_replay()
    out = {}
    for d in days:
        path = env.formal / d.isoformat() / "source.json"
        r = {"source": path.exists()}
        if path.exists():
            doc = json.loads(path.read_text())
            try:
                rec = R.formal_receipt(d, env.now())
                r["timed"] = bool(rec and rec["sha256"] == doc["member_sha"])
            except Exception as e:  # noqa: BLE001
                r["timed"] = f"{type(e).__name__}:{str(e)[:120]}"
            # limited(raw_union)と daily は attempts/ の最後の回を読む: それが封をした受領の中身であること
            picked = [p for p in sorted((env.formal / d.isoformat() / "attempts").iterdir(), reverse=True) if list(p.glob("SED*.txt"))]
            first = sorted(picked[0].glob("SED*.txt"))[0] if picked else None
            r["limited_daily"] = bool(first and hashlib.sha256(first.read_bytes()).hexdigest() == doc["member_sha"])
            native, src = env.native(d)
            if native is None:
                r["p187"] = "no_native_yet"  # 187 の履歴にその日の行がまだ無い(1-04 の朝の履歴で入る)
            else:
                try:
                    replay(path, native, env.now, target_day)
                    r["p187"] = True
                except Exception as e:  # noqa: BLE001
                    r["p187"] = f"{type(e).__name__}:{str(e)[:120]}"
        out[d.isoformat()] = r
    return out


def capture(env: Env, days: list[dt.date]) -> dict:
    pre = check(env, days, sending=True)
    results = []
    todo = [d for d in days if not (env.formal / d.isoformat() / "source.json").exists()]
    if todo:
        with env.fetcher() as f:
            for d in todo:
                results.append(capture_one(env, d, f))
                if results[-1]["status"] == "TERMINAL":
                    break  # 拒否されたら残りも送らない
    res = {"pre": pre, "results": results, "verify": verify(env, days)}
    RUN_LOG.mkdir(parents=True, exist_ok=True)
    stamp = env.now().astimezone(JST).strftime("%Y%m%dT%H%M%S")
    (RUN_LOG / f"{stamp}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str) + "\n")
    return res


def _days(arg: str) -> list[dt.date]:
    return sorted(dt.date.fromisoformat(x) for x in arg.split(","))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in {"check", "capture", "verify"}:
        raise SystemExit(__doc__)
    cmd, days = sys.argv[1], _days(sys.argv[2])
    e = Env()
    try:
        if cmd == "check":
            print(json.dumps(check(e, days), ensure_ascii=False, default=str))
        elif cmd == "verify":
            print(json.dumps(verify(e, days), ensure_ascii=False, default=str))
        else:
            if sys.argv[3:5] != ["--approved", "U1"]:
                raise Refused("APPROVAL_FLAG_REQUIRED(--approved U1)")
            if set(days) != F_DAYS:
                raise Refused(f"F_ONLY:{days}")
            e.approved = True
            print(json.dumps(capture(e, days), ensure_ascii=False, default=str))
    except Refused as ex:
        raise SystemExit(f"REFUSED:{ex}") from None
