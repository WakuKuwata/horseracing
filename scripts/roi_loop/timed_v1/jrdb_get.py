"""timed-v1 の JRDB 日別ファイルの取得(前日 19:00〜23:25)。run.py が live/.venv の python で起動する
(training/.venv には httpx と取得部品が無い)。利用者の承認の後に config.json の fetch で有効化する。

  live/.venv/bin/python scripts/roi_loop/timed_v1/jrdb_get.py 2026-12-19 KYI:2026-12-19,SED:2026-12-12 <out> <now ISO>

(KYI・BAC・UKC は開催日の分、SED は過去走に入る 7 日前の分。保存先と記録は開催日のディレクトリ。)

- 中身は out/<日>/fetch/ にだけ置く(リポジトリへは送らない)。受領の記録は out/<日>/fetch.jsonl に追記する。
- 404(未公開)は次の回にもう一度。拒否(401・403・429・503)はライブラリの約束どおり再試行しない: その日はもう送らない。
- 資格情報は config/.env.jrdb から読み、表示も記録もしない。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JST = dt.timezone(dt.timedelta(hours=9))
CONFIG = Path(__file__).resolve().parent / "config.json"
WINDOW = (dt.time(19, 0), dt.time(23, 25))  # 前日の夜だけ(開催日 08:00〜19:00 の制限の外)


def allowed(now_real: dt.datetime, config: Path = CONFIG) -> bool:
    """利用者の承認(config.json の fetch)があり、実際の時計が前日の夜の窓の中のときだけ送る。"""
    try:
        ok = json.loads(config.read_text()).get("fetch") is True
    except (OSError, ValueError):
        return False
    t = now_real.astimezone(JST).time()
    return ok and WINDOW[0] <= t < WINDOW[1]


def formal_details(raw: bytes) -> bool:
    """確定版にだけある項目(前半 3F・後半 3F)が入っているか(取得に成功しても速報のままのことがある)。"""
    from horseracing_scrape.jrdb.decode import decode_field, split_records
    from horseracing_scrape.jrdb.layout import sed as SL
    fields = [f for f in SL.LAYOUT.fields if f.name in ("first_3f", "last_3f")]
    recs, bad, _ = split_records(raw, SL.LAYOUT.record_length - 2)
    return not bad and bool(recs) and len(fields) == 2 and all(
        any((decode_field(r, f, line) or 0) > 0 for line, _, r in recs) for f in fields)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def default_fetcher():
    from horseracing_scrape.jrdb.fetch import JrdbFetcher, credentials_from_env
    env = dict(os.environ)
    for line in (ROOT / "config/.env.jrdb").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return JrdbFetcher(credentials=credentials_from_env(env))


def fetch(day: dt.date, items: list[tuple[str, dt.date]], now: dt.datetime, out: Path, fetcher=None) -> list[dict]:
    from horseracing_scrape.jrdb.fetch import FetchRefused, JrdbNotFound, url_single
    fetcher = fetcher or default_fetcher()
    d = out / day.isoformat() / "fetch"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    log = out / day.isoformat() / "fetch.jsonl"
    rows = []
    for k, date in items:
        row = {"kind": k, "data_date": date.isoformat(), "at": now.isoformat(timespec="seconds")}
        stop = False
        try:
            got = fetcher.get(url_single(k, date, "zip"))
            with zipfile.ZipFile(io.BytesIO(got.raw)) as z:
                names = [n for n in z.namelist() if n.upper().startswith(k) and "_T" not in n.upper()]
                if len(names) != 1:
                    raise ValueError(f"FETCH_MEMBERS:{k}:{names}")
                body = z.read(names[0])
            if k == "SED":  # 確定版の時刻(翌週木曜 16:00 以降)と項目を満たさなければ成功にしない(次の回にもう一度)
                from horseracing_scrape.jrdb.files import sed_edition
                if sed_edition(date, got.fetched_at) != "formal" or not formal_details(body):
                    raise ValueError("SED_NOT_FORMAL")
            name = f"{k}{date:%y%m%d}.txt"
            tmp = d / f".{name}.tmp"
            tmp.write_bytes(body)
            os.replace(tmp, d / name)
            row.update(ok=True, sha256=hashlib.sha256(body).hexdigest(), zip_sha256=hashlib.sha256(got.raw).hexdigest(),
                       fetched_at=got.fetched_at.isoformat(), received_at=dt.datetime.now(JST).isoformat(timespec="seconds"))
        except FetchRefused as e:
            row.update(ok=False, blocked=True, error=f"FetchRefused:{e.status_code}", retry_after_s=e.retry_after_s)
            stop = True
        except JrdbNotFound:
            row.update(ok=False, error="not_published")
        except Exception as e:  # noqa: BLE001
            row.update(ok=False, error=f"{type(e).__name__}:{str(e)[:200]}")
        _append(log, row)
        rows.append(row)
        if stop:
            break
    return rows


if __name__ == "__main__":
    day, items, out, now = sys.argv[1:5]
    if not allowed(dt.datetime.now(JST)):
        sys.exit("REFUSED: config.json の fetch が true でない、または前日の夜(19:00〜23:25)の外")
    pairs = [(k, dt.date.fromisoformat(d)) for k, d in (x.split(":") for x in items.split(","))]
    r = fetch(dt.date.fromisoformat(day), pairs, dt.datetime.fromisoformat(now), Path(out))
    print(json.dumps([{k: v for k, v in x.items() if k in ("kind", "ok", "error")} for x in r], ensure_ascii=False))
