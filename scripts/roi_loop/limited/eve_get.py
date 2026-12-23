"""eve.py が足りないファイルを取る(前日の夜だけ・specs/242)。取得部品のある live/.venv で動かす。

  live/.venv/bin/python scripts/roi_loop/limited/eve_get.py 2027-01-05 CYB:2027-01-05,SED:2026-12-29,SKB:2026-12-29 <out>

- 送るのは eve-config.json の fetch が true で、実際の時計が 19:00〜23:25 のときだけ。1 ファイル 1 回で、断られたらその日はもう送らない。
- 中身は out/fetch/ にだけ置く(リポジトリへは送らない)。記録は out/<日>/fetch.jsonl。資格情報は表示も記録もしない。
- 成績(SED)は確定版だけを受け取り、流れ(SRB)の入った書庫ごと残す。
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "timed_v1"))
import jrdb_get as G  # noqa: E402

CONFIG = HERE / "eve-config.json"


def place(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def save(kind: str, day: dt.date, raw: bytes, fetched_at: dt.datetime, out: Path) -> None:
    """中身を確かめてから置く。"""
    text = f"{kind}{day:%y%m%d}.txt"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        if kind != "SED":
            if names != [text]:
                raise ValueError(f"MEMBERS:{kind}")
            return place(out / "fetch" / kind / f"{kind}{day:%y%m%d}.zip", raw)
        if names.count(text) != 1 or names.count(f"SRB{day:%y%m%d}.txt") != 1:
            raise ValueError("MEMBERS:SED")
        body = z.read(text)
    from horseracing_scrape.jrdb.files import sed_edition
    if sed_edition(day, fetched_at) != "formal" or not G.formal_details(body):
        raise ValueError("SED_NOT_FORMAL")
    d = out / "fetch/SED" / f"{day:%Y%m%d}"
    place(d / "archive.zip", raw)
    place(d / text, body)  # 成績のファイルがあれば書庫もある、の順で置く


def run(day: dt.date, items: list[tuple[str, dt.date]], out: Path, fetcher=None) -> list[dict]:
    from horseracing_scrape.jrdb.fetch import FetchRefused, JrdbNotFound, url_single
    fetcher, rows = fetcher or G.default_fetcher(), []
    for kind, date in items:
        row = {"kind": kind, "data_date": date.isoformat(), "at": dt.datetime.now(G.JST).isoformat(timespec="seconds"), "ok": False}
        try:
            got = fetcher.get(url_single(kind, date, "zip"))
            save(kind, date, got.raw, got.fetched_at, out)
            row.update(ok=True, zip_sha256=hashlib.sha256(got.raw).hexdigest())
        except FetchRefused as e:
            row.update(blocked=True, error=f"FetchRefused:{e.status_code}")
        except JrdbNotFound:
            row.update(error="not_published")
        except Exception as e:  # noqa: BLE001
            row.update(error=f"{type(e).__name__}:{str(e)[:200]}")
        G._append(out / day.isoformat() / "fetch.jsonl", row)
        rows.append(row)
        if row.get("blocked"):
            break
    return rows


if __name__ == "__main__":
    if not G.allowed(dt.datetime.now(G.JST), CONFIG):
        sys.exit("REFUSED: eve-config.json の fetch が true でない、または 19:00〜23:25 の外")
    pairs = [(k, dt.date.fromisoformat(d)) for k, d in (x.split(":") for x in sys.argv[2].split(","))]
    print(json.dumps(run(dt.date.fromisoformat(sys.argv[1]), pairs, Path(sys.argv[3])), ensure_ascii=False))
