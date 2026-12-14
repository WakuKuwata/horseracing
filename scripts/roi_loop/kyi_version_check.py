"""KYI の版の確認(2026-12-14・利用者承認のうえ KYI 10 日分だけ取り直す)。

  live/.venv/bin/python scripts/roi_loop/kyi_version_check.py fetch    # JRDB から KYI の日別 zip を取り直す(1 回)
  live/.venv/bin/python scripts/roi_loop/kyi_version_check.py compare  # 当時の版と突き合わせる → docs/roi-loop-20261211/kyi-version-check.json

当時の版 = 発走前に自動取得が保存した zip(source-exclusive180 の ops / morning8、jrdb-morning184 の runs)。
後日の版 = 今回取り直した zip。研究で使った KYI(artifacts/jrdb/KYI)も後日にまとめて取ったものなので、
「配信の後に書き換えが入るか」をこの 10 日で確かめる。保存は artifacts の中だけ(JRDB の中身は push しない)。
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scrape" / "src"))
OUT = ROOT / "artifacts/roi_loop/kyi_version/refetched"
DOC = ROOT / "docs/roi-loop-20261211/kyi-version-check.json"
DAYS = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-28", "2026-11-29", "2026-11-30", "2026-12-05",
        "2026-12-06", "2026-12-12", "2026-12-13"]
RECORD = 1024  # KYI の 1 レコード(改行込み)


def _env() -> dict[str, str]:
    env = dict(os.environ)
    for line in (ROOT / "config/.env.jrdb").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def fetch() -> None:
    from horseracing_scrape.jrdb.fetch import JrdbFetcher, credentials_from_env, url_single

    OUT.mkdir(parents=True, exist_ok=True)
    os.chmod(OUT, 0o700)
    f = JrdbFetcher(credentials=credentials_from_env(_env()))
    for d in DAYS:
        day = dt.date.fromisoformat(d)
        path = OUT / f"KYI{day:%y%m%d}.zip"
        if path.exists():
            continue
        got = f.get(url_single("KYI", day, "zip"))
        path.write_bytes(got.raw)
        print(json.dumps({"day": d, "bytes": len(got.raw), "sha256": hashlib.sha256(got.raw).hexdigest(),
                          "fetched_at": got.fetched_at.isoformat(),
                          "last_modified": got.last_modified.isoformat() if got.last_modified else None}), flush=True)
    print(json.dumps({"requests_sent": f.requests_sent}))


def _body(zbytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zbytes)) as z:
        names = [n for n in z.namelist() if n.upper().startswith("KYI")]
        if len(names) != 1:
            raise SystemExit(f"KYI_MEMBERS {names}")
        return z.read(names[0])


def _records(body: bytes) -> dict[bytes, bytes]:
    lines = [ln for ln in body.split(b"\r\n") if ln]
    out = {}
    for ln in lines:
        key = ln[:10]  # 場・年・回・日・R・馬番
        if key in out:
            raise SystemExit("KYI_KEY_DUP")
        out[key] = ln
    return out


def compare() -> None:
    rep = []
    for d in DAYS:
        day = dt.date.fromisoformat(d)
        name = f"KYI{day:%y%m%d}.zip"
        later = OUT / name
        originals = sorted({p for base in ("artifacts/source-exclusive180", "artifacts/jrdb-morning184")
                            for p in (ROOT / base).rglob(name)})
        if not later.exists() or not originals:
            rep.append({"day": d, "status": "MISSING", "originals": len(originals)})
            continue
        lb = _body(later.read_bytes())
        lr = _records(lb)
        rows = []
        for o in originals:
            ob = _body(o.read_bytes())
            orr = _records(ob)
            common = set(orr) & set(lr)
            changed = [k for k in common if orr[k] != lr[k]]
            # 変わった桁(位置)を数える(中身は書かない)
            cols: dict[int, int] = {}
            for k in changed:
                a, b = orr[k], lr[k]
                for i in range(min(len(a), len(b))):
                    if a[i] != b[i]:
                        cols[i + 1] = cols.get(i + 1, 0) + 1
            rows.append({"original": str(o.relative_to(ROOT)).split("/")[1] + "/…/" + o.parent.parent.name,
                         "original_mtime": dt.datetime.fromtimestamp(o.stat().st_mtime).isoformat(timespec="minutes"),
                         "bytes_identical": ob == lb, "records_original": len(orr), "records_later": len(lr),
                         "only_original": len(set(orr) - set(lr)), "only_later": len(set(lr) - set(orr)),
                         "changed_records": len(changed),
                         "changed_byte_positions": dict(sorted(cols.items())[:40])})
        rep.append({"day": d, "later_sha256": hashlib.sha256(later.read_bytes()).hexdigest(), "versions": rows})
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "compare": compare}[sys.argv[1]]()
