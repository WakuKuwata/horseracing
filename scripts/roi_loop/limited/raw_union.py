"""2027 年以降の limited-v1 の学習表に使う、生データの合成保存庫(1 種 1 日 1 ファイル)を作る(2026-12-14 追加)。

  training/.venv/bin/python scripts/roi_loop/limited/raw_union.py build 2026-12-31 --out artifacts/roi_loop/limited/raw-2026

研究の保存庫(artifacts/jrdb)は SED が 2026-11-08、KYI・UKC が 11-15 で終わる。その後の日は、本番の推論経路
(forward/daily.py)と同じ出どころを同じ順で選ぶ。学習表と推論が同じ原本を読むようにするため。
- SED: 正式 SED(formal-sources/<日>/attempts/<最後の回>/)。推論の formal_sed_after_history と同じ。
- KYI・UKC: 朝のジョブの保存(morning8/<日>/jrdb-0800/members/)。推論の day_file と同じ。
- 上のどちらにも無い日だけ、archive200 の日次ファイル(受領記録+blob の sha 照合つき・zip と lzh)を展開して使う。
  SED は開催日から 4 日以上後に取得した版だけ(当日に取った版は正式 SED と違う。4〜9 日後の版は 2026-11-14〜12-06 の
  10 日すべてで正式 SED とバイト一致)。正式 SED は開催日の 7 日後に取得される。
- それでも無い日は、利用者の承認で JRDB から取り直した版(refetch/<種>/<日>/)。2026-12-12 の KYI がこれ
  (朝の取得が全滅し archive200 にも無かった。12/14 に 1 件取得・最終更新は 12/11 18:12 = 開催前日の公開版)。
同じ日に出どころが複数あれば中身をバイトで比べ、結果を manifest に残す(選ぶのは上の順。違いは manifest で確かめる)。
研究の保存庫の日はシンボリックリンク、ほかは実ファイルを置く。manifest.json に日ごとの出どころ・sha・比較の結果を書く。
完成の検査: 開催日(どれかの出どころに SED・KYI がある日)のすべてに 3 種がそろうこと。欠けは manifest の missing に出す。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
import new_info_study  # noqa: E402,F401  (scrape / training のパスを通す)
from scripts.jrdb_archive200 import candidate_sources  # noqa: E402

RESEARCH = ROOT / "artifacts/jrdb"
MORNING = ROOT / "artifacts/source-exclusive180/morning8"
FORMAL = ROOT / "artifacts/source-adoption187/formal-sources"
REFETCH = ROOT / "artifacts/roi_loop/limited/refetch"  # 利用者の承認で後から取り直した日(受領記録つき)
KINDS = ("SED", "KYI", "UKC")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _day(name: str) -> dt.date | None:
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(name, fmt).date()
        except ValueError:
            pass
    return None


def research_days(kind: str) -> dict[dt.date, Path]:
    out = {}
    for d in sorted((RESEARCH / kind).iterdir()):
        day = _day(d.name)
        if day is None:
            continue
        files = sorted(d.glob(f"{kind}*.txt"))  # 研究の raw_days と同じ(1 日 1 ファイル)
        if len(files) > 1 and kind == "SED":
            # 2026-11-07・08 は翌日版と 7 日後の再取得版がある。推論の raw_sed_days と同じく最後に取得した版(正式)
            files = sorted(files, key=lambda f: f.stat().st_mtime)[-1:]
        if len(files) != 1:
            raise SystemExit(f"RESEARCH_DAY_AMBIGUOUS:{kind}:{day}:{[f.name for f in files]}")
        out[day] = files[0]
    return out


def morning_file(kind: str, day: dt.date) -> Path | None:
    p = MORNING / day.isoformat() / "jrdb-0800/members" / f"{kind}{day:%y%m%d}.txt"
    return p if p.is_file() else None


def formal_sed(day: dt.date) -> Path | None:
    d = FORMAL / day.isoformat() / "attempts"
    if not d.is_dir():
        return None
    for a in sorted(d.iterdir(), reverse=True):  # 最後の取得回
        files = sorted(a.glob("SED*.txt"))
        if files:
            return files[0]
    return None


def archive_daily(start: dt.date, end: dt.date) -> dict[tuple[str, dt.date], list[tuple[bytes, dict]]]:
    """archive200 の日次ファイル(blob の sha は candidate_sources が照合する)。同じ中身は 1 つにまとめる。"""
    out: dict[tuple[str, dt.date], list[tuple[bytes, dict]]] = {}
    inc = lambda r: (r.get("variant") == "daily" and r.get("kind") in KINDS and r.get("day")  # noqa: E731
                     and str(r.get("name", "")).lower().endswith(".zip")  # lzh(夜の版)は読めない環境があるので zip だけ
                     and start.isoformat() <= r["day"] <= end.isoformat())
    def add(kind, day, raw, meta):
        got = out.setdefault((kind, day), [])
        if all(sha(r) != sha(raw) for r, _ in got):
            got.append((raw, meta))
    for receipt, members in candidate_sources.archive_members(ROOT, set(KINDS), lambda _: False, include=inc):
        for m in members:
            add(m.kind, m.day, m.raw, {"receipt_sha": receipt, "acquired_at": str(m.acquired_at), "format": "zip"})
    for kind, day, raw, meta in archive_lzh(start, end):
        add(kind, day, raw, meta)
    return out


def archive_lzh(start: dt.date, end: dt.date):
    """archive200 の lzh の日次ファイル。blob の sha と大きさを受領記録と照合し、bsdtar(libarchive)で 1 メンバーだけ展開する。"""
    folder = ROOT / "artifacts/jrdb-archive200/raw"
    for p in sorted((folder / "receipts").glob("*.json")):
        r = json.loads(p.read_text())
        if not (r.get("status") == "RAW_CAPTURED" and r.get("variant") == "daily" and r.get("kind") in KINDS
                and str(r.get("name", "")).lower().endswith(".lzh") and r.get("day")
                and start.isoformat() <= r["day"] <= end.isoformat()):
            continue
        blob = folder / "blobs/sha256" / r["raw_sha256"]
        body = blob.read_bytes()
        if sha(body) != r["raw_sha256"] or len(body) != r.get("bytes"):
            raise SystemExit(f"ARCHIVE_BLOB_MISMATCH:{p.name}")
        day = dt.date.fromisoformat(r["day"])
        want = f"{r['kind']}{day:%y%m%d}.txt"
        names = subprocess.run(["bsdtar", "-tf", str(blob)], capture_output=True, text=True, check=True).stdout.split()
        if want not in names or len(set(names)) != len(names):  # SED の lzh には SRB も同梱される
            raise SystemExit(f"ARCHIVE_LZH_MEMBERS:{p.name}:{names}")
        raw = subprocess.run(["bsdtar", "-xOf", str(blob), want], capture_output=True, check=True).stdout
        yield r["kind"], day, raw, {"receipt_sha": r["receipt_sha"], "acquired_at": r["acquired_at"], "format": "lzh"}


SED_MIN_LAG = dt.timedelta(days=4)


def build(end: dt.date, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    research = {k: research_days(k) for k in KINDS}
    after = min(max(research[k]) for k in KINDS) + dt.timedelta(days=1)
    arch = archive_daily(after, end)
    meeting = set()
    for k in ("SED", "KYI"):
        meeting |= {d for d in research[k] if after <= d <= end}
        meeting |= {d for (kk, d) in arch if kk == k}
    meeting |= {_day(p.name) for p in FORMAL.iterdir() if _day(p.name) and after <= _day(p.name) <= end} if FORMAL.is_dir() else set()
    meeting |= {_day(p.name) for p in MORNING.iterdir() if _day(p.name) and after <= _day(p.name) <= end
                and any(morning_file(k, _day(p.name)) for k in ("KYI", "UKC"))} if MORNING.is_dir() else set()
    man = {"end": str(end), "research_end": {k: str(max(research[k])) for k in KINDS}, "sed_min_lag_days": SED_MIN_LAG.days,
           "days": {}, "missing": [], "differs": []}
    for k in KINDS:
        for day, path in research[k].items():
            if day > end:
                continue
            dst = out / k / f"{day:%Y%m%d}" / path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(path)
    for day in sorted(meeting):
        row = {}
        for k in KINDS:
            if day in research[k]:
                row[k] = {"source": "research", "sha256": sha(research[k][day].read_bytes())}
                continue
            cands = []  # (名前, 中身, 出どころ)。先頭が採用
            if k == "SED" and (p := formal_sed(day)):
                cands.append((p.name, p.read_bytes(), {"source": "formal", "path": str(p.relative_to(ROOT))}))
            if k in ("KYI", "UKC") and (p := morning_file(k, day)):
                cands.append((p.name, p.read_bytes(), {"source": "morning8", "path": str(p.relative_to(ROOT))}))
            # archive200 の版が複数あるとき: KYI・UKC は取得のいちばん早い版(当日朝の版に近い・推論は朝の版を読む)。
            # SED はいちばん遅い版(開催日の朝に取った版は結果が入る前で、正式 SED と違う。5〜6 日後の版は正式とバイト一致)
            for raw, meta in sorted(arch.get((k, day), []), key=lambda x: x[1]["acquired_at"], reverse=(k == "SED")):
                cands.append((f"{k}{day:%y%m%d}.txt", raw, {"source": "archive200", **meta}))
            rf = REFETCH / k / f"{day:%Y%m%d}"
            if k != "SED" and rf.is_dir():
                rec = json.loads((rf / "receipt.json").read_text())
                body = (rf / f"{k}{day:%y%m%d}.txt").read_bytes()
                if sha(body) != rec["txt_sha256"]:
                    raise SystemExit(f"REFETCH_SHA_MISMATCH:{k}:{day}")
                cands.append((f"{k}{day:%y%m%d}.txt", body, {"source": "refetch", "fetched_at": rec["fetched_at"],
                                                             "last_modified": rec["last_modified"]}))
            if k == "SED":
                early = [c for c in cands if c[2]["source"] == "archive200"
                         and dt.datetime.fromisoformat(c[2]["acquired_at"]).date() < day + SED_MIN_LAG]
                cands = [c for c in cands if c not in early]
                if not cands and early:
                    row[k] = {"source": None, "note": "正式 SED も 4 日以上後の版も未着(当日に取った版は使わない)"}
                    man["missing"].append(f"{k}:{day}")
                    continue
            if not cands:
                row[k] = {"source": None}
                man["missing"].append(f"{k}:{day}")
                continue
            name, raw, meta = cands[0]
            others = [{"source": c[2]["source"], "same_bytes": sha(c[1]) == sha(raw)} for c in cands[1:]]
            if any(not o["same_bytes"] for o in others):
                man["differs"].append(f"{k}:{day}")
            dst = out / k / f"{day:%Y%m%d}" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            row[k] = {**meta, "sha256": sha(raw), "others": others}
        man["days"][str(day)] = row
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"days": len(man["days"]), "missing": man["missing"], "differs": man["differs"]}, ensure_ascii=False))
    return man


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build(dt.date.fromisoformat(a[1]), ROOT / a[a.index("--out") + 1])
