"""過去走の「レースの流れ」の 18 列(第 14 回で合格)を、limited-v1 の学習表と当日の特徴に足す(specs/233-flow-correction)。

  training/.venv/bin/python scripts/roi_loop/limited/flow.py build 2027 --raw <合成保存庫> [--root 置き場]   # 学習表の側の 1 走 1 行(table.py build の後)
  training/.venv/bin/python scripts/roi_loop/limited/flow.py replay 2026-02-01 ... --year 2027 [--root 置き場]  # 当日の経路と学習表のビット照合

列の式は第 14 回の研究のコード(info_screen/srb.py)をそのまま呼ぶ。ここにあるのは、ファイルの選び方と、表と当日の継ぎ足しだけ。
- 使うのは予測年が FROM 以降の束だけ。2026 年の束も含む(2026-12-24・specs/246)。
- 成績(SED)は今の経路と同じファイルを選ぶ。流れ(SRB)は、その成績と同じ書庫に入っている版を使う(新しい取得は無い)。
  2026-11-08 までは研究の保存庫、その後は正式版の書庫 archive.zip。書庫の中の成績が、使う成績とバイトで同じことを確かめる。
- 学習表の終わりまでの 1 走 1 行(flow_rows.parquet)を束に置き、その sha を manifest に封入する。当日はその表を年の初めで切り、
  対象日の 7 日前までを SED・SRB から足して、同じ式で作り直す。
- 流れのファイルが欠ける日があれば、その日の朝は作らない(欠けたまま黙って点数を出さない)。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import years as Y  # noqa: E402

import live as L  # noqa: E402

D, J = L.D, L.J


def _research():
    """info_screen/srb.py を名前の衝突なしに読む(sys.modules に入るので lock の対象にもなる)。"""
    name = "roi_flow_srb"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "info_screen/srb.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


R = _research()
FROM = 2026  # この予測年の束から使う(2026-12-24 利用者決定で 2027 から前倒し・specs/246)
KEYS, COLS = R.KEYS, R.COLS
RAW_COLS = ["race_id", "horse_id", "race_date", "venue", "track", "distance", "finish", "rank4",
            "gap4", "lane", "move", "raw_shape", "ag_lane4", "ag_straight"]


def on(b: Y.Bundle) -> bool:
    return b.year >= FROM


def path(b: Y.Bundle) -> Path:
    return b.table / "flow_rows.parquet"


# ---------- ファイル ----------
def files(start: dt.date, end: dt.date) -> list[tuple[dt.date, Path]]:
    """今の当日の経路(daily.assemble・history_for)と同じ成績のファイル。"""
    out = D.raw_sed_days(start, min(end, D.HISTORY_END))
    return out + [(d, p) for d, p in D.formal_sed_after_history(end) if d >= start]


def pair(day: dt.date, sed: Path) -> tuple[bytes, bytes]:
    """その日の成績と流れの中身。"""
    body = sed.read_bytes()
    if day <= D.HISTORY_END:
        got = sorted((J.RAW / "SRB" / f"{day:%Y%m%d}").glob("SRB*.txt"), key=lambda f: f.stat().st_mtime)
        J.require(bool(got), f"FLOW_FILE_MISSING:{day}")
        return body, got[-1].read_bytes()
    z = sed.parent / "archive.zip"
    J.require(z.is_file(), f"FLOW_FILE_MISSING:{day}")
    with zipfile.ZipFile(z) as f:
        names = f.namelist()
        J.require(names.count(sed.name) == 1 and names.count(f"SRB{day:%y%m%d}.txt") == 1, f"FLOW_FILE_MISSING:{day}")
        J.require(f.read(sed.name) == body, f"FLOW_ARCHIVE_DIFFERS:{day}")
        return body, f.read(f"SRB{day:%y%m%d}.txt")


def records(kind: str, day: dt.date, body: bytes) -> list[bytes]:
    recs, rejected, _ = R.split_records(body, R.SIZE[kind])
    J.require(not rejected and bool(recs), f"{kind}_FRAMING:{day}")
    return [d for _l, _r, d in recs]


# ---------- 1 走 1 行 ----------
def day_rows(day: dt.date, sed: Path) -> pd.DataFrame:
    """srb.one_day をそのまま呼ぶ。読む中身だけ、上で選んだ版に差し替える。"""
    body = dict(zip(("SED", "SRB"), pair(day, sed), strict=True))
    keep = R._records
    R._records = lambda kind, _day: records(kind, day, body[kind])
    try:
        rows = R.one_day(f"{day:%Y%m%d}")
    finally:
        R._records = keep
    r = pd.DataFrame(rows).reindex(columns=RAW_COLS)
    r["race_date"] = pd.to_datetime(r.race_date).astype("datetime64[ns]")
    num = [c for c in RAW_COLS if c not in ("race_id", "horse_id", "race_date", "venue")]
    r[num] = r[num].astype(float)
    return r


def _order(r: pd.DataFrame) -> pd.DataFrame:
    J.require(not r.duplicated(KEYS).any(), "FLOW_KEYS_AMBIGUOUS")
    return r.sort_values(["race_date", "race_id", "horse_id"]).reset_index(drop=True)


def columns(target: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """target(race_id・horse_id・race_date)の行ごとに 18 列。行の並びは target と同じ。"""
    x = R.project(target, R.derive(_order(rows)))
    x[COLS] = x[COLS].astype("float32")
    return x


def build(b: Y.Bundle, raw: Path) -> None:
    """raw: 学習表に使った合成保存庫。その成績と同じ版を読んでいることを日ごとに確かめる。"""
    days = files(dt.date(1999, 1, 1), b.table_end)
    want = {p.name: p for p in (raw / "SED").iterdir() if p.name.isdigit() and p.name <= f"{b.table_end:%Y%m%d}"}
    J.require(sorted(want) == [f"{d:%Y%m%d}" for d, _ in days], "FLOW_DAYS_DIFFER_FROM_TABLE")
    for d, p in days:
        u = [*want[f"{d:%Y%m%d}"].glob("SED*.txt")]
        J.require(len(u) == 1 and (u[0].resolve() == p.resolve() or u[0].read_bytes() == p.read_bytes()), f"FLOW_SED_DIFFERS:{d}")
    with ProcessPoolExecutor(6) as ex:
        r = pd.concat(ex.map(day_rows, *zip(*days, strict=True), chunksize=40), ignore_index=True)
    r = _order(r)
    # 学習表の平地の完走は、すべて過去走の側にもある(障害と競走中止は第 14 回の決まりで過去走に数えない)
    h = pd.read_parquet(b.table / "horses.parquet", columns=[*KEYS, "track_type", "result_status"])
    h = h[h.track_type.isin(["芝", "ダ"]) & h.result_status.eq("finished")]
    J.require(pd.MultiIndex.from_frame(h[KEYS]).isin(pd.MultiIndex.from_frame(r[KEYS])).all(), "FLOW_ROWS_MISSING_FROM_TABLE")
    path(b).parent.mkdir(parents=True, exist_ok=True)
    r.to_parquet(path(b), index=False)
    print(json.dumps({"rows": len(r), "days": len(days), "last": str(r.race_date.max().date())}))


def table_columns(h: pd.DataFrame, b: Y.Bundle) -> pd.DataFrame:
    """学習表 h の行(並びはそのまま)の 18 列。"""
    x = columns(h, pd.read_parquet(path(b)))
    J.require(np.array_equal(x[KEYS].to_numpy(), h[KEYS].to_numpy()), "FLOW_ROW_ORDER")
    return x[COLS]


# ---------- 当日 ----------
def seal(b: Y.Bundle) -> dict:
    """manifest に封入する中身。"""
    return {"from": FROM, "columns": COLS, "rows_sha256": hashlib.sha256(path(b).read_bytes()).hexdigest(),
            "evidence": "docs/roi-loop-20261211/r14.json(REPLACE)"}


def plain(r: pd.DataFrame) -> pd.DataFrame:
    """文字の列の型を object にそろえる。足す走がまだ 1 日も無い年初は、読んだ表の型のままで当日の特徴と結合できないため。"""
    return r.astype({c: object for c in r.columns if isinstance(r[c].dtype, pd.StringDtype)})


def attach(feats: pd.DataFrame, day: dt.date, b: Y.Bundle, want: dict, cut: dt.date | None = None) -> tuple[pd.DataFrame, dict]:
    """当日の特徴に 18 列を足す。want は manifest の flow。cut は学習表を切る日(既定は束の年の 1/1)。"""
    J.require(want["columns"] == COLS and hashlib.sha256(path(b).read_bytes()).hexdigest() == want["rows_sha256"], "FLOW_ROWS_CHANGED")
    cut = cut or b.cut_history
    r = pd.read_parquet(path(b))
    r = r[r.race_date < pd.Timestamp(cut)]
    days = files(cut, day - dt.timedelta(days=R.LAG))
    rows = pd.concat([r, *(day_rows(d, p) for d, p in days)], ignore_index=True)
    x = columns(plain(feats[KEYS]).assign(race_date=pd.Timestamp(day)), plain(rows))
    J.require(not set(COLS) & set(feats.columns) and np.array_equal(x[KEYS].to_numpy(), feats[KEYS].to_numpy()), "FLOW_ROW_ORDER")
    info = {"days": len(days), "last": str(days[-1][0]) if days else None, "covered": int(x[COLS[0]].notna().sum())}
    return pd.concat([feats, x[COLS].set_axis(feats.index)], axis=1), info


def replay(days: list[dt.date], b: Y.Bundle) -> dict:
    """live.replay に、当日の側の 18 列を足して照合する(学習表の側は freeze.load が足す)。
    血統の追加ファイルは、束の血統表が持つ期間より後のものだけを足す。束の表のほうが新しい記録なのに、再生する日の古い記録で
    上書きすると、後から母の生年などが埋まった馬が必ず食い違うため。そうした馬の頭数は names_filled_later に残す。"""
    want, features, extra = L.manifest(b)["flow"], L.main_features, D.ukc_files_after_history
    names = ["sire", "dam", "damsire"]
    table = pd.read_parquet(b.pedigree).set_index("horse_id")[names].fillna("")

    def later(day: dt.date) -> int:
        old = [D.read_ukc_rows(p, d) for d, p in extra(day) if d <= b.ukc_window_end]
        if not old:
            return 0
        o = pd.concat(old, ignore_index=True).drop_duplicates("horse_id", keep="last").set_index("horse_id")[names].fillna("")
        o = o[o.index.isin(D.read_ukc_rows(D.day_file("UKC", day), day).horse_id)]
        return int((o != table.reindex(o.index)).any(axis=1).sum())

    L.main_features = lambda day, cut_history=None, b=None: attach(features(day, cut_history=cut_history, b=b), day, b, want, cut_history)[0]
    D.ukc_files_after_history = lambda day: [x for x in extra(day) if x[0] > b.ukc_window_end]
    try:
        rep = L.replay(days, b)
    finally:
        L.main_features, D.ukc_files_after_history = features, extra
    for day in days:
        rep[str(day)]["names_filled_later"] = later(day)
    return rep


if __name__ == "__main__":
    a = sys.argv[2:]
    root = Path(a[a.index("--root") + 1]).resolve() if "--root" in a else Y.ROOT
    if sys.argv[1] == "build":
        build(Y.staged(int(a[0]), root), Path(a[a.index("--raw") + 1]))
    elif sys.argv[1] == "replay":
        year = int(a[a.index("--year") + 1])
        rep = replay([dt.date.fromisoformat(s) for s in a if s[:2] == "20" and "-" in s], Y.staged(year, root))
        (root / f"artifacts/roi_loop/limited/replay-{year}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
