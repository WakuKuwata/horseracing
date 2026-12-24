"""第 18 回で合格した 45 列(今回の出走条件 24・市場の見込みとの差の実績 21)を limited-v1 に足す(specs/239-entry-correction)。

  training/.venv/bin/python scripts/roi_loop/limited/entry.py build 2027 --raw <合成保存庫> [--root 置き場]   # 学習表の側(more.py build の後)
  live/.venv/bin/python scripts/roi_loop/limited/entry.py text 2027 [--root 置き場]        # 文章の点数の式(45 列を足した補正の上で決め直す)
  training/.venv/bin/python scripts/roi_loop/limited/entry.py replay 2026-02-01 ... --year 2027 [--root 置き場]

使うのは予測年が FROM 以降の束だけ。2026 年の束も含む(2026-12-24・specs/246)。
- 列の式は研究のコード(info_screen/cond.py)の side_a・side_b をそのまま呼ぶ。ここにあるのは、ファイルの選び方と、表と当日の継ぎ足しだけ。
- 出走表(KYI)は、当日は朝の入力と同じ版、過去の日は学習表の合成保存庫と同じ順で選ぶ(朝の保存 → 保存庫 → 取り直し)。成績(SED)は flow.py と同じ。
  新しい取得は無い。
- 学習表の終わりまでの出走表と過去走を束に置き、sha を manifest(entry)に封入する。当日はそれを年の初めで切り、その後の日を足して作り直す。
- 直近 7 日の開催日の出走表が欠けたら、その日に走った馬の「前走との比べ」だけを空にする。7 日より前が欠けたら、その日の朝は作らない。
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sqlite3
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import more as MR  # noqa: E402
import years as Y  # noqa: E402

FL, L, D, J = MR.FL, MR.L, MR.D, MR.J


def _research():
    """info_screen/cond.py を名前の衝突なしに読む(sys.modules に入るので lock の対象にもなる)。列の式だけを使う。"""
    name = "roi_entry_cond"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "info_screen/cond.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


C = _research()
FROM = 2026  # この予測年の束から使う(2026-12-24 利用者決定で 2027 から前倒し・specs/246)
KEYS = ["race_id", "horse_id"]
A = [c for c in C.A if c != "a_stable_rank"]  # 厩舎ランクは 2007〜10 年に後付けの値があるので使わない(第 18 回の追補 1)
COLS = A + C.B
AGAINST_PREVIOUS = ["a_carried_chg", "a_jockey_change", "a_jockey_return", "a_blinker_chg", "a_class_move"]
K_COLS = [*KEYS, "day", "horse_number", *C.TEXT]
R_TEXT = ["jockey", "trainer", "owner", "surface", "cell", "long"]
R_COLS = [*KEYS, *R_TEXT, "race_date", "horse_number", "_n", "_w", "_q", "beat", "support"]
START = dt.date(1999, 1, 1)
LAG = 7
CODES = {"芝": 1.0, "ダ": 2.0}
FINISHED = [k for k, v in D.STARTED.items() if v == "finished"]


def on(b: Y.Bundle) -> bool:
    return b.year >= FROM


def paths(b: Y.Bundle) -> dict[str, Path]:
    return {k: b.table / f"entry_{k}.parquet" for k in ("kyi", "runs", "rows")}


# ---------- 出走表のファイル ----------
def _from_archive(day: dt.date) -> bytes | None:
    """常駐の保存庫の日ごとの版。いくつかあれば、いちばん早く取った版(raw_union.py と同じ)。通信はしない。"""
    with sqlite3.connect(f"file:{MR.ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        got = con.execute("select receipt_sha from targets where kind='KYI' and variant='daily' and outcome='CAPTURED' and day=?", (day.isoformat(),)).fetchall()
    rec = sorted((json.loads((MR.ARCHIVE / f"raw/receipts/{s}.json").read_text()) for (s,) in got), key=lambda r: r["acquired_at"])
    name = f"KYI{day:%y%m%d}.txt"
    for r in rec:
        p = Path(r["raw_path"])
        J.require(MR.sha(p) == r["raw_sha256"], f"KYI_ARCHIVE_SHA:{day}")
        if r["name"].lower().endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                J.require(z.namelist() == [name], f"KYI_ARCHIVE_NAMES:{day}")
                return z.read(name)
        return subprocess.run(["/usr/bin/bsdtar", "-xOf", str(p), name], capture_output=True, check=True).stdout
    return None


def kyi_body(day: dt.date) -> bytes | None:
    if p := D.day_file("KYI", day):
        return p.read_bytes()
    if (body := _from_archive(day)) is not None:
        return body
    p = J.ROOT / f"artifacts/roi_loop/limited/refetch/KYI/{day:%Y%m%d}/KYI{day:%y%m%d}.txt"
    return p.read_bytes() if p.is_file() else None


def meeting_days(start: dt.date, end: dt.date) -> list[dt.date]:
    """start〜end の開催日。研究の保存庫・保存庫の目録(まだ取れていない日も載る)・正式な成績・朝の保存のどれかにある日。"""
    out = {dt.datetime.strptime(p.name, "%Y%m%d").date() for p in (J.RAW / "KYI").iterdir() if p.name.isdigit()}
    with sqlite3.connect(f"file:{MR.ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        out |= {dt.date.fromisoformat(d) for (d,) in con.execute("select distinct day from targets where kind='KYI' and variant='daily' and day is not null")}
    out |= {d for d, _ in D.formal_sed_after_history(end)}
    out |= {dt.date.fromisoformat(p.name) for p in D.MORNING.iterdir() if p.name[:2] == "20" and (p / "jrdb-0800/members" / f"KYI{p.name[2:].replace('-', '')}.txt").is_file()}
    return sorted(d for d in out if start <= d <= end)


# ---------- 読み取り ----------
def kyi_rows(day: dt.date, body: bytes) -> pd.DataFrame:
    rows = []
    for d in MR._records("KYI", 1022, day, body):
        rid, hid = C.P.race_and_horse(d, day)
        if rid is not None:
            rows.append({"race_id": rid, "horse_id": hid, "day": pd.Timestamp(day), "horse_number": C.P.number(d, 9, 2), **{k: C.P.text(d, *v) for k, v in C.TEXT.items()}})
    t = pd.DataFrame(rows, columns=K_COLS)
    J.require(len(t) > 0 and not t.duplicated(KEYS).any(), f"KYI_KEYS:{day}")
    return t


def sed_rows(day: dt.date, body: bytes) -> pd.DataFrame:
    """平地を走った馬の 1 走 1 行(取消・除外は除く)。値の意味は学習表の horses.parquet と同じ。"""
    rows = []
    for d in MR._records("SED", FL.R.SIZE["SED"], day, body):
        rid, hid = C.P.race_and_horse(d, day)
        if rid is None:
            continue
        n = lambda pos, size, d=d: C.P.number(d, pos, size)  # noqa: E731
        rows.append({"race_id": rid, "horse_id": hid, "race_date": pd.Timestamp(C.P.text(d, 19, 8)), "horse_number": n(9, 2), "distance": n(63, 4), "track_code": n(67, 1),
                     "finish_order": n(141, 2), "abnormal": n(143, 1), "odds": n(175, 6), "popularity": n(181, 2), **{k: C.P.text(d, *v) for k, v in C.SED.items()}})
    t = pd.DataFrame(rows)
    t = t[~t.abnormal.isin([1, 2]) & t.track_code.isin([1, 2])]
    J.require(not t.duplicated(KEYS).any(), f"SED_KEYS:{day}")
    return t.assign(finish_order=t.finish_order.where(t.abnormal.isin(FINISHED))).drop(columns="abnormal")


def _read(kind: str, day: dt.date, path: Path | None = None) -> pd.DataFrame:
    if kind == "SED":
        return sed_rows(day, path.read_bytes())
    body = kyi_body(day)
    J.require(body is not None, f"KYI_MISSING:{day}")
    return kyi_rows(day, body)


def _sorted(t: pd.DataFrame, day: str) -> pd.DataFrame:
    J.require(not t.duplicated(KEYS).any(), "ENTRY_KEYS_AMBIGUOUS")
    return t.sort_values([day, "race_id", "horse_number"], kind="stable").reset_index(drop=True)


def _place(d: pd.DataFrame) -> pd.DataFrame:
    """芝ダ・コースと枠・長い休み明けか(研究の cond.prepare と同じ)。"""
    surface = d.track_code.astype("string")
    third = pd.cut(C.num(d.frame.fillna("")), [0, 3, 6, 8], labels=["in", "mid", "out"]).astype("string")
    return d.assign(surface=surface, cell=d.race_id.str[4:6] + "|" + surface + "|" + d.distance.astype("string") + "|" + third,
                    long=np.where(d.a_rest_days >= C.LONG_REST, "long", "short"))


def runs(sed: pd.DataFrame, k: pd.DataFrame, rest: pd.Series) -> pd.DataFrame:
    """過去走 1 走 1 行(研究の cond.runs と同じ)。k = 同じ日の出走表(rest と同じ並び)。"""
    h = _sorted(sed, "race_date")
    g = h.groupby("race_id")
    inv = 1 / h.odds.where(h.odds > 0)
    n, win = g.horse_id.transform("size"), h.finish_order.eq(1)
    ok = inv.notna().groupby(h.race_id).transform("all") & win.groupby(h.race_id).transform("any") & (n >= 2)
    q = inv / inv.groupby(h.race_id).transform("sum")
    h = h.assign(_q=q, _w=win.astype(float), _n=1.0, beat=(h.popularity - h.finish_order) / (n - 1), support=np.log(q * n))[ok]
    h = _place(h.merge(k[[*KEYS, "owner", "frame"]].assign(a_rest_days=rest.to_numpy()), on=KEYS, how="left", validate="one_to_one"))
    return h[R_COLS].astype(dict.fromkeys(R_TEXT, "string"))


# ---------- 45 列 ----------
def columns(target: pd.DataFrame, k: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """target(race_id・horse_id・race_date・distance・track_code)の行ごとに 45 列。k は対象の馬が載ったレースの出走表を全頭ぶん。"""
    k = _sorted(k, "day")
    a = C.side_a(k)
    x = target.merge(k[[*KEYS, "jockey", "trainer", "owner", "frame"]], on=KEYS, how="left", validate="one_to_one").merge(a.drop(columns="day"), on=KEYS, how="left", validate="one_to_one")
    J.require(np.array_equal(x[KEYS].to_numpy(), target[KEYS].to_numpy()), "ENTRY_ROW_ORDER")
    b = C.side_b(_place(x).assign(_day=C.P.days(x.race_date)), r.assign(_day=C.P.days(r.race_date)).reset_index(drop=True))
    return pd.concat([x[[*KEYS, *A]], b[C.B]], axis=1).astype(dict.fromkeys(COLS, "float32"))


def build(b: Y.Bundle, raw: Path) -> None:
    """raw: 学習表に使った合成保存庫。出走表が同じ版であることを日ごとに確かめる(成績は flow.py build が確かめている)。"""
    days = meeting_days(START, b.table_end)
    want = {p.name: p for p in (raw / "KYI").iterdir() if p.name.isdigit() and p.name <= f"{b.table_end:%Y%m%d}"}
    J.require(sorted(want) == [f"{d:%Y%m%d}" for d in days if d <= dt.datetime.strptime(max(want), "%Y%m%d").date()], "ENTRY_DAYS_DIFFER_FROM_TABLE")
    days = [d for d in days if f"{d:%Y%m%d}" in want]
    for d in days:
        u = [*want[f"{d:%Y%m%d}"].glob("KYI*.txt")]
        p = D.day_file("KYI", d)
        J.require(len(u) == 1 and ((p is not None and u[0].resolve() == p.resolve()) or u[0].read_bytes() == kyi_body(d)), f"ENTRY_KYI_DIFFERS:{d}")
    sed_days = FL.files(START, b.table_end)
    with ProcessPoolExecutor(5) as ex:
        k = pd.concat(ex.map(_read, ["KYI"] * len(days), days, chunksize=40), ignore_index=True)
        s = pd.concat(ex.map(_read, ["SED"] * len(sed_days), *zip(*sed_days, strict=True), chunksize=40), ignore_index=True)
    k = _sorted(k, "day")
    r = runs(s, k, C.side_a(k).a_rest_days)
    p = paths(b)
    b.table.mkdir(parents=True, exist_ok=True)
    k.to_parquet(p["kyi"], index=False)
    r.to_parquet(p["runs"], index=False)
    h = pd.read_parquet(b.table / "horses.parquet", columns=[*KEYS, "race_date", "distance", "track_code"])
    columns(h, k, r).to_parquet(p["rows"], index=False)
    print(json.dumps({"kyi": len(k), "runs": len(r), "rows": len(h), "last": [str(days[-1]), str(sed_days[-1][0])]}))


def table_columns(h: pd.DataFrame, b: Y.Bundle) -> pd.DataFrame:
    x = h[KEYS].merge(pd.read_parquet(paths(b)["rows"]), on=KEYS, how="left", validate="one_to_one", indicator=True)
    J.require(np.array_equal(x[KEYS].to_numpy(), h[KEYS].to_numpy()) and x._merge.eq("both").all(), "ENTRY_ROW_ORDER")
    return x[COLS].set_axis(h.index)


# ---------- 封入と当日 ----------
def seal(b: Y.Bundle) -> dict:
    p = paths(b)
    return {"from": FROM, "columns": COLS, **{f"{k}_sha256": MR.sha(p[k]) for k in p}, "evidence": "docs/roi-loop-20261211/r18.json(REPLACE)"}


def _recent(day: dt.date, start: dt.date) -> tuple[list[pd.DataFrame], list[dt.date]]:
    """start〜前日の出走表と、欠けている日。欠けてよいのは直近 7 日だけ。"""
    got, missing = [], []
    for d in meeting_days(start, day - dt.timedelta(days=1)):
        body = kyi_body(d)
        if body is None:
            J.require(d > day - dt.timedelta(days=LAG), f"ENTRY_KYI_MISSING:{d}")
            missing.append(d)
        else:
            got.append(kyi_rows(d, body))
    return got, missing


def attach(feats: pd.DataFrame, day: dt.date, b: Y.Bundle, want: dict, cut: dt.date | None = None) -> tuple[pd.DataFrame, dict]:
    """当日の特徴に 45 列を足す。want は manifest の entry。cut は束の表を切る日(既定は束の年の 1/1)。"""
    p, cut = paths(b), cut or b.cut_history
    J.require(want["columns"] == COLS and all(MR.sha(p[k]) == want[f"{k}_sha256"] for k in ("kyi", "runs")), "ENTRY_FILES_CHANGED")
    body = kyi_body(day)
    J.require(body is not None, f"KYI_MISSING:{day}")
    today = kyi_rows(day, body)
    new, missing = _recent(day, cut)
    horses = sorted(set(feats.horse_id))
    before = [("day", "<", pd.Timestamp(cut))]
    past = pd.read_parquet(p["kyi"], columns=["race_id"], filters=[("horse_id", "in", horses), *before]).race_id.unique().tolist()
    old = pd.read_parquet(p["kyi"], filters=[("race_id", "in", past), *before]) if past else pd.DataFrame(columns=K_COLS)
    k = pd.concat([t for t in (old, *new, today) if len(t)], ignore_index=True)
    r = pd.read_parquet(p["runs"], filters=[("race_date", "<", pd.Timestamp(cut))])
    if files := FL.files(cut, day - dt.timedelta(days=LAG)):
        n = _sorted(pd.concat(new, ignore_index=True), "day")
        r = pd.concat([r, runs(pd.concat([_read("SED", d, f) for d, f in files], ignore_index=True), n, C.side_a(n).a_rest_days)], ignore_index=True)
    t = FL.plain(feats[KEYS]).assign(race_date=pd.Timestamp(day), distance=feats.distance.astype(float), track_code=feats.track_type.astype("string").map(CODES).astype(float))
    x = columns(t, k, FL.plain(r))
    J.require(not set(COLS) & set(feats.columns), "ENTRY_COLUMNS")
    lost = t[KEYS].merge(today[[*KEYS, "prev"]], on=KEYS, how="left").prev.str[-8:].isin([f"{d:%Y%m%d}" for d in missing]).to_numpy()
    x.loc[lost, AGAINST_PREVIOUS] = np.nan
    info = {"kyi_days": len(new), "sed_days": len(files), "missing_days": [str(d) for d in missing], "horses_without_previous": int(lost.sum()),
            "covered": int(x.a_carried.notna().sum()), "kyi_sha256": MR.hashlib.sha256(body).hexdigest()}
    return pd.concat([feats, x[COLS].set_axis(feats.index)], axis=1), info


def fit_text(b: Y.Bundle) -> None:
    """文章の式を、45 列を足した補正(第 18 回の both)の上で決め直す。live の venv で動かす。"""
    sys.path.insert(0, str(HERE.parent / "info_screen"))
    import r18_score as T
    f = T.r17.with_arms(T.r17.r16.trees(T.S.corrections()), ("both",))
    MR.fit_text(b, f[[*KEYS, "both"]].rename(columns={"both": "f_old"}), T.r18.OUT / "text_both/score_2026.parquet", "r18")


def replay(days: list[dt.date], b: Y.Bundle) -> dict:
    """more.replay に 45 列を足した照合(学習表の側は freeze.load が足す)。"""
    want, features = L.manifest(b)["entry"], L.main_features
    L.main_features = lambda day, cut_history=None, b=None: attach(features(day, cut_history=cut_history, b=b), day, b, want, cut_history)[0]
    try:
        return MR.replay(days, b)
    finally:
        L.main_features = features


if __name__ == "__main__":
    a = sys.argv[2:]
    root = Path(a[a.index("--root") + 1]).resolve() if "--root" in a else Y.ROOT
    if sys.argv[1] == "replay":
        year = int(a[a.index("--year") + 1])
        rep = replay([dt.date.fromisoformat(s) for s in a if s[:2] == "20" and "-" in s], Y.staged(year, root))
        (root / f"artifacts/roi_loop/limited/replay-{year}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    elif sys.argv[1] == "build":
        build(Y.staged(int(a[0]), root), Path(a[a.index("--raw") + 1]))
    else:
        fit_text(Y.staged(int(a[0]), root))
