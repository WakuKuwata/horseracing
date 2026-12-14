"""limited-v1 の推論経路(朝の特徴・体重 4 列・raw score)。本番 DB には書かない。

  training/.venv/bin/python scripts/roi_loop/limited/live.py replay 2025-06-01 ...   # 学習表の行とビット照合

- 主の 103 列: forward の daily.assemble に limited の学習表の履歴(base_1999)を渡す(血統の集計を 1999 年からにする)。
- 体重 4 列: weight・weight_diff は判断に使う TYB 版の値(位置 89〜91・92〜94「符号+空白詰め 2 桁」)。
  w_dev5 は同じ母集団規則を通った同じ馬の直前 5 行の体重の平均との差(欠損行も枠を使い、平均は欠損を無視・7 日遅れなし)。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "forward"))
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
import daily as D  # noqa: E402
import years as Y  # noqa: E402

J = D.J
ROOT = D.ROOT
FIRST = Y.staged(Y.FIRST)  # 2026 年の束(引数を省いたときの既定)
MANIFEST = FIRST.manifest
W = ["weight", "weight_diff", "w_dev5", "w_rate"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest(b: Y.Bundle | None = None) -> dict:
    return json.loads((b or FIRST).manifest.read_text())


# ---------- TYB の体重 ----------
def parse_diff(raw: bytes) -> float:
    """位置 92〜94。「+ 6」「-12」「  0」。符号のない数字だけも受ける。空白・数字でないものは NaN。"""
    s = raw.decode("ascii", errors="replace")
    sign, digits = s[:1], s[1:].strip()
    if sign.strip() and sign not in "+-":
        digits, sign = s.strip(), ""
    if not digits.isdigit():
        return np.nan
    v = float(int(digits))
    return -v if sign == "-" else v


def parse_weight(raw: bytes) -> float:
    s = raw.decode("ascii", errors="replace").strip()
    return float(int(s)) if s.isdigit() else np.nan


def tyb_weights(record: bytes) -> tuple[float, float]:
    return parse_weight(record[88:91]), parse_diff(record[91:94])


# ---------- 体重の履歴 ----------
def population(h: pd.DataFrame) -> pd.DataFrame:
    """past_r3.load と同じ母集団(odds>0・勝ち馬あり・5 頭以上)。"""
    h = h[h.odds > 0]
    n_all = h.groupby("race_id").horse_id.transform("size")
    wins = (h.win_payout > 0).groupby(h.race_id).transform("sum")
    return h[(wins >= 1) & (n_all >= 5)]


_HIST: dict[Path, pd.DataFrame] = {}


def weight_history(b: Y.Bundle | None = None) -> pd.DataFrame:
    """学習表(〜束の table_end)の母集団の体重(300〜700 の外は NaN)。その後は継ぎ足し(history_for)で入れる。キャッシュは表ごと。"""
    b = b or FIRST
    if b.table not in _HIST:
        h = pd.read_parquet(b.table / "horses.parquet", columns=["race_id", "horse_id", "race_date", "odds", "win_payout", "weight"])
        h = population(h)
        h = h.assign(weight=h.weight.where(h.weight.between(300, 700)))[["race_id", "horse_id", "race_date", "weight"]]
        _HIST[b.table] = h.reset_index(drop=True)
    return _HIST[b.table]


DSN = "postgresql://aiuma:aiuma@localhost:15432/horseracing"


def db_history(start: dt.date, end: dt.date, with_check: bool = False):
    """学習表の後(2026-01-01〜前日)の体重の履歴。本番 DB を読むだけ。母集団は学習表と同じ規則
    (出走・odds>0・公式単勝払戻のある馬 1 頭以上・5 頭以上)。DB の体重は SED と一致する(研究の表で確認済み)。"""
    import psycopg
    with psycopg.connect(DSN) as con, con.cursor() as cur:
        cur.execute("""select rh.race_id, rh.horse_id, r.race_date, rh.weight::float8, rh.odds::float8,
                              coalesce(o.payout_yen, 0)::float8
                       from race_horses rh join races r using (race_id)
                       left join official_win_payouts o on o.race_id = rh.race_id and o.horse_number = rh.horse_number
                       where rh.entry_status = 'started' and r.race_date between %s and %s""", (start, end))
        h = pd.DataFrame(cur.fetchall(), columns=["race_id", "horse_id", "race_date", "weight", "odds", "win_payout"])
    h["race_date"] = pd.to_datetime(h.race_date)
    # DB の一部の馬は netkeiba 由来の代理 ID「nk:<10 桁>」。中身は JRDB の馬 ID と同じ(2025-10〜12 で確認)
    h["horse_id"] = h.horse_id.str.replace(r"^nk:(?=\d{10}$)", "", regex=True)
    # 完全でないレース(払戻なし・オッズの欠け・馬 ID の重複)。母集団から黙って落とすと直前 5 行がずれる
    g = h.groupby("race_id")
    incomplete = sorted(set(g.filter(lambda r: (r.win_payout <= 0).all() or r.odds.isna().any()
                                     or r.horse_id.duplicated().any()).race_id))
    h = population(h)
    h = h.assign(weight=h.weight.where(h.weight.between(300, 700)))
    out = h[["race_id", "horse_id", "race_date", "weight"]].reset_index(drop=True)
    return (out, incomplete) if with_check else out


def sed_history(files: list[tuple[dt.date, Path]]) -> pd.DataFrame:
    """SED から学習表と同じ意味の体重の履歴(old_period.read_sed・horses と同じ位置・規則)。"""
    P = J
    rows = []
    for day, path in files:
        for data in P.records("SED", path):
            rid, hid = P.race_and_horse(data, day)
            if rid is None:
                continue
            n = lambda pos, size: P.number(data, pos, size)  # noqa: E731
            ymd = P.text(data, 19, 8)
            rows.append({"race_id": rid, "horse_id": hid, "race_date": pd.Timestamp(ymd) if ymd.isdigit() else pd.NaT,
                         "finish_order": n(141, 2), "abnormal": n(143, 1), "odds": n(175, 6), "weight": n(333, 3),
                         "win_payout_sed": n(342, 7)})
    h = pd.DataFrame(rows, columns=["race_id", "horse_id", "race_date", "finish_order", "abnormal", "odds", "weight",
                                    "win_payout_sed"])
    J.require(not h.duplicated(["race_id", "horse_id"]).any(), "SED_KEYS_AMBIGUOUS")
    h = h[~h.abnormal.isin([1, 2])]
    fin = h.abnormal.isin([0, 5, 6])
    h = h.assign(win_payout=h.win_payout_sed.fillna(0.0).where(fin & h.finish_order.eq(1), 0.0))
    h = population(h)
    h = h.assign(weight=h.weight.where(h.weight.between(300, 700)))
    return h[["race_id", "horse_id", "race_date", "weight"]].reset_index(drop=True)


def history_for(day: dt.date, table_end: dt.date | None = None, b: Y.Bundle | None = None) -> tuple[pd.DataFrame, dict]:
    """学習表(〜table_end・既定は束の table_end)+ SED(研究の保存庫・正式 SED)+ DB(SED がまだ無い日だけ)。履歴は当日より前。"""
    b = b or FIRST
    table_end = table_end or b.table_end
    t = weight_history(b)
    t = t[t.race_date <= pd.Timestamp(table_end)]
    start, end = table_end + dt.timedelta(days=1), day - dt.timedelta(days=1)
    info = {"table_end": str(table_end), "sed_days": [], "db_days": []}
    if start > end:
        return t, info
    files = [(d, p) for d, p in D.raw_sed_days(start, min(end, D.HISTORY_END))]
    files += [(d, p) for d, p in D.formal_sed_after_history(end) if d >= start]
    s = sed_history(files)
    info["sed_days"] = sorted({str(d) for d, _ in files})
    sed_races = set(sed_race_ids(files))
    # SED に無いレース(直近の未配信・一部だけの SED)は DB の確定体重で補う。レース単位で継ぎ足す
    db, incomplete = db_history(start, end, with_check=True)
    db = db[~db.race_id.isin(sed_races)]
    bad = sorted(set(incomplete) - sed_races)
    J.require(not bad, f"HISTORY_INCOMPLETE:{bad[:5]}")  # 払戻・オッズの欠けたレースがあれば、その日は出さない
    info["db_days"] = sorted({str(x.date()) for x in db.race_date.unique()})
    info["db_races"] = int(db.race_id.nunique())
    return pd.concat([t, s, db], ignore_index=True), info


def sed_race_ids(files: list[tuple[dt.date, Path]]) -> list[str]:
    out = []
    for day, path in files:
        for data in J.records("SED", path):
            rid, _hid = J.race_and_horse(data, day)
            if rid is not None:
                out.append(rid)
    return out


def w4(target: pd.DataFrame, day: dt.date, history: pd.DataFrame) -> pd.DataFrame:
    """target: race_id・horse_id・weight・weight_diff(TYB)。history: race_id・horse_id・race_date・weight(母集団・当日より前)。"""
    hist = history[history.race_date < pd.Timestamp(day)]
    hist = hist[hist.horse_id.isin(target.horse_id)].sort_values(["horse_id", "race_date", "race_id"])
    last5 = hist.groupby("horse_id").tail(5).groupby("horse_id").weight.mean()  # 欠損は枠を使い、平均では無視
    out = target[["race_id", "horse_id"]].copy()
    w = target.weight.where(target.weight.between(300, 700))
    out["weight"] = w.to_numpy(float)
    out["weight_diff"] = target.weight_diff.to_numpy(float)
    out["w_dev5"] = (w - target.horse_id.map(last5)).to_numpy(float)
    out["w_rate"] = (target.weight_diff / (w - target.weight_diff)).to_numpy(float)
    return out


# ---------- 主の列 ----------
_BASE: dict[Path, pd.DataFrame] = {}


def base_rows(b: Y.Bundle | None = None) -> pd.DataFrame:
    b = b or FIRST
    if b.table not in _BASE:
        _BASE[b.table] = pd.read_parquet(b.table / "base_1999.parquet", columns=D.B_COLUMNS)
    return _BASE[b.table]


PEDIGREE = FIRST.pedigree  # 学習の B と同じ(1999〜束の ukc_window_end の UKC の最後の記録)


def main_features(day: dt.date, cut_history: dt.date | None = None, b: Y.Bundle | None = None) -> pd.DataFrame:
    """cut_history: 学習表の履歴をこの日より前で切り、その後〜7 日前は SED から作る(既定は束の cut_history)。
    血統表は 1999 年からの UKC(研究の ukc_pedigree は 2007 年からで、古い馬の血統が欠ける)。"""
    b = b or FIRST
    D.UKC_PEDIGREE = b.pedigree
    res = D.assemble(day, rows=base_rows(b), cut_history=cut_history or b.cut_history)
    return res["features"]


def matrix(feats: pd.DataFrame, wcols: pd.DataFrame, man: dict) -> pd.DataFrame:
    x = feats.drop(columns=[c for c in W if c in feats.columns]).merge(wcols, on=["race_id", "horse_id"], how="left",
                                                                       validate="one_to_one")
    cols = man["features"]["columns"]
    for c, mp in man["category_maps"].items():
        if c in cols:
            v = x[c].astype("string")
            bad = v.notna() & ~v.isin(list(mp))
            J.require(not bad.any(), f"CATEGORY_UNKNOWN:{c}")
            x[c] = v.map(lambda s: mp.get(s, -1) if s is not pd.NA else -1).astype("int8")
    missing = [c for c in cols if c not in x.columns]
    J.require(not missing, f"FEATURES_MISSING:{missing}")
    out = x[cols].copy()
    for c in cols:
        want = man["features"]["dtypes"][c]
        if str(out[c].dtype) != want:
            out[c] = out[c].astype(want)
    out.index = pd.MultiIndex.from_frame(x[["race_id", "horse_id"]])
    return out


def raw_scores(x: pd.DataFrame, man: dict, b: Y.Bundle | None = None) -> pd.DataFrame:
    import lightgbm as lgb
    b = b or FIRST
    J.require(man.get("predict_year") == b.year, f"MANIFEST_YEAR_MISMATCH:{man.get('predict_year')}/{b.year}")
    out = {}
    for name, want in man["models"].items():
        p = b.models / name
        J.require(sha(p) == want, f"MODEL_SHA_CHANGED:{name}")
        out[name] = lgb.Booster(model_file=str(p)).predict(x, raw_score=True)
    r = pd.DataFrame(out, index=x.index)
    J.require(r.shape[1] == 5 and np.isfinite(r.to_numpy()).all(), "RAW_SCORES_INCOMPLETE")
    return r


# ---------- 照合(過去の日の再生) ----------
def tyb_day_weights(day: dt.date) -> pd.DataFrame:
    from horseracing_scrape.jrdb.decode import split_records
    from horseracing_scrape.jrdb.ids import race_id_from_key
    d = J.RAW / "TYB" / f"{day:%Y%m%d}"
    files = [f for f in sorted(d.glob("TYB*.txt")) if "_t" not in f.name]
    J.require(len(files) == 1, f"TYB_DAY_FILE:{day}")
    recs, rejected, _ = split_records(files[0].read_bytes(), 126)
    J.require(not rejected, "TYB_FRAMING")
    rows = []
    for _l, _r, rec in recs:
        rid = race_id_from_key(rec[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        w, wd = tyb_weights(rec)
        rows.append((rid, int(rec[8:10]), w, wd))
    return pd.DataFrame(rows, columns=["race_id", "horse_number", "weight", "weight_diff"]).drop_duplicates(
        ["race_id", "horse_number"], keep="last")


def replay(days: list[dt.date], b: Y.Bundle | None = None) -> dict:
    """学習表の行(束 b の表)と、推論の経路で作り直した同じ日の行のビット照合。モデルの年と再生する日の年は別に決める
    (例: 2027 年の束の表で 2026 年の日を再生する)。推論の経路は「その日の年の 1/1 で表を切り、後は SED から」。"""
    sys.path.insert(0, str(HERE))
    import freeze as F
    b = b or FIRST
    man = manifest(b)
    h, feats, _ = F.load(b)  # 学習表の行(研究と同じ式の W4 を含む)
    rep = {}
    for day in days:
        tgt = h[h.race_date == pd.Timestamp(day)]
        f = main_features(day, cut_history=dt.date(day.year, 1, 1), b=b)
        tw = tyb_day_weights(day)
        f2 = f.merge(tw, on=["race_id", "horse_number"], how="left") if "horse_number" in f else f
        f2 = f2[f2.race_id.isin(tgt.race_id) & f2.horse_id.isin(tgt.horse_id)]
        hist, _info = history_for(day, table_end=dt.date(day.year - 1, 12, 31), b=b)  # その年の分は SED から(本番と同じ継ぎ足し)
        wc = w4(f2[["race_id", "horse_id", "weight", "weight_diff"]], day, hist)
        x = matrix(f2, wc, man)
        # 学習表の側(R.load の符号はすでに数値)
        y = tgt.set_index(["race_id", "horse_id"])[man["features"]["columns"]]
        y = y.loc[x.index]
        diff = {}
        for c in x.columns:
            va, vb = x[c].to_numpy(float), y[c].to_numpy(float)
            n = int((~np.isclose(va, vb, rtol=0, atol=0, equal_nan=True)).sum())
            if n:
                diff[c] = n
        ra, rb = raw_scores(x, man, b), raw_scores(y.astype({c: x[c].dtype for c in x.columns}), man, b)
        rep[str(day)] = {"horses_live": len(x), "horses_table": len(tgt), "col_mismatch": diff,
                         "raw_max_abs_diff": float(np.abs(ra.to_numpy() - rb.to_numpy()).max())}
        print(day, rep[str(day)], flush=True)
    return rep


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        # replay 日付... [--year 予測年] [--root 置き場]
        a = sys.argv[2:]
        year = int(a[a.index("--year") + 1]) if "--year" in a else Y.FIRST
        root = Path(a[a.index("--root") + 1]) if "--root" in a else Y.ROOT
        days = [dt.date.fromisoformat(s) for s in a if s[:2] == "20" and "-" in s]
        r = replay(days, Y.staged(year, root))
        out = ROOT / "artifacts/roi_loop/limited/replay.json"
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1))
