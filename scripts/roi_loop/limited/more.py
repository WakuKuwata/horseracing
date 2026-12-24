"""第 16 回で合格した残り 2 つ(調教分析 CYB の 16 列・過去走の文章 SKB の点数)を limited-v1 に足す(specs/234-bundle-correction)。

  training/.venv/bin/python scripts/roi_loop/limited/more.py build 2027 [--root 置き場]   # 学習表の側の CYB(flow.py build の後)
  live/.venv/bin/python scripts/roi_loop/limited/more.py text 2027 [--root 置き場]        # 文章の点数の式(研究の値だけで決まる)
  training/.venv/bin/python scripts/roi_loop/limited/more.py replay 2026-02-01 ... --year 2027 [--root 置き場]

使うのは予測年が FROM 以降の束だけ。2026 年の束も含む(2026-12-24・specs/246)。
- CYB: 列と読み方は研究(info_screen/cyb.py・r11.py)と同じ。ファイルの時刻が前日 23:00 以降の日と、ファイルの無い日は空にする
  (研究と同じ決まり)。朝の取得が保存した書庫を先に、無ければ常駐の保存庫の日ごとの zip を読む。新しい取得は無い。
- 文章: 補正 = 5 本の平均 + b × 点数。点数は対象の 7 日以上前の直近 3 走の平均。式(重み・切片・b)は研究の予測(2026-11-08 まで)で決め、
  1 走ごとの点数の表と一緒に束に置く。その後の走は、毎週届く SKB を同じ式で点数にする。
  文章がまだ届いていない開催日に走った馬がいるレースは、文章の分を全馬 0 にする(5 本の平均だけで出す)。
- 封入(manifest の more)と違えば止まる。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sqlite3
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow as FL  # noqa: E402
import years as Y  # noqa: E402

L, D, J = FL.L, FL.D, FL.J


def _research():
    """info_screen/cyb.py を名前の衝突なしに読む(sys.modules に入るので lock の対象にもなる)。列の定義だけを使う。"""
    name = "roi_more_cyb"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "info_screen/cyb.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


C = _research()
FROM = 2026  # この予測年の束から使う(2026-12-24 利用者決定で 2027 から前倒し・specs/246)
KEYS, WK = ["race_id", "horse_id"], ["race_id", "horse_number"]
ARCHIVE = J.ROOT / "artifacts/jrdb-archive200"
INFO = J.ROOT / "artifacts/roi_loop/info_screen"
HISTORY_END = D.HISTORY_END  # 研究の値の終わり(2026-11-08)
CYB_FACT = ["cyb_" + c for c in (*(c for c in C.CODES if c != "finish_change_code"), *C.COUNTS)]
CYB = CYB_FACT + ["cyb_" + c for c in (*C.INDEX, "finish_change_code")]
CHECK_FROM = dt.date(2019, 1, 1)
TEXTS = {"paddock": 114, "leg": 154, "race": 234}
CODES = tuple(27 + 3 * i for i in range(14)) + tuple(274 + 3 * i for i in range(6))
RUNS, LAG = 3, 7
ADJ = "text_adj"
WAIT_CYB = dt.time(8, 15)  # 朝の CYB は KYI の数秒後に届く。この時刻までは待ち、過ぎたら空のまま作る


def on(b: Y.Bundle) -> bool:
    return b.year >= FROM


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------- 日ごとの zip ----------
def _archive(kind: str, day: dt.date) -> Path | None:
    """常駐の保存庫にある、その日の zip(通信はしない)。"""
    with sqlite3.connect(f"file:{ARCHIVE / 'catalog.sqlite3'}?mode=ro", uri=True) as con:
        got = con.execute("select receipt_sha from targets where kind=? and variant='daily' and outcome='CAPTURED' and url like '%.zip' and day=?",
                          (kind, day.isoformat())).fetchall()
    if not got:
        return None
    J.require(len(got) == 1, f"{kind}_ZIP_AMBIGUOUS:{day}")
    r = json.loads((ARCHIVE / f"raw/receipts/{got[0][0]}.json").read_text())
    p = Path(r["raw_path"])
    J.require(sha(p) == r["raw_sha256"], f"{kind}_ZIP_SHA:{day}")
    return p


def _member(kind: str, day: dt.date, path: Path) -> tuple[bytes, dt.datetime]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        J.require(names == [f"{kind}{day:%y%m%d}.txt"], f"{kind}_ZIP_NAMES:{day}")
        return z.read(names[0]), dt.datetime(*z.getinfo(names[0]).date_time)


def _records(kind: str, size: int, day: dt.date, body: bytes) -> list[bytes]:
    recs, rejected, _ = FL.R.split_records(body, size)
    J.require(not rejected and bool(recs), f"{kind}_FRAMING:{day}")
    return [d for _l, _r, d in recs]


# ---------- 調教分析 CYB ----------
def cyb_file(day: dt.date) -> Path | None:
    p = D.MORNING / day.isoformat() / "jrdb-0800/archives" / f"CYB{day:%y%m%d}.zip"
    return p if p.is_file() else _archive("CYB", day)


def cyb_day(day: dt.date) -> tuple[pd.DataFrame, dict]:
    """その日の 1 頭 1 行(race_id・馬番・16 列)。使えない日は空の表。"""
    from horseracing_scrape.jrdb.ids import race_id_from_key
    path = cyb_file(day)
    if path is None:
        return pd.DataFrame(columns=[*WK, *CYB]), {"status": "NO_FILE"}
    body, at = _member("CYB", day, path)
    info = {"file_time": at.isoformat(), "zip_sha256": sha(path)}
    if day >= CHECK_FROM and at >= dt.datetime.combine(day, dt.time()) - dt.timedelta(hours=1):
        return pd.DataFrame(columns=[*WK, *CYB]), {"status": "LATE", **info}

    def num(raw: bytes, zero: bool) -> float:
        t = raw.decode("cp932").strip()
        try:
            return float(t)
        except ValueError:
            return 0.0 if zero else np.nan

    rows = []
    for d in _records("CYB", 94, day, body):
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        at_ = {k: d[p - 1:p - 1 + n] for k, (p, n) in C.FIELDS.items()}
        rows.append({"race_id": rid, "horse_number": int(at_["horse_number"]), **{c: num(at_[c[4:]], c[4:] in C.COUNTS) for c in CYB}})
    t = pd.DataFrame(rows, columns=[*WK, *CYB])
    J.require(not t.duplicated(WK).any(), f"CYB_KEYS:{day}")
    return t, {"status": "OK", "rows": len(t), **info}


def _join(keys: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    x = keys[WK].astype({"horse_number": int}).merge(t.astype({"horse_number": int, **dict.fromkeys(CYB, float)}), on=WK, how="left", validate="one_to_one")
    return x[CYB].set_axis(keys.index)


def cyb_path(b: Y.Bundle) -> Path:
    return b.table / "cyb_rows.parquet"


def build(b: Y.Bundle) -> None:
    """学習表の全行の 16 列。2026-11-08 までは研究の値、その後は日ごとの zip から同じ読み方で。"""
    import r11
    h = pd.read_parquet(b.table / "horses.parquet", columns=[*KEYS, "horse_number", "race_date"])
    h["race_date"] = pd.to_datetime(h.race_date)
    x, cols = r11.S.extra("YX", h)
    J.require(cols == CYB and np.array_equal(x[KEYS].to_numpy(), h[KEYS].to_numpy()), "CYB_COLUMNS_DIFFER_FROM_RESEARCH")
    x = x[CYB].astype(float).set_axis(h.index)
    rep = {}
    for day in sorted(h.race_date[h.race_date > pd.Timestamp(HISTORY_END)].dt.date.unique()):
        m = h.race_date.dt.date == day
        t, info = cyb_day(day)
        x.loc[m, CYB] = _join(h[m], t).to_numpy()
        rep[str(day)] = info["status"]
    pd.concat([h[KEYS], x], axis=1).to_parquet(cyb_path(b), index=False)
    print(json.dumps({"rows": len(h), "after_history": rep}))


def table_columns(h: pd.DataFrame, b: Y.Bundle) -> pd.DataFrame:
    x = h[KEYS].merge(pd.read_parquet(cyb_path(b)), on=KEYS, how="left", validate="one_to_one")
    J.require(np.array_equal(x[KEYS].to_numpy(), h[KEYS].to_numpy()), "CYB_ROW_ORDER")
    return x[CYB].set_axis(h.index)


# ---------- 過去走の文章 SKB ----------
def _clean(s: str) -> str:
    return unicodedata.normalize("NFKC", s).replace("〇", "○").replace(" ", "").strip()


def decode_skb(day: dt.date, body: bytes) -> pd.DataFrame:
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
    rows = []
    for d in _records("SKB", 302, day, body):
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        J.require(d[18:26] == day.strftime("%Y%m%d").encode(), f"SKB_DAY:{day}")
        hid = horse_id_from_blood_no(d[10:18].decode("ascii"), race_year=day.year)
        if hid is None:
            continue
        codes = " ".join(f"c{'sg'[i > 5] if i < 14 else 'l'}{c}" for i, at in enumerate(CODES)
                         if (c := d[at - 1:at + 2].decode("ascii", errors="ignore").strip()) and c != "000")
        rows.append({"day": pd.Timestamp(day), "race_id": rid, "horse_id": hid,
                     **{n: _clean(d[at - 1:at + 39].decode("cp932", errors="ignore")) for n, at in TEXTS.items()}, "codes": codes})
    t = pd.DataFrame(rows)
    J.require(len(t) > 0 and not t.duplicated(KEYS).any(), f"SKB_KEYS:{day}")
    return t


def vectors(t: pd.DataFrame):
    """研究の skb_text.vectors と同じ(2〜3 文字の並びと記号。ここで学ぶものは無い)。"""
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer
    parts = [HashingVectorizer(analyzer="char", ngram_range=(2, 3), n_features=2**16, binary=True, alternate_sign=False,
                               lowercase=False, norm="l2", dtype=np.float32).transform(t[c]) for c in TEXTS]
    parts.append(HashingVectorizer(analyzer=str.split, n_features=2**13, binary=True, alternate_sign=False, norm="l2",
                                   dtype=np.float32).transform(t.codes))
    return sparse.hstack(parts, format="csr")


PROBE = pd.DataFrame([{"paddock": "仕上がる", "leg": "特になし", "race": "出遅れ後方外々回り伸びず", "codes": "cs101 cg012 cl003"},
                      {"paddock": "", "leg": "", "race": "", "codes": ""}])


def text_dir(b: Y.Bundle) -> Path:
    return b.out / "text"


def score_runs(t: pd.DataFrame, weights: np.ndarray, intercept: float) -> np.ndarray:
    return np.asarray(np.asarray(vectors(t) @ weights) + weights.dtype.type(intercept), float)  # 研究の predict と同じ精度のまま足す


def fit_text(b: Y.Bundle, f: pd.DataFrame | None = None, scored: Path | None = None, tree: str = "r16") -> None:
    """予測年 b.year の式。それより前の年の、学習に使っていない予測だけで決める。live の venv で動かす。
    f・scored・tree: 文章を足す相手の補正(race_id・horse_id・f_old)と、その上の点数と名前。省けば第 16 回の bundle。entry.py が渡す。"""
    sys.path.insert(0, str(HERE.parent / "info_screen"))
    import r15
    import r16_score as S
    R, K = S.R, r15.K
    col = "f_old"
    if f is None:
        f = S.r16.trees(S.corrections())[[*KEYS, "tree"]].rename(columns={"tree": col})
    d = R.rows(R.panel(S.Y.LAST), f.assign(f_new=f[col]), "fin_win")
    d = d[d.year < b.year].reset_index(drop=True)
    t = pd.read_parquet(r15.RUNS)
    J.require(t.day.max() == pd.Timestamp(HISTORY_END), "SKB_RUNS_END")
    x, at = K.vectors(t), K.link(d, t)
    p = np.clip(R.r6._softmax((d.lq + d[col]).to_numpy(), d.race_id), 1e-4, 1 - 1e-4)
    m = K.ridge(x[at[at[:, 0] >= 0, 0]], d.y.to_numpy()[at[:, 0] >= 0], np.asarray(p)[at[:, 0] >= 0], r15.STRENGTH)
    e = pd.read_parquet(scored or S.Y.OUT / "text_bundle/score_2026.parquet")
    w = d[d.year >= r15.SCORED].merge(e[[*KEYS, "s"]], on=KEYS, validate="one_to_one")
    out = text_dir(b)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "weights.npy", m.coef_)
    s = t[["day", *KEYS]].assign(score=score_runs(t, m.coef_, float(m.intercept_)))
    J.require(np.array_equal(s.score.to_numpy(), np.asarray(m.predict(x), float)), "SCORES_DIFFER_FROM_RESEARCH_CODE")
    s.to_parquet(out / "runs.parquet", index=False)
    info = {"intercept": float(m.intercept_), "b": r15.weight(w), "tree": tree, "strength": r15.STRENGTH, "rows": int((at[:, 0] >= 0).sum()),
            "fit_years": f"2001〜{b.year - 1}", "runs_through": HISTORY_END.isoformat(), "runs_source_sha256": sha(r15.RUNS),
            "probe": score_runs(PROBE, m.coef_, float(m.intercept_)).tolist()}
    (out / "text.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "probe"}, ensure_ascii=False))


def _text_files(day: dt.date) -> tuple[list[pd.DataFrame], dict[dt.date, set[str]]]:
    """研究の値の後〜対象の 7 日前の、届いている文章と、届いていない日の出走馬。"""
    got, missing = [], {}
    for d, sed in FL.files(HISTORY_END + dt.timedelta(days=1), day - dt.timedelta(days=LAG)):
        z = _archive("SKB", d)
        if z is None:
            missing[d] = {h for h in _sed_horses(d, sed) if h}
        else:
            got.append(decode_skb(d, _member("SKB", d, z)[0]))
    return got, missing


def _sed_horses(day: dt.date, sed: Path) -> set[str]:
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no
    return {horse_id_from_blood_no(d[10:18].decode("ascii"), race_year=day.year) for d in _records("SED", FL.R.SIZE["SED"], day, sed.read_bytes())}


def text_adj(target: pd.DataFrame, day: dt.date, b: Y.Bundle, want: dict) -> tuple[np.ndarray, dict]:
    """target(race_id・horse_id)の行ごとの b × 点数。"""
    o, t = text_dir(b), want["text"]
    J.require(sha(o / "weights.npy") == t["weights_sha256"] and sha(o / "runs.parquet") == t["runs_sha256"], "TEXT_FILES_CHANGED")
    weights = np.load(o / "weights.npy")
    J.require(score_runs(PROBE, weights, t["intercept"]).tolist() == t["probe"], "TEXT_PROBE_CHANGED")
    horses = set(target.horse_id)
    old = pd.read_parquet(o / "runs.parquet")
    files, missing = _text_files(day)
    new = [f[f.horse_id.isin(horses)] for f in files]
    new = [f[["day", *KEYS]].assign(score=score_runs(f, weights, t["intercept"])) for f in new if len(f)]
    r = pd.concat([old[old.horse_id.isin(horses)], *new], ignore_index=True)
    r = r[r.day <= pd.Timestamp(day) - pd.Timedelta(days=LAG)].sort_values(["horse_id", "day", "race_id"], kind="stable")
    v = r.groupby("horse_id").score.apply(lambda s: float(np.nansum(s.to_numpy()[::-1][:RUNS]) / min(len(s), RUNS)))
    s = target.horse_id.map(v).fillna(0.0).to_numpy(float)
    lost = target.horse_id.isin(set().union(*missing.values()) if missing else set())
    dark = lost.groupby(target.race_id.to_numpy()).transform("any").to_numpy()
    return np.where(dark, 0.0, t["b"] * s), {"new_days": len(files), "missing_days": [str(d) for d in missing],
                                            "races_without_text": int(target.race_id[dark].nunique()), "covered": int(target.horse_id.isin(v.index).sum())}


# ---------- 封入と当日 ----------
def seal(b: Y.Bundle) -> dict:
    o = text_dir(b)
    t = json.loads((o / "text.json").read_text())
    return {"from": FROM, "columns": CYB, "cyb_rows_sha256": sha(cyb_path(b)),
            "text": {**{k: t[k] for k in ("intercept", "b", "tree", "strength", "fit_years", "runs_through", "probe")},
                     "weights_sha256": sha(o / "weights.npy"), "runs_sha256": sha(o / "runs.parquet")},
            "evidence": "docs/roi-loop-20261211/r16.json(REPLACE)"}


def ready(day: dt.date, now: dt.datetime) -> bool:
    """朝を作り始めてよいか。CYB は KYI の数秒後に届くので、着くか WAIT_CYB を過ぎるまで待つ。"""
    b = Y.for_year(day.year)
    return b is None or not on(b) or cyb_file(day) is not None or now.time() >= WAIT_CYB


def attach(feats: pd.DataFrame, day: dt.date, b: Y.Bundle, want: dict) -> tuple[pd.DataFrame, dict]:
    """当日の特徴に、CYB の 16 列と文章の分(text_adj)を足す。want は manifest の more。"""
    J.require(want["columns"] == CYB and not {*CYB, ADJ} & set(feats.columns), "MORE_COLUMNS")
    t, info = cyb_day(day)
    adj, tinfo = text_adj(feats[KEYS], day, b, want)
    x = _join(feats, t)
    info["covered"] = int(x[CYB[0]].notna().sum())
    return pd.concat([feats, x], axis=1).assign(**{ADJ: adj}), {"cyb": info, "text": tinfo}


def add(ff: pd.DataFrame, man: dict) -> np.ndarray | float:
    """5 本の平均に足す文章の分。封入の無い束は 0。"""
    if "more" not in man:
        return 0.0
    v = ff[ADJ].to_numpy(float)
    J.require(np.isfinite(v).all(), "TEXT_ADJ_NOT_FINITE")
    return v


def replay(days: list[dt.date], b: Y.Bundle) -> dict:
    """flow.replay に CYB の列を足した照合(学習表の側は freeze.load が足す)。文章は学習表に無いので別に照合する。"""
    want, features = L.manifest(b)["more"], L.main_features
    L.main_features = lambda day, cut_history=None, b=None: attach(features(day, cut_history=cut_history, b=b), day, b, want)[0]
    try:
        return FL.replay(days, b)
    finally:
        L.main_features = features


if __name__ == "__main__":
    a = sys.argv[2:]
    root = Path(a[a.index("--root") + 1]).resolve() if "--root" in a else Y.ROOT
    if sys.argv[1] == "replay":
        year = int(a[a.index("--year") + 1])
        rep = replay([dt.date.fromisoformat(s) for s in a if s[:2] == "20" and "-" in s], Y.staged(year, root))
        (root / f"artifacts/roi_loop/limited/replay-{year}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        {"build": build, "text": fit_text}[sys.argv[1]](Y.staged(int(a[0]), root))
