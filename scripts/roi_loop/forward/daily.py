"""forward-v1: 開催日の 1 日分だけ、凍結した補正 f の入力と f̄ を作る(研究のバッチ関数をそのまま呼ぶ)。

  training/.venv/bin/python scripts/roi_loop/forward/daily.py build 2026-12-19     # 朝の固定用(f.parquet)
  training/.venv/bin/python scripts/roi_loop/forward/daily.py parity 2026-11-08    # 研究の行列・raw score と照合

入力(読むだけ・新しい外部要求はしない):
- 対象日の KYI・BAC・UKC: 朝のジョブの `artifacts/source-exclusive180/morning8/<日>/jrdb-0800/members/`、
  無ければ研究の保存庫 `artifacts/jrdb/<種別>/<yyyymmdd>/`(照合用)
- 過去走: 研究の土台 rows.parquet(〜2026-11-08)+ その後は正式 SED(`artifacts/source-adoption187/formal-sources/`)
  から作った行。どちらも「対象日の 7 日前まで」しか特徴に効かない(S・B の as-of は研究の関数のまま)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT, ROOT / "scrape/src", ROOT / "scripts/roi_loop"):
    sys.path.insert(0, str(p))

from horseracing_scrape.jrdb.ids import race_id_from_key  # noqa: E402
from horseracing_training.market_ev import market_structure  # noqa: E402
from scripts.jrdb_loop_probe197 import common as J  # noqa: E402
from scripts.jrdb_loop_probe197 import features_b as FB  # noqa: E402
from scripts.jrdb_loop_probe197 import features_k as FK  # noqa: E402
from scripts.jrdb_loop_probe197 import features_s as FS  # noqa: E402

MANIFEST = ROOT / "docs/roi-loop-20261211/forward-v1.json"
ROWS = J.BASE_ROWS
UKC_PEDIGREE = J.ART / "features/ukc_pedigree.parquet"
HISTORY_END = dt.date(2026, 11, 8)  # rows.parquet と研究の保存庫の終わり
FORMAL = ROOT / "artifacts/source-adoption187/formal-sources"
MORNING = ROOT / "artifacts/source-exclusive180/morning8"
OUT = ROOT / "artifacts/roi_loop/forward"
RECORD_BAC = 182
TRACK = {1: "芝", 2: "ダ"}  # 3 = 障害は研究の土台に無い(S・B は欠損)
GOING = {1: "良", 2: "稍", 3: "重", 4: "不"}
SEX = {1: "牡", 2: "牝", 3: "セ"}
STARTED = {0: "finished", 3: "stopped", 4: "disqualified", 5: "finished", 6: "finished"}  # 1 取消・2 除外は出走せず
B_COLUMNS = FB.BASE_COLUMNS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


# ---------- ファイルの所在 ----------
def day_file(kind: str, day: dt.date) -> Path | None:
    """朝のジョブの保存を優先し、無ければ研究の保存庫(1 日 1 ファイル)。"""
    m = MORNING / day.isoformat() / "jrdb-0800/members" / f"{kind}{day:%y%m%d}.txt"
    if m.is_file():
        return m
    d = J.RAW / kind / f"{day:%Y%m%d}"
    files = sorted(d.glob(f"{kind}*.txt")) if d.is_dir() else []
    files = [f for f in files if "_t" not in f.name]
    J.require(len(files) <= 1, f"{kind}_DAY_FILE_AMBIGUOUS:{day}")
    return files[0] if files else None


def raw_sed_days(start: dt.date = J.WINDOW[0], end: dt.date = HISTORY_END) -> list[tuple[dt.date, Path]]:
    """研究の保存庫の SED。11-07・11-08 は翌日版と 7 日後の再取得版の 2 つがあるので、最後に取得した版(正式)を使う。
    それ以前の日は 1 ファイルだけ(研究と同じ)。"""
    out = []
    for d in sorted((J.RAW / "SED").iterdir()):
        try:
            day = dt.datetime.strptime(d.name, "%Y%m%d").date()
        except ValueError:
            continue
        if not start <= day <= end:
            continue
        files = sorted(d.glob("SED*.txt"), key=lambda f: f.stat().st_mtime)
        if files:
            out.append((day, files[-1]))
    return out


def formal_sed_after_history(until: dt.date) -> list[tuple[dt.date, Path]]:
    """HISTORY_END より後〜until の正式 SED。各日の最新の取得回を使う。"""
    out = []
    if not FORMAL.is_dir():
        return out
    for d in sorted(FORMAL.iterdir()):
        try:
            day = dt.date.fromisoformat(d.name)
        except ValueError:
            continue
        if not HISTORY_END < day <= until:
            continue
        attempts = sorted((d / "attempts").glob("*/SED*.txt"))
        if attempts:
            out.append((day, attempts[-1]))
    return out


# ---------- 読み取り ----------
def read_bac(path: Path, day: dt.date) -> pd.DataFrame:
    from horseracing_scrape.jrdb.decode import split_records

    recs, rejected, _ = split_records(path.read_bytes(), RECORD_BAC)
    J.require(not rejected, f"BAC_FRAMING_REJECTED:{path.name}")
    rows = []
    for _l, _r, d in recs:
        rid = race_id_from_key(d[:8].decode("ascii"), file_year=day.year)
        if rid is None:
            continue
        hhmm = J.number(d, 17, 4)
        rows.append({"race_id": rid, "distance": J.number(d, 21, 4), "track_code": J.number(d, 25, 1),
                     "post_min": (hhmm // 100) * 60 + hhmm % 100 if hhmm == hhmm else np.nan})
    return pd.DataFrame(rows).drop_duplicates("race_id", keep="last")


def read_ukc_rows(path: Path, day: dt.date) -> pd.DataFrame:
    from horseracing_scrape.jrdb.ids import horse_id_from_blood_no

    rows = []
    for data in J.records("UKC", path):
        blood = J.text(data, 1, 8)
        if not blood.isdigit() or len(blood) != 8:
            continue
        birth = J.text(data, 158, 8)
        rows.append({"horse_id": horse_id_from_blood_no(blood, race_year=day.year),
                     "sex_code": J.number(data, 45, 1),
                     "birth_year": int(birth[:4]) if birth[:4].isdigit() else np.nan,
                     "sire": J.text(data, 50, 36) or None,
                     "dam": (J.text(data, 86, 36) + "|" + J.text(data, 170, 4)) if J.text(data, 86, 36) else None,
                     "damsire": J.text(data, 122, 36) or None})
    return pd.DataFrame(rows).drop_duplicates("horse_id", keep="last")


def read_kyi_day(path: Path, day: dt.date) -> pd.DataFrame:
    rows = []
    for data in J.records("KYI", path):
        rid, hid = J.race_and_horse(data, day)
        if rid is None:
            continue
        row = {"race_id": rid, "horse_id": hid, "horse_number": J.number(data, 9, 2)}
        for name, (pos, size) in {**FK.NUMERIC, **FK.RANKS}.items():
            row[name] = J.number(data, pos, size)
        row["pred_pace"] = FK.PACE.get(J.text(data, 379, 1), np.nan)
        rows.append(row)
    kyi = pd.DataFrame(rows)
    J.require(not kyi.duplicated(J.KEYS).any(), "KYI_KEYS_AMBIGUOUS")
    return kyi


def read_sed_facts(files: list[tuple[dt.date, Path]]) -> pd.DataFrame:
    """研究の read_sed と同じ列(S の材料)+ 過去の行を作る列。"""
    rows = []
    for day, path in files:
        for data in J.records("SED", path):
            rid, hid = J.race_and_horse(data, day)
            if rid is None:
                continue
            row = {"race_id": rid, "horse_id": hid, "_sed_day": day}
            for name, (pos, size) in {**FS.NUMERIC, **FS.SINGLE}.items():
                row[name] = J.number(data, pos, size)
            row["race_pace"] = FS.PACE.get(J.text(data, 222, 1), np.nan)
            row["uma_pace"] = FS.PACE.get(J.text(data, 223, 1), np.nan)
            row.update(horse_number=J.number(data, 9, 2), distance=J.number(data, 63, 4),
                       track_code=J.number(data, 67, 1), going_code=J.number(data, 70, 2),
                       finish_order=J.number(data, 141, 2), abnormal=J.number(data, 143, 1),
                       odds=J.number(data, 175, 6), race_date_text=J.text(data, 19, 8))
            rows.append(row)
    sed = pd.DataFrame(rows)
    if len(sed):
        J.require(not sed.duplicated(J.KEYS).any(), "SED_KEYS_AMBIGUOUS")
    return sed


# ---------- 過去の行(HISTORY_END より後は SED から) ----------
def history_rows_from_sed(sed: pd.DataFrame, prior: pd.DataFrame, birth: pd.Series) -> pd.DataFrame:
    """rows.parquet と同じ定義で B・S に要る列を作る(平地・出走した馬だけ)。"""
    if sed.empty:
        return pd.DataFrame(columns=B_COLUMNS)
    s = sed[sed.track_code.isin(TRACK) & sed.abnormal.isin(STARTED)].copy()
    s["race_date"] = pd.to_datetime(s.race_date_text, format="%Y%m%d")
    s["track_type"] = s.track_code.map(TRACK)
    s["going"] = (s.going_code // 10).map(GOING)
    s["result_status"] = s.abnormal.map(STARTED)
    s["odds"] = s.odds.where(s.odds > 0)
    s["age"] = age_from_id(s.horse_id, s.race_date.dt.year)
    s = market_structure(s[["race_id", "horse_id", "horse_number", "odds", "race_date", "track_type", "going",
                            "result_status", "finish_order", "distance", "age"]].reset_index(drop=True))
    s["race_date"] = s.race_date.dt.strftime("%Y-%m-%d")  # 研究の土台と同じ文字列
    s["finished"] = s.result_status.eq("finished")
    s["won"] = s.finished & s.finish_order.eq(1.0)
    s["finish_order"] = s.finish_order.where(s.finished)
    s["dist_band"] = pd.cut(s.distance, [0, 1400, 1800, 2200, 10000], right=False,
                            labels=["sprint", "mile", "mid", "long"]).astype(object)
    s["complete_results"] = s.finished.groupby(s.race_id).transform("all") & s.won.groupby(s.race_id).transform("sum").eq(1)
    done = prior.groupby("horse_id").size()
    s = s.sort_values(["horse_id", "race_date", "race_id"]).reset_index(drop=True)
    s["career_starts"] = (s.horse_id.map(done).fillna(0) + s.groupby("horse_id").cumcount()).astype(float)
    return s[B_COLUMNS]


def age_from_id(horse_id: pd.Series, year) -> pd.Series:
    """研究の土台(DB の年齢)は 937,475 行すべてで「レースの年 − 馬 ID の先頭 4 桁」と一致する(2026-12-12 確認)。
    UKC の欠けに左右されないよう、この式で作る。"""
    return (pd.Series(year, index=horse_id.index) - pd.to_numeric(horse_id.str[:4], errors="coerce")).astype(float)


# ---------- 対象日の行 ----------
def target_rows(day: dt.date, kyi: pd.DataFrame, bac: pd.DataFrame, ukc: pd.DataFrame) -> pd.DataFrame:
    t = kyi.merge(bac, on="race_id", how="left", validate="many_to_one")
    t = t.merge(ukc[["horse_id", "sex_code", "birth_year"]], on="horse_id", how="left", validate="many_to_one")
    t["race_date"] = pd.Timestamp(day)
    t["track_type"] = t.track_code.map(TRACK)  # 障害は NaN(研究の土台に無い)
    t["age"] = age_from_id(t.horse_id, day.year)
    t["age_ukc_disagree"] = t.birth_year.notna() & (day.year - t.birth_year != t.age)
    t["sex"] = t.sex_code.map(SEX)
    t["dist_band"] = pd.cut(t.distance, [0, 1400, 1800, 2200, 10000], right=False,
                            labels=["sprint", "mile", "mid", "long"]).astype(object)
    return t


def assemble(day: dt.date, *, rows: pd.DataFrame | None = None, cut_history: dt.date | None = None) -> dict:
    """対象日 1 日分の特徴(主・副の列。副の体重は判断時に TYB から入れる)。

    cut_history: 照合用。rows.parquet をこの日より前で切り、その後〜対象日の 7 日前は SED から作る。
    """
    paths = {k: day_file(k, day) for k in ("KYI", "BAC", "UKC")}
    J.require(all(paths.values()), f"DAY_FILES_MISSING:{ {k: bool(v) for k, v in paths.items()} }")
    kyi, bac = read_kyi_day(paths["KYI"], day), read_bac(paths["BAC"], day)
    ukc_day = read_ukc_rows(paths["UKC"], day)
    tgt = target_rows(day, kyi, bac, ukc_day)

    rows = pd.read_parquet(ROWS, columns=B_COLUMNS) if rows is None else rows
    rows = rows[rows.race_date < day.isoformat()]
    hist_end = cut_history or HISTORY_END
    old = rows[rows.race_date < hist_end.isoformat()] if cut_history else rows
    # 過去走の SED: 研究の保存庫(〜HISTORY_END)と正式 SED(その後)。7 日の遅れは S・B の関数が守る
    last_source = day - dt.timedelta(days=J.LAG_DAYS)
    sed_files = raw_sed_days(end=min(last_source, HISTORY_END))
    sed_files += formal_sed_after_history(last_source)
    sed = read_sed_facts(sed_files)
    birth = pd.concat([ukc_birth_table(), ukc_day.set_index("horse_id").birth_year]).groupby(level=0).last()
    new_from = hist_end if cut_history else HISTORY_END + dt.timedelta(days=1)
    new_sed = sed[sed.race_date_text >= f"{new_from:%Y%m%d}"] if len(sed) else sed
    new = history_rows_from_sed(new_sed, old, birth)
    new = new[new.race_date <= last_source.isoformat()]
    history = pd.concat([old, new], ignore_index=True)

    flat = tgt[tgt.track_type.notna()]
    tb = flat.reindex(columns=B_COLUMNS).copy()
    tb["race_date"] = day.isoformat()
    base = pd.concat([history, tb], ignore_index=True)
    base = base.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)

    # S: 自馬の過去走だけ使うので、対象馬の行に絞って研究の build を呼ぶ
    sb = base[base.horse_id.isin(flat.horse_id)][J.KEYS + ["race_date"]].reset_index(drop=True)
    s_out, _ = FS.build(sb, sed[[c for c in sed.columns if c in FS.NUMERIC or c in FS.SINGLE
                                 or c in ("race_id", "horse_id", "race_pace", "uma_pace")]])
    # B: 産駒の集計は全馬の過去が要る
    ped = pd.read_parquet(UKC_PEDIGREE)
    extra = [read_ukc_rows(p, d)[["horse_id", "sire", "dam", "damsire"]] for d, p in ukc_files_after_history(day)]
    ped = pd.concat([ped, *extra], ignore_index=True).drop_duplicates("horse_id", keep="last")
    b_out, _ = FB.build(base, ped)

    feats = tgt.rename(columns={n: "k_" + n for n in [*FK.NUMERIC, *FK.RANKS, "pred_pace"]})
    feats = feats.merge(s_out, on=J.KEYS, how="left").merge(b_out, on=J.KEYS, how="left")
    def ref(path: Path, **extra) -> dict:
        mtime = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone(dt.timedelta(hours=9)))
        return {**extra, "file": str(path.relative_to(ROOT)), "sha256": sha(path), "mtime": mtime.isoformat(timespec="seconds")}

    inputs = {k: ref(v) for k, v in paths.items()}
    inputs["SED"] = [ref(p, day=str(d)) for d, p in sed_files if d >= HISTORY_END - dt.timedelta(days=1)]
    inputs["rows_parquet_sha256"] = sha(ROWS)
    inputs["ukc_pedigree_sha256"] = sha(UKC_PEDIGREE)
    J.require(not feats.duplicated(J.KEYS).any() and len(feats) == len(kyi), "DAY_ROWS_CHANGED")  # 結合で馬が消えない・増えない
    inputs["audit"] = {"horses": len(feats), "jump_rows": int(feats.track_type.isna().sum()),
                       "bac_missing": int(feats.distance.isna().sum()), "sex_missing": int(feats.sex.isna().sum()),
                       "age_ukc_disagree": int(feats.age_ukc_disagree.sum())}
    return {"features": feats, "inputs": inputs, "n_history_rows_from_sed": int(len(new)),
            "last_source_day": str(last_source)}


_BIRTH: pd.Series | None = None


def ukc_birth_table() -> pd.Series:
    """全 UKC の生年(研究の保存庫+朝のジョブ)。キャッシュは入力の一覧ごと。"""
    global _BIRTH
    if _BIRTH is not None:
        return _BIRTH
    files = [(d, p) for d, p in J.raw_days("UKC", end=dt.date(2100, 1, 1))]
    files += [(dt.date.fromisoformat(m.parent.parent.parent.name), m)
              for m in sorted(MORNING.glob("*/jrdb-0800/members/UKC*.txt"))]
    key = hashlib.sha256("".join(f"{p}:{p.stat().st_size}" for _d, p in files).encode()).hexdigest()[:16]
    cache = OUT / "cache" / f"ukc_birth_{key}.parquet"
    if cache.is_file():
        _BIRTH = pd.read_parquet(cache).set_index("horse_id").birth_year
        return _BIRTH
    parts = [read_ukc_rows(p, d)[["horse_id", "birth_year"]] for d, p in files]
    t = pd.concat(parts, ignore_index=True).drop_duplicates("horse_id", keep="last")
    cache.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(cache, index=False)
    _BIRTH = t.set_index("horse_id").birth_year
    return _BIRTH


def ukc_files_after_history(day: dt.date) -> list[tuple[dt.date, Path]]:
    out = [(d, p) for d, p in J.raw_days("UKC", start=HISTORY_END + dt.timedelta(days=1), end=day)]
    seen = {d for d, _ in out}
    for m in sorted(MORNING.glob("*/jrdb-0800/members/UKC*.txt")):
        d = dt.date.fromisoformat(m.parent.parent.parent.name)
        if HISTORY_END < d <= day and d not in seen:
            out.append((d, m))
    return sorted(out)


# ---------- 凍結した列と f̄ ----------
def model_matrix(feats: pd.DataFrame, arm: str, man: dict) -> pd.DataFrame:
    cols = man["features"][arm]["columns"]
    x = feats.copy()
    for c, cats in man["category_maps"].items():
        if c in x and c in cols:
            x[c] = x[c].map({v: i for i, v in enumerate(cats)}).fillna(-1).astype("int8")
    for c in cols:
        if c not in x:
            x[c] = np.nan
    x = x[cols]
    for c in cols:
        want = man["features"][arm]["dtypes"][c]
        if str(x[c].dtype) != want:
            x[c] = x[c].astype(want)
    return x


def raw_scores(x: pd.DataFrame, arm: str, man: dict) -> pd.DataFrame:
    out = {}
    for name, m in man["models"].items():
        if m["arm"] != arm:
            continue
        path = ROOT / m["file"]
        J.require(sha(path) == m["sha256"], f"MODEL_SHA_CHANGED:{name}")
        out[name] = lgb.Booster(model_file=str(path)).predict(x, raw_score=True)
    return pd.DataFrame(out, index=x.index)


def build(day: dt.date, *, out_root: Path = OUT, push: bool = False) -> dict:
    man = manifest()
    J.require(sha(MANIFEST) == man_sha(), "MANIFEST_CHANGED")
    res = assemble(day)
    feats = res["features"]
    x = model_matrix(feats, "main", man)
    r = raw_scores(x, "main", man)
    out = feats[["race_id", "horse_id", "horse_number"]].copy()
    out["f_main"] = r.mean(axis=1).to_numpy()
    for c in r:
        out[c] = r[c].to_numpy()
    root = out_root / day.isoformat()
    root.mkdir(parents=True, exist_ok=True)
    fpath, xpath = root / "f.parquet", root / "features.parquet"
    J.require(not fpath.exists(), f"ALREADY_FROZEN:{fpath}")  # 朝の固定は 1 回だけ(作り直しは verify で別の場所に)
    out.to_parquet(fpath, index=False)
    feats.to_parquet(xpath, index=False)
    rec = {"kind": "f_freeze", "version": man["version"], "date": day.isoformat(),
           "created_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"),
           "manifest_sha256": man_sha(), "f_sha256": sha(fpath), "features_sha256": sha(xpath),
           "inputs": res["inputs"], "n_horses": len(out), "n_races": int(out.race_id.nunique()),
           "n_history_rows_from_sed": res["n_history_rows_from_sed"], "last_source_day": res["last_source_day"],
           "code_sha256": code_shas()}
    with open(out_root / "freeze.jsonl", "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    if push:
        import ledger

        line = {k: rec[k] for k in ("kind", "version", "date", "created_at", "manifest_sha256", "f_sha256",
                                    "features_sha256", "n_horses", "n_races", "last_source_day", "code_sha256")}
        line["input_sha256"] = {k: v["sha256"] for k, v in rec["inputs"].items() if isinstance(v, dict) and "sha256" in v}
        line["sed_sha256"] = [x["sha256"] for x in rec["inputs"]["SED"]]
        ledger.append("freeze.jsonl", json.dumps(line), True)
    return rec


CODE = ("daily.py", "decide.py", "settle.py", "capture.py", "cycle.py", "ledger.py")


def code_shas() -> dict:
    """記録に使うコード(朝の固定の行に入れて push する=記録中にコードを変えたら台帳で分かる)。"""
    here = Path(__file__).resolve().parent
    return {n: sha(here / n) for n in CODE if (here / n).exists()}


def man_sha() -> str:
    return sha(MANIFEST)


# ---------- 照合 ----------
def parity(day: dt.date, cut_history: dt.date | None = None) -> dict:
    """研究の行列(N.load)と、日次の経路の行列・raw score を対象日の馬で比べる。"""
    import new_info_study as N

    man = manifest()
    h, _g = N.load()
    ref = h[h.race_date == pd.Timestamp(day)].reset_index(drop=True)
    res = assemble(day, cut_history=cut_history)
    mine = res["features"]
    rep = {"day": str(day), "cut_history": str(cut_history) if cut_history else None,
           "research_rows": len(ref), "daily_rows": len(mine)}
    m = ref[J.KEYS].merge(mine[J.KEYS].assign(_in=1), on=J.KEYS, how="left")
    rep["research_rows_missing_in_daily"] = int(m._in.isna().sum())
    both = ref.merge(mine[J.KEYS], on=J.KEYS)
    mine_b = both[J.KEYS].merge(mine, on=J.KEYS, how="left")
    for arm in ("main", "sub"):
        cols = man["features"][arm]["columns"]
        a = both[cols].reset_index(drop=True)
        b_in = mine_b.copy()
        if arm == "sub":  # 照合では研究と同じ DB 体重を入れる(当日は TYB)
            b_in = b_in.merge(both[J.KEYS + ["weight", "weight_diff"]], on=J.KEYS)
        b = model_matrix(b_in, arm, man).reset_index(drop=True)
        diff = {c: int((~((a[c] == b[c]) | (a[c].isna() & b[c].isna()))).sum()) for c in cols}
        rep[f"{arm}_columns_differing"] = {c: n for c, n in diff.items() if n}
        ra, rb = raw_scores(a, arm, man), raw_scores(b, arm, man)
        rep[f"{arm}_raw_max_abs_diff"] = float(np.abs(ra.to_numpy() - rb.to_numpy()).max()) if len(ra) else None
        rep[f"{arm}_raw_bit_equal"] = bool(np.array_equal(ra.to_numpy(), rb.to_numpy()))
    return rep


def rows_check(start: dt.date, end: dt.date) -> dict:
    """SED から作った過去の行を、研究の土台 rows.parquet の同じ期間と全列で比べる。"""
    rows = pd.read_parquet(ROWS, columns=B_COLUMNS)
    old = rows[rows.race_date < start.isoformat()]
    ref = rows[(rows.race_date >= start.isoformat()) & (rows.race_date <= end.isoformat())]
    sed = read_sed_facts(raw_sed_days(start, end))
    mine = history_rows_from_sed(sed, old, ukc_birth_table())
    m = ref.merge(mine, on=J.KEYS, how="outer", suffixes=("_r", "_m"), indicator=True)
    rep = {"start": str(start), "end": str(end), "research_rows": len(ref), "sed_rows": len(mine),
           "only_research": int(m._merge.eq("left_only").sum()), "only_sed": int(m._merge.eq("right_only").sum())}
    both = m[m._merge.eq("both")]
    for c in B_COLUMNS:
        if c in J.KEYS:
            continue
        a, b = both[c + "_r"], both[c + "_m"]
        if c in ("q",):
            bad = ~(np.isclose(a.astype(float), b.astype(float), rtol=0, atol=1e-12) | (a.isna() & b.isna()))
        else:
            bad = ~((a.astype(object) == b.astype(object)) | (a.isna() & b.isna()))
        rep[c] = int(bad.sum())
    rep["examples_only_research"] = m[m._merge.eq("left_only")][J.KEYS + ["race_date_r", "result_status_r"]].head(5).astype(str).values.tolist()
    rep["examples_only_sed"] = m[m._merge.eq("right_only")][J.KEYS + ["race_date_m", "result_status_m"]].head(5).astype(str).values.tolist()
    return rep


def leak_check(day: dt.date) -> dict:
    """対象日の 7 日前より後の過去の行を全部消しても、特徴が 1 つも変わらないこと。"""
    full = assemble(day)["features"]
    rows = pd.read_parquet(ROWS, columns=B_COLUMNS)
    cut = (day - dt.timedelta(days=J.LAG_DAYS)).isoformat()
    trimmed = assemble(day, rows=rows[rows.race_date <= cut])["features"]
    cols = [c for c in full.columns if c.startswith(("jrdb197_s_", "jrdb197_b_"))]
    a, b = full.sort_values(J.KEYS)[cols].reset_index(drop=True), trimmed.sort_values(J.KEYS)[cols].reset_index(drop=True)
    same = ((a == b) | (a.isna() & b.isna())).all().all()
    return {"day": str(day), "rows_dropped": int((rows.race_date > cut).sum() - (rows.race_date >= day.isoformat()).sum()),
            "features_identical": bool(same)}


if __name__ == "__main__":
    cmd, day = sys.argv[1], dt.date.fromisoformat(sys.argv[2])
    if cmd == "build":
        print(json.dumps(build(day, push="--push" in sys.argv[3:]), ensure_ascii=False, indent=1))
    elif cmd == "parity":
        cut = dt.date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else None
        print(json.dumps(parity(day, cut), ensure_ascii=False, indent=1))
    elif cmd == "rows":
        print(json.dumps(rows_check(day, dt.date.fromisoformat(sys.argv[3])), ensure_ascii=False, indent=1))
    elif cmd == "leak":
        print(json.dumps(leak_check(day), ensure_ascii=False, indent=1))
