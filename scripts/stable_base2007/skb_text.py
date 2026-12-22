"""過去走の JRDB 特記(SKB:パドック・脚元・レース内容の短い文章)を、次のレースで使える数値にする(研究用・本番では使わない)。

- 読むもの:手元にある SKB の年度パック(1999〜2025 年)。DB も通信も使わない。
- 使ってよい走り:対象のレースの 7 日以上前の走りだけ(SKB は翌週の木曜 16 時ごろに配られる)。今走の文章は読まない。
- items:決めた語があるかどうか(PADDOCK・LEG・RACE)。前走の値と、直近 3 走の平均。
  語の一覧は 2009・2014・2020・2025 年の出現回数だけを見て決め、着順は見ていない。
- text:前走の文章の 2〜3 文字の並びと特記・馬具のコードから、土台の予測の外れを当てるリッジ回帰の点数。
  半期ごとに、それより前の半期の「土台の予測と着順」だけで学ぶ。前走の点数と、直近 3 走の平均。

    live/.venv/bin/python -m scripts.stable_base2007.skb_text runs
    live/.venv/bin/python -m scripts.stable_base2007.skb_text alpha --label win   # と top3。2013〜2018 年だけで強さを決める
    live/.venv/bin/python -m scripts.stable_base2007.skb_text features
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import sqlite3
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

from scripts import validation_ledger as vl
from scripts.jrdb_morning184.common import file_sha

from . import place_stage as P
from .build import require

ROOT = vl.ROOT
RAW = ROOT / "artifacts/jrdb-archive200"
HOME = ROOT / "artifacts/stable-base2007/skb-text"
RECORD, LAG_DAYS = 302, 7
TEXTS = {"paddock": 114, "leg": 154, "gear": 194, "race": 234}
CODES = tuple(27 + 3 * i for i in range(14)) + tuple(274 + 3 * i for i in range(6))  # special 6, gear 8, legs 6
PADDOCK = {
    "fit": "仕上がる|仕上がり○|デキ○|デキ上向|上向く|張り○", "not_ready": "余裕残|余裕あり|お釣り|重め|重目|重く|太め|太い",
    "belly": "腹ボテ", "stiff": "硬", "supple": "柔軟|しなやか", "plump": "フックラ", "waist_weak": "腰甘", "waist_good": "腰○",
    "hind_weak": "トモ甘|トモ流|トモ腰甘", "hind_good": "トモ○|トモ大|トモ腰○", "nervous": "煩い|発汗|力む|引っ掛|イレ込|入れ込",
    "thin": "薄|寂し|ガレ", "small": "小柄", "short_step": "踏み?込み?(?:浅|緩|硬)", "gait_stiff": "捌き硬|蹴り弱", "tall_waist": "腰高",
    "after_rest": "休み明け", "flat": "平凡|物足り|一息|変わってこ|変わらず|平行線", "blinker": "ブリンカ|チーク|シャドー",
}
LEG = {
    "nothing": "特になし", "bandage": "バンデ|バンテ|バン$", "bandage_off": "外す", "shin": "ソエ", "splint": "骨瘤", "big": "大(?!丈)",
    "swollen": "腫", "gait": "歩様(?:一息|悪|硬)", "hind_sways": "トモ流|ブレ|交差|二度踏", "front_stiff": "前捌き硬",
    "short_step": "踏み?込み?(?:浅|緩)",
}
RACE = {
    "slow_start": "出遅|S一息|ダッシュ付か|アオ|出負|躓|立ち遅", "good_start": "好発|スッと|二脚", "no_speed": "行き脚な|行き脚付か|も行け",
    "pulled": "掛り|掛か|引っ掛|折り合い欠", "blocked": "不利|挟|詰ま|狭|接触|ぶつ|壁|捌け|捌き手間|進路|窮屈|前が",
    "wide": "外回|外々|大外", "inside_saved": "ロスなく", "drifted": "ヨレ|モタ|フラ|ササ|膨ら", "head_high": "頭高",
    "faded": "後退|余力な|バッタリ|脚上が|踏ん張れ|一杯|失速", "passive": "流れ込", "dull": "伸びず|伸びはな|伸びもな|伸びな|脚もな|脚はな|見所な",
    "slow_gain": "ジリ|(?<!S)一息|今一", "held_on": "渋太|食い下|粘|踏ん張(?!れ|りが効か)|バテず|押し切|凌", "kick": "鋭|差し切|追い込|突き抜|脚伸ば|良く伸|グイ|抜け出",
    "no_room_to_spare": "余裕な|追走手間|追走に余裕",
}
PLACES = (("先手|逃げ|ハナ", 0.0), ("番手", 0.15), ("好位|先行|先団", 0.3), ("中団", 0.55), ("馬群", 0.65), ("後方", 0.85), ("シンガリ", 1.0))
FRONT, BACK = "先行有利|先行決着|前残", "差し|追込|追い込み|決め手|切れ勝負|消耗"
ITEMS = [f"skb_p_{k}" for k in PADDOCK] + [f"skb_l_{k}" for k in LEG] + [f"skb_r_{k}" for k in RACE] + [
    "skb_r_position", "skb_against_pace"]
SCORES = [f"skb_text_{h}_{w}" for h in ("win", "top3") for w in ("last", "mean3")]
SINCE = ["skb_days_since", "skb_runs3"]
COLUMNS = {"items": [f"{i}_{w}" for i in ITEMS for w in ("last", "mean3")] + SINCE}
COLUMNS["both"] = COLUMNS["items"] + SCORES
ALPHAS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
ALPHA_HALVES = tuple(f"{y}-{m}" for y in range(2013, 2019) for m in ("01", "07"))


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("〇", "○").replace(" ", "").strip()


def packs():
    """(year, zip bytes sha, path) of every SKB year pack kept by the raw archive; one zip per year."""
    rows = sqlite3.connect(f"file:{RAW / 'catalog.sqlite3'}?mode=ro", uri=True).execute(
        "select year, receipt_sha from targets where kind='SKB' and variant='archive' and outcome='CAPTURED'").fetchall()
    out = {}
    for year, receipt in rows:
        r = json.loads((RAW / "raw/receipts" / f"{receipt}.json").read_text())
        if r["response_name"].endswith(".zip"):
            require(year not in out, "SKB_TWO_PACKS")
            path = Path(r["raw_path"])
            require(file_sha(path) == r["raw_sha256"], "SKB_PACK_SHA")
            out[year] = (r["raw_sha256"], path)
    require(sorted(out) == list(range(1999, 2026)), "SKB_YEARS")
    return dict(sorted(out.items()))


def decode(raw, day):
    """One row per JRA runner of one day's file."""
    records, rejected, _ = split_records(raw, RECORD)
    require(not rejected, f"SKB_FRAMING: {day}")
    out = []
    for *_, data in records:
        race = race_id_from_key(data[:8].decode("ascii"), file_year=day.year)
        if race is None:
            continue
        require(data[18:26] == day.strftime("%Y%m%d").encode(), f"SKB_DAY: {day}")
        row = {"day": day, "race_id": race, "horse_id": horse_id_from_blood_no(data[10:18].decode("ascii"), race_year=day.year)}
        for name, at in TEXTS.items():
            row[name] = clean(data[at - 1:at + 39].decode("cp932", errors="ignore"))
        row["codes"] = " ".join(f"c{'sg'[i > 5] if i < 14 else 'l'}{c}" for i, at in enumerate(CODES)
                                if (c := data[at - 1:at + 2].decode("ascii", errors="ignore").strip()) and c != "000")
        out.append(row)
    return out


def runs(home=HOME):
    rows, shas = [], {}
    for year, (sha, path) in packs().items():
        shas[year] = sha
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
            for name in sorted(z.namelist()):
                day = dt.datetime.strptime(Path(name).stem[-6:], "%y%m%d").date()
                require(day.year == year, f"SKB_NAME: {name}")
                rows += decode(z.read(name), day)
    t = pd.DataFrame(rows)
    t["day"] = pd.to_datetime(t.day)
    t = t.dropna(subset=["horse_id"])
    require(not t.duplicated(["race_id", "horse_id"]).any(), "SKB_KEYS")
    t = t.sort_values(["horse_id", "day", "race_id"], kind="stable").reset_index(drop=True)
    Path(home).mkdir(parents=True, exist_ok=True)
    t.to_parquet(Path(home) / "runs.parquet", index=False)
    (Path(home) / "runs.json").write_text(json.dumps({"rows": len(t), "packs": shas, "sha256": file_sha(Path(home) / "runs.parquet")}, indent=1))
    return t


def item_values(t):
    """Per source run: 0/1 for each fixed word group, the position in the race and whether the pace was against it."""
    out = pd.DataFrame(index=t.index)
    for prefix, column, words in (("p", "paddock", PADDOCK), ("l", "leg", LEG), ("r", "race", RACE)):
        known = t[column].ne("")
        for name, pattern in words.items():
            out[f"skb_{prefix}_{name}"] = t[column].str.contains(f"(?:{pattern})", regex=True).astype(float).where(known)
    place = pd.Series(np.nan, index=t.index)
    first = pd.Series(np.inf, index=t.index)
    for pattern, value in PLACES:  # the first position named in the comment
        at = t.race.str.extract(f"^(.*?)(?:{pattern})")[0].str.len().astype(float).fillna(np.inf)
        place, first = place.where(at >= first, value), np.minimum(first, at)
    out["skb_r_position"] = place
    bias = t.gear.str.contains(FRONT, regex=True).astype(float) - t.gear.str.contains(BACK, regex=True).astype(float)
    out["skb_against_pace"] = bias * (place - 0.5)
    return out[ITEMS]


def link(target, sources, lag=LAG_DAYS):
    """n x 3 row numbers in `sources` (sorted by horse, day) of the last three runs at least `lag` days before; -1 = none."""
    require(sources.horse_id.is_monotonic_increasing, "SKB_SOURCE_ORDER")
    left = pd.DataFrame({"horse_id": target.horse_id.astype(str).to_numpy(), "row": np.arange(len(target)),
                         "cut": pd.to_datetime(target.race_date).to_numpy() - np.timedelta64(lag, "D")}).sort_values("cut", kind="stable")
    right = pd.DataFrame({"horse_id": sources.horse_id.astype(str).to_numpy(), "at": np.arange(len(sources)),
                          "day": sources.day.to_numpy()}).sort_values(["day", "at"], kind="stable")
    left["cut"], right["day"] = left.cut.astype("datetime64[ns]"), right.day.astype("datetime64[ns]")
    hit = pd.merge_asof(left, right, left_on="cut", right_on="day", by="horse_id", direction="backward")
    last = np.full(len(target), -1)
    last[hit.row.to_numpy()] = hit["at"].fillna(-1).astype(int).to_numpy()
    out = np.column_stack([last, last - 1, last - 2])
    horse, own = sources.horse_id.astype(str).to_numpy(), target.horse_id.astype(str).to_numpy()
    for i in range(3):
        bad = out[:, i] < 0
        out[bad, i] = -1
        out[~bad & (horse[out[:, i]] != own), i] = -1
    return out


def last_and_mean(values, at):
    """values: per source run; the last run's value and the mean of the last three (known ones)."""
    v = np.where(at[..., None] >= 0, np.asarray(values, float)[at], np.nan)
    count = np.isfinite(v).sum(1)
    mean = np.divide(np.nansum(v, axis=1), count, out=np.full(count.shape, np.nan), where=count > 0)
    return v[:, 0], mean


def vectors(t):
    """Sparse text of every source run: 2-3 letter pieces per field, plus the codes. Hashing: nothing is learned here."""
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer

    parts = [HashingVectorizer(analyzer="char", ngram_range=(2, 3), n_features=2**16, binary=True, alternate_sign=False,
                               lowercase=False, norm="l2", dtype=np.float32).transform(t[c]) for c in ("paddock", "leg", "race")]
    parts.append(HashingVectorizer(analyzer=str.split, n_features=2**13, binary=True, alternate_sign=False, norm="l2",
                                   dtype=np.float32).transform(t.codes))
    return sparse.hstack(parts, format="csr")


def ridge(x, y, p, alpha):
    """One Newton step of a logistic regression from the known probabilities p: weights for the pieces of text."""
    from sklearn.linear_model import Ridge

    w = p * (1 - p)
    return Ridge(alpha=alpha, solver="sparse_cg", tol=1e-4, random_state=0).fit(x, (y - p) / w, sample_weight=w)


def _loss(p, y):
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _material(home):
    data, rows_sha = P.frame()
    t = pd.read_parquet(Path(home) / "runs.parquet")
    return data, t, link(data, t), rows_sha


def alpha(label, home=HOME):
    """Losses of every strength for one label on 2013-2018 only (before every scored half)."""
    data, t, at, _ = _material(home)
    x, found = vectors(t), {}
    for head in (P.HEADS[P.LABELS.index(label)],):
        y, p = data[label].to_numpy(float), np.clip(data[head].to_numpy(float), 1e-4, 1 - 1e-4)
        for a in ALPHAS:
            total = n = 0
            for half in ALPHA_HALVES[::2]:
                # a whole year at a time is enough to choose one number
                own = data.half.str[:4].eq(half[:4]).to_numpy() & (at[:, 0] >= 0)
                earlier = data.half.lt(half).to_numpy() & (at[:, 0] >= 0)
                m = ridge(x[at[earlier, 0]], y[earlier], p[earlier], a)
                s = m.predict(x[at[own, 0]])
                q = 1 / (1 + np.exp(-(P._logit(p[own]) + s)))
                total += (_loss(q, y[own]) - _loss(p[own], y[own])) * own.sum()
                n += own.sum()
            found[f"{a:g}"] = total / n
            print(label, a, round(total / n, 6), flush=True)
    (Path(home) / f"alpha-{label}.json").write_text(json.dumps({"change_in_binary_loss": found, "years": "2013-2018"}, indent=1))


def strength(home=HOME):
    """The strength with the lowest sum of the two labels' losses."""
    found = [json.loads((Path(home) / f"alpha-{label}.json").read_text())["change_in_binary_loss"] for label in ("win", "top3")]
    return float(min(found[0], key=lambda a: found[0][a] + found[1][a]))


def features(home=HOME):
    """One row per horse of the stage's table (same order), every column known before the race."""
    data, t, at, rows_sha = _material(home)
    chosen = strength(home)
    out = data[["race_date", "race_id", "horse_id", "horse_number", "half"]].copy()
    values = item_values(t).to_numpy(float)
    last, mean = last_and_mean(values, at)
    made = {}
    for i, name in enumerate(ITEMS):
        made[f"{name}_last"], made[f"{name}_mean3"] = last[:, i], mean[:, i]
    day = t.day.to_numpy().astype("datetime64[D]")
    gap = (pd.to_datetime(data.race_date).to_numpy().astype("datetime64[D]") - day[at[:, 0]]).astype(float)
    require((gap[at[:, 0] >= 0] >= LAG_DAYS).all(), "SKB_FUTURE_SOURCE")
    made["skb_days_since"] = np.where(at[:, 0] >= 0, gap, np.nan)
    made["skb_runs3"] = (at >= 0).sum(1).astype(float)
    x = vectors(t)
    for label, head in (("win", P.HEADS[0]), ("top3", P.HEADS[2])):
        y, p = data[label].to_numpy(float), np.clip(data[head].to_numpy(float), 1e-4, 1 - 1e-4)
        one, three = np.full(len(data), np.nan), np.full(len(data), np.nan)
        for half in sorted(data.half.unique())[1:]:
            earlier, own = data.half.lt(half).to_numpy() & (at[:, 0] >= 0), data.half.eq(half).to_numpy()
            m = ridge(x[at[earlier, 0]], y[earlier], p[earlier], chosen)
            need = np.unique(at[own][at[own] >= 0])
            score = np.full((len(t), 1), np.nan)
            score[need, 0] = m.predict(x[need])
            a, b = last_and_mean(score, at[own])
            one[own], three[own] = a[:, 0], b[:, 0]
        made[f"skb_text_{label}_last"], made[f"skb_text_{label}_mean3"] = one, three
    out = pd.concat([out, pd.DataFrame(made, index=out.index)[COLUMNS["both"]].astype("float32")], axis=1)
    out.to_parquet(Path(home) / "features.parquet", index=False)
    receipt = {"rows": len(out), "alpha": chosen, "rows_receipt_sha": rows_sha, "sha256": file_sha(Path(home) / "features.parquet"),
               "runs": json.loads((Path(home) / "runs.json").read_text())["sha256"],
               "with_a_run": {h: round(float((at[:, 0] >= 0)[data.half.eq(h)].mean()), 4) for h in sorted(data.half.unique())}}
    (Path(home) / "features.json").write_text(json.dumps(receipt, indent=1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("runs")
    sub.add_parser("alpha").add_argument("--label", required=True, choices=("win", "top3"))
    sub.add_parser("features")
    a = p.parse_args(argv)
    if a.command == "runs":
        print(len(runs()))
    elif a.command == "alpha":
        alpha(a.label)
    else:
        print(features().shape)


if __name__ == "__main__":
    main()
