"""調教・馬場・回数を補正に足すと、時点ごとの勝つ確率の精度が上がるか(2026-12-19・開発 2010〜2018 だけ)。

  training/.venv/bin/python scripts/roi_loop/info_screen/screen.py check            # 足す列・公開時刻の除外・行の対応
  training/.venv/bin/python scripts/roi_loop/info_screen/screen.py fit ARM SEED [w]  # 補正 f を 2001〜2018 で毎年学び直し
  training/.venv/bin/python scripts/roi_loop/info_screen/screen.py score            # 1 回だけ集計

手順は docs/roi-loop-20261211/info-screen-prereg.json(計算の前に台帳へ)。
- 補正 f の作り方は winplace の entries.fit と同じ(基準 = 保存済みの f_nw・f_w)。違いは足す列だけ。
- 足す列(JRDB・220 で作った表): C = 調教 CHA(時計 4・指数 4)/ K = 馬場 KAB(17)/ E = 回数 KKA(馬・騎手・調教師など 98)/ A = 全部。
- 前日 23:30 の判断に間に合わない日(ファイルの時刻が前日 23:00 以降)は、その種類の列を空にする。
- 時点 = 前日(prev)・10 時(t10)は馬体重なしの f、30 分前(tyb)は馬体重ありの f に足す。
- 精度 = 時点のオッズと f からその年より前だけで作った勝つ確率(条件付きロジット)の、勝ち馬の −log p(レース平均)。
  基準との差を 2010〜2018 年で集計。区間は開催日の復元抽出 95%。回収率は見ない。
- 進む条件(時点・組ごと): 差 < 0・区間の上端 < 0・9 年中 7 年以上で負。
2019 年以降は読み込む時点で捨てる。
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/roi_loop/winplace"))
import entries as E  # noqa: E402  (scripts/roi_loop と timed もここで path に入る)
import dev as D  # noqa: E402
import new_info_study as N  # noqa: E402
import r6  # noqa: E402

SRC = ROOT / "artifacts/jrdb-untested220"
OUT = ROOT / "artifacts/roi_loop/info_screen"
DOC = ROOT / "docs/roi-loop-20261211/info-screen.json"
KEYS = E.KEYS
GROUPS = {"H": "CHA", "HX": "CHA", "B": "KAB", "E": "KKA", "E3": "KKA"}
ARMS = {"C": ["H", "HX"], "K": ["B"], "E": ["E", "E3"], "A": ["H", "HX", "B", "E", "E3"]}
TPS = {"prev": False, "t10": False, "tyb": True}  # 時点 → 馬体重ありの f か
EVAL = range(2010, 2019)
SEEDS = D.SEEDS
BOOT = 2000


def late_days(kind: str) -> set[pd.Timestamp]:
    """ファイルの時刻が、そのレース日の前日 23:00 以降の日(前日 23:30 の判断に間に合わない)。"""
    f = pd.read_parquet(SRC / f"raw/{kind}.parquet", columns=["file_day", "member", "member_time"]).drop_duplicates("member")
    day = pd.to_datetime(f.file_day)
    late = pd.to_datetime(f.member_time) >= day - pd.Timedelta(hours=1)
    return set(day[late].dt.normalize())


def extra(arm: str, keys: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """keys(race_id・horse_id・race_date)に、組 arm の列を付ける。間に合わない日は空。"""
    x, cols = keys[KEYS + ["race_date"]].copy(), []
    for g in ARMS[arm]:
        t = pd.read_parquet(SRC / f"features/{g}.parquet")
        c = [n for n in t.columns if n not in KEYS]
        x = x.merge(t, on=KEYS, how="left", validate="many_to_one")
        bad = x.race_date.dt.normalize().isin(late_days(GROUPS[g]))
        x.loc[bad, c] = np.nan
        cols += c
    return x[KEYS + cols], cols


def check() -> None:
    h, e, feats = E.tables(False)
    rep = {"base_feats": len(feats)}
    for arm in ARMS:
        xh, cols = extra(arm, h)
        yr = h.race_date.dt.year
        cov = xh[cols].notna().any(axis=1).groupby(yr.to_numpy()).mean()
        rep[arm] = {"cols": len(cols), "dup_with_base": sorted(set(cols) & set(feats)),
                    "coverage_2009_2018": {int(k): round(float(v), 3) for k, v in cov.items() if 2009 <= k <= 2018}}
    rep["late_days"] = {k: sum(1 for d in late_days(k) if d.year <= 2018) for k in ("CHA", "KAB", "KKA")}
    print(json.dumps(rep, ensure_ascii=False, indent=1))


def fit(arm: str, seed: int, w: bool) -> None:
    N.PARAMS.update(seed=seed, num_threads=3)
    h, e, feats = E.tables(w)
    xh, cols = extra(arm, h)
    xe, _ = extra(arm, e)
    h = pd.concat([h.reset_index(drop=True), xh[cols].reset_index(drop=True)], axis=1)
    e = pd.concat([e.reset_index(drop=True), xe[cols].reset_index(drop=True)], axis=1)
    feats = feats + cols
    d, rows = h.race_date, []
    for y in range(E.FIRST, E.LAST + 1):
        s, v0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y - 1}-01-01"), pd.Timestamp(f"{y}-12-31")
        tr, va, pr = (d < v0).to_numpy(), ((d >= v0) & (d < s)).to_numpy(), ((d >= s) & (d <= t1)).to_numpy()
        bst = N.fit_win(h, feats, tr, va)
        x = e[e.race_date.dt.year == y]
        for part, on in ((h.loc[pr], True), (x, False)):
            rows.append(part[KEYS + ["horse_number"]].assign(
                f=bst.predict(part[feats].astype(float), raw_score=True, num_iteration=bst.best_iteration), started=on))
        print(arm, seed, w, y, bst.best_iteration, flush=True)
    out = OUT / arm / ("f_w" if w else "f_nw")
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / f"f_{seed}.parquet", index=False)


def nll_by_race(d: pd.DataFrame) -> pd.Series:
    """2010〜2018 年の各レースの、勝ち馬の −log p(p は年より前だけで作った [log q, f] の条件付きロジット)。"""
    hit = (d.U_win > 0).astype(float)
    tot = hit.groupby(d.race_id).transform("sum")
    yw = (hit / tot.where(tot > 0)).fillna(0.0).to_numpy()
    rid = d.race_id.to_numpy()
    out = []
    for y in EVAL:
        tr, te = (d.year < y).to_numpy(), (d.year == y).to_numpy()
        keep = tr & (tot > 0).to_numpy()
        a = d[keep]
        starts = np.flatnonzero(np.r_[True, a.race_id.to_numpy()[1:] != a.race_id.to_numpy()[:-1]])
        th = r6._clogit(np.c_[np.log(a.qw), a.f], yw[keep], starts)
        b = d[te & (tot > 0).to_numpy()]
        p = r6._softmax(np.c_[np.log(b.qw), b.f] @ th, b.race_id)
        wy = yw[te & (tot > 0).to_numpy()]
        out.append(pd.Series(-(wy * np.log(p)), index=rid[te & (tot > 0).to_numpy()]).groupby(level=0).sum())
    return pd.concat(out)


def frame_with(tp: str, where: Path, panel: pd.DataFrame) -> pd.DataFrame:
    D.OUT = where  # f の置き場所だけを替える(パネルは基準の場所から読んだものを渡す)
    return D.frame(tp, panel)


def score() -> None:
    if DOC.exists():
        raise SystemExit("ALREADY_SCORED(1 回だけ)")
    panel = D.panel()
    rep = {"tps": {}, "scored_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")}
    rng = np.random.default_rng(20261219)
    base_dir = D.OUT
    for tp in TPS:
        b = frame_with(tp, base_dir, panel)
        nb = nll_by_race(b)
        day = b.drop_duplicates("race_id").set_index("race_id").race_date.reindex(nb.index).dt.normalize()
        rep["tps"][tp] = {"races": int(len(nb)), "base_nll": float(nb.mean()), "arms": {}}
        for arm in ARMS:
            a = frame_with(tp, OUT / arm, panel)
            if not a.race_id.drop_duplicates().reset_index(drop=True).equals(b.race_id.drop_duplicates().reset_index(drop=True)):
                raise SystemExit(f"RACE_SET_DIFFERS:{tp}:{arm}")
            dif = (nll_by_race(a) - nb).reindex(nb.index)
            dd, nd = dif.groupby(day).sum().to_numpy(), dif.groupby(day).size().to_numpy()
            bs = []
            for _ in range(BOOT):
                i = rng.integers(0, len(dd), len(dd))
                bs.append(dd[i].sum() / nd[i].sum())
            by = dif.groupby(day.dt.year).mean()
            r = {"diff": float(dif.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
                 "years_negative": int((by < 0).sum()), "by_year": {int(k): round(float(v), 5) for k, v in by.items()}}
            r["advance"] = bool(r["diff"] < 0 and r["ci95"][1] < 0 and r["years_negative"] >= 7)
            rep["tps"][tp]["arms"][arm] = r
            print(tp, arm, json.dumps({k: v for k, v in r.items() if k != "by_year"}), flush=True)
    D.OUT = base_dir
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "fit":
        fit(sys.argv[2], int(sys.argv[3]), sys.argv[4:] == ["w"])
    elif cmd == "score":
        score()
