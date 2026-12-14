"""展開・脚質のレース単位の列(PACE_RACE)を足すと、確定市場への上積みが増えるか(2026-12-14・探索・記述のみ)。

  training/.venv/bin/python scripts/roi_loop/pace_race.py fit V|F2
  training/.venv/bin/python scripts/roi_loop/pace_race.py report   # → docs/roi-loop-20261211/pace-race.json

group_contrib.py と同じ枠組み・同じ折り・同じ seed。比べるのは
- ALL+PACE_RACE − ALL(すでにある全部に、レース単位の展開を足す)
- F0+PACE+PACE_RACE − F0+PACE(展開・脚質だけの世界で足す)
PACE_RACE はすべて同じレースの KYI(当日朝の展開予想)から作る。結果・オッズは使わない。
出走馬の集合は表の出走馬(取消・除外の後)。確定オッズも同じ集合なので、比較の土台はそろう。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import group_contrib as G  # noqa: E402
import new_info_study as N  # noqa: E402

OUT_DIR = G.OUT_DIR  # 既存の ALL・F0+PACE の損失を再利用する
DOC = G.C.ROOT / "docs/roi-loop-20261211/pace-race.json"
IDX = {"ten": "k_pred_ten_index", "ichi": "k_pred_ichi_index", "agari": "k_pred_agari_index",
       "pace": "k_pred_pace_index"}


def _max_other(x: pd.Series, race: pd.Series) -> pd.Series:
    """同じレースで自分を除いた最大値(自分が最大なら 2 番目)。値が欠測の馬は数えない。"""
    g = x.groupby(race)
    mx = g.transform("max")
    n_at_max = x.eq(mx).groupby(race).transform("sum")
    second = x.where(~x.eq(mx)).groupby(race).transform("max")
    return pd.Series(np.where(x.eq(mx) & n_at_max.eq(1), second, mx), index=x.index)


def add_pace_race(h: pd.DataFrame) -> list[str]:
    """脚質コード: 1 逃げ・2 先行・3 差し・4 追込・5/6 その他・0 または欠測 = 不明(先行扱いにしない)。"""
    race = h.race_id
    style = h.k_predicted_style
    known = style.notna() & style.ne(0.0)
    front = style.isin([1.0, 2.0]).astype(float).where(known)  # 不明は欠測のまま
    nige = style.eq(1.0).astype(float).where(known)
    n_front = front.fillna(0).groupby(race).transform("sum")
    n_nige = nige.fillna(0).groupby(race).transform("sum")
    h["pr_front_others"] = n_front - front.fillna(0)  # 自分を除いた先行(逃げ+先行)予想の頭数
    h["pr_nige_others"] = n_nige - nige.fillna(0)
    h["pr_known_share"] = known.astype(float).groupby(race).transform("mean")
    h["pr_nige_x_others"] = nige * h.pr_nige_others  # 逃げ予想の馬だけ値を持つ(不明は欠測)
    h["pr_front_x_others"] = front * h.pr_front_others
    # 自分より内・外にいる先行予想の頭数(元の馬番のまま・欠番を詰めない)
    srt = h[["race_id", "horse_number"]].assign(f=front.fillna(0)).sort_values(["race_id", "horse_number"])
    inner = srt.groupby("race_id").f.cumsum() - srt.f
    h.loc[srt.index, "pr_front_inside"] = inner
    h["pr_front_outside"] = h.pr_front_others - h.pr_front_inside
    h["pr_horse_number"] = h.horse_number.astype(float)
    cols = ["pr_front_others", "pr_nige_others", "pr_known_share", "pr_nige_x_others", "pr_front_x_others",
            "pr_front_inside", "pr_front_outside", "pr_horse_number"]
    for k, c in IDX.items():
        x = h[c]
        g = x.groupby(race)
        mu, sd, cnt = g.transform("mean"), g.transform("std"), g.transform("count")
        h[f"pr_{k}_z"] = ((x - mu) / sd.where(sd > 0)).where(cnt >= 3)
        h[f"pr_{k}_gap_other"] = x - _max_other(x, race)  # 最強の他馬との差(首位の独走度も表す)
        cols += [f"pr_{k}_z", f"pr_{k}_gap_other"]
    return cols


def fit(fold: str) -> None:
    h, groups = G.load()
    groups["PACE_RACE"] = add_pace_race(h)
    tr_end, va_end, ev_start, ev_end, seeds = G.FOLDS[fold]
    d = h.race_date
    tr = (d <= tr_end).to_numpy()
    va = ((d > tr_end) & (d <= va_end)).to_numpy()
    ev = ((d >= ev_start) & (d <= ev_end)).to_numpy()
    e = h[ev].reset_index(drop=True)
    st = N.race_bounds(e.race_id.to_numpy())
    y = e.y_win.to_numpy()
    out = OUT_DIR / fold
    races = pd.read_parquet(out / "races.parquet")
    if not np.array_equal(races.race_id.to_numpy(), e.race_id.to_numpy()[st]):
        raise SystemExit("RACES_DIFFER_FROM_GROUP_CONTRIB")
    todo = {"ALL+PACE_RACE": ["F0", *G.CORE7, "PACE_RACE"], "F0+PACE+PACE_RACE": ["F0", "PACE", "PACE_RACE"],
            "F0+PACE_RACE": ["F0", "PACE_RACE"]}
    meta = {}
    for name, parts in todo.items():
        path = out / f"{name}.parquet"
        if path.exists():
            continue
        feats = [c for p in parts for c in groups[p]]
        scores, rounds = [], []
        for s in seeds:
            N.PARAMS = dict(N.PARAMS, seed=s, num_threads=12)
            bst = N.fit_win(h, feats, tr, va)
            scores.append(e.log_q.to_numpy() + bst.predict(e[feats], raw_score=True, num_iteration=bst.best_iteration))
            rounds.append(int(bst.best_iteration))
            if name == "ALL+PACE_RACE":
                imp = pd.Series(bst.feature_importance("gain"), index=feats)
                meta.setdefault("gain_share_pace_race", []).append(
                    round(float(imp[groups["PACE_RACE"]].sum() / imp.sum()), 4))
        cols = {f"seed{s}": N.race_loss_win(sc, st, y) for s, sc in zip(seeds, scores)}
        cols["mean"] = N.race_loss_win(np.mean(scores, axis=0), st, y)
        pd.DataFrame(cols).to_parquet(path)
        meta[name] = {"rounds": rounds, "features": len(feats), "loss": float(cols["mean"].mean())}
        print(json.dumps({"fold": fold, "set": name, **meta[name]}), flush=True)
    (out / "pace_race_meta.json").write_text(json.dumps({"columns": groups["PACE_RACE"], "fits": meta},
                                                        ensure_ascii=False, indent=1))


def report() -> None:
    rep = {}
    for fold in G.FOLDS:
        out = OUT_DIR / fold
        if not (out / "ALL+PACE_RACE.parquet").exists():
            continue
        r = pd.read_parquet(out / "races.parquet")
        days = r.race_date.to_numpy()
        weeks = pd.to_datetime(r.race_date).dt.to_period("W-SUN").dt.start_time.to_numpy()
        years = pd.to_datetime(r.race_date).dt.year.to_numpy()
        L = {n: pd.read_parquet(out / f"{n}.parquet") for n in ("ALL", "F0", "F0+PACE", "ALL+PACE_RACE",
                                                               "F0+PACE+PACE_RACE", "F0+PACE_RACE")}

        def cmp(a: str, b: str) -> dict:
            diff = (L[a]["mean"] - L[b]["mean"]).to_numpy()
            m, lo, hi = N.boot(diff, days)
            return {"diff": round(m, 5), "lo": round(lo, 5), "hi": round(hi, 5),
                    "week_block": [round(x, 5) for x in N.boot(diff, weeks)[1:]],
                    "seeds": [round(float((L[a][c] - L[b][c]).mean()), 5) for c in L[a].columns if c.startswith("seed")],
                    "by_year": {str(k): round(float(v), 5) for k, v in pd.Series(diff).groupby(years).mean().items()}}

        rep[fold] = {"ALL+PACE_RACE_vs_ALL": cmp("ALL+PACE_RACE", "ALL"),
                     "F0+PACE+PACE_RACE_vs_F0+PACE": cmp("F0+PACE+PACE_RACE", "F0+PACE"),
                     "F0+PACE_RACE_vs_F0": cmp("F0+PACE_RACE", "F0"),
                     "meta": json.loads((out / "pace_race_meta.json").read_text())}
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        report()
