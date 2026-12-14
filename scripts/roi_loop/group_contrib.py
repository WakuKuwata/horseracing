"""情報の群ごとの寄与を、確定市場に対して測る(2026-12-14・探索・記述のみ・採否には使わない)。

  training/.venv/bin/python scripts/roi_loop/group_contrib.py fit V|F2   # 折りごとに学習して、レース単位の損失を保存
  training/.venv/bin/python scripts/roi_loop/group_contrib.py report     # → docs/roi-loop-20261211/group-contrib.json

方法は new_info_study.py と同じ(確定市場 log q をオフセットにした条件付きロジット・レース内 softmax)。違いは次のとおり。
- 群は列単位で重ならない(下の GROUPS)。「全部」= 市場以外の 7 群。市場由来の 2 群(KYI 基準オッズ・TYB のオッズ印/指数と
  総合印/指数)は「全部」に足した参考としてだけ測る(TYB の総合指数はオッズ指数を含む可能性があるため市場側に置く)。
- 足す: F0 + 群。外す: 全部 − 群(各群を除いて学習し直す)。外した差は「他の群で代わりがきかない分」。
- TYB の直前情報は 2010〜2022 年を年度パック、2023 年〜を日次ファイルから(tyb_marks_long.py)。欠測でレースを選ばない。
  2026 年 11〜12 月の 8 日・1,478 頭で、発走前の版と最終版の値は全列で一致した。
- 距離変更は、同じ表(2010-01〜)の同じ馬の、日付が厳密に前の最後の出走から作る(観測された前走。2010 年初めは欠測)。
- 折り V: 学習 2010-01〜2022-11-08・早期停止 〜2023-11-08・評価 2023-11-09〜2026-11-08(既読)。seed 1〜3。
  折り F2: 学習 2010〜2017・早期停止 2018・評価 2019〜2022-11-08(時代を変えた診断。V の学習期間と重なるので独立の追試ではない)。seed 1。
- seed は 3 本のスコア(log q + 補正)を平均してから損失を出す。seed ごとの差も保存する。
- 基準 F0 は「市場 + 基本条件(距離・芝ダ)の再校正」。市場だけの F0m を感度として併記。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
import new_info_study as N  # noqa: E402

OUT_DIR = C.ROOT / "artifacts/roi_loop/group_contrib"
DOC = C.ROOT / "docs/roi-loop-20261211/group-contrib.json"
TYB_LONG = C.PANEL / "tyb_marks_long.parquet"
FOLDS = {
    "V": (pd.Timestamp("2022-11-08"), pd.Timestamp("2023-11-08"), C.V_START, C.V_END, (1, 2, 3)),
    "F2": (pd.Timestamp("2017-12-31"), pd.Timestamp("2018-12-31"), pd.Timestamp("2019-01-01"),
           pd.Timestamp("2022-11-08"), (1,)),
}
PACE_K = ["k_predicted_style", "k_pred_ten_index", "k_pred_pace_index", "k_pred_agari_index", "k_pred_ichi_index",
          "k_pred_mid_rank", "k_pred_mid_diff", "k_pred_late3f_rank", "k_pred_late3f_diff", "k_pred_goal_rank",
          "k_pred_goal_diff", "k_start_index", "k_deokure_rate", "k_ten_rank", "k_pace_rank", "k_agari_rank",
          "k_ichi_rank", "k_pred_pace"]
PACE_S_KEYS = ("ten_index", "agari_index", "pace_index", "first3f_lead_diff", "last3f_lead_diff", "deokure", "ichidori",
               "pace_adj", "course_tori", "corner4_course", "race_pace", "uma_minus_race_pace")
DIST = ["d_dist_change", "d_dist_abs", "d_surface_change", "d_has_prev", "k_distance_aptitude"]
TYB = ["t_paddock_index", "t_paddock_mark", "t_gear_change", "t_leg_condition"]
TYBO = ["t_odds_index", "t_odds_mark", "t_sogo_index", "t_sogo_mark"]
CORE7 = ["KYI_OTHER", "PACE", "DIST", "SED_OTHER", "WEIGHT", "BLOOD", "TYB"]


def load() -> tuple[pd.DataFrame, dict]:
    h, g = N.load()
    # 距離変更: 同じ表の同じ馬の、厳密に前の日付の最後の出走(評価用に絞る前の表から)
    allh = pd.read_parquet(C.PANEL / "horses.parquet", columns=["race_id", "horse_id", "race_date", "distance",
                                                                 "track_type"])
    allh["race_date"] = pd.to_datetime(allh.race_date)
    allh = allh.sort_values(["horse_id", "race_date", "race_id"])
    J = allh.groupby("horse_id")
    allh["prev_distance"] = J.distance.shift(1)
    allh["prev_track"] = J.track_type.shift(1)
    allh["prev_date"] = J.race_date.shift(1)
    if (allh.prev_date >= allh.race_date).any():
        raise SystemExit("SAME_DAY_PREVIOUS")
    h = h.merge(allh[["race_id", "horse_id", "prev_distance", "prev_track"]], on=["race_id", "horse_id"], how="left")
    tt = pd.read_parquet(C.PANEL / "horses.parquet", columns=["race_id", "horse_id", "track_type"]).rename(
        columns={"track_type": "track_raw"})
    h = h.merge(tt, on=["race_id", "horse_id"], how="left")
    h["d_has_prev"] = h.prev_distance.notna().astype(float)
    h["d_dist_change"] = h.distance - h.prev_distance
    h["d_dist_abs"] = h.d_dist_change.abs()
    h["d_surface_change"] = np.where(h.prev_track.isna(), np.nan, (h.prev_track != h.track_raw).astype(float))
    # TYB の直前情報(2010〜)
    t = pd.read_parquet(TYB_LONG)
    t = t.rename(columns={c: f"t_{c}" for c in ("paddock_index", "sogo_index", "odds_index", "odds_mark",
                                                 "paddock_mark", "sogo_mark", "gear_change", "leg_condition")})
    for c in ("t_odds_mark", "t_paddock_mark", "t_sogo_mark"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    h = h.merge(t[["race_id", "horse_number", *TYB, *TYBO]], on=["race_id", "horse_number"], how="left")
    h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    pace_s = [c for c in g["F3"] if any(c.endswith(k) for k in PACE_S_KEYS)]
    groups = {
        "F0m": ["log_q", "q_rank", "field_n", "q_rel_max"],
        "F0": g["F0"],
        "KYI_OTHER": [c for c in g["F1"] if c not in PACE_K and c not in DIST],
        "PACE": [c for c in PACE_K if c in h.columns] + pace_s,
        "DIST": DIST,
        "SED_OTHER": [c for c in g["F3"] if c not in pace_s],
        "WEIGHT": g["F2"],
        "BLOOD": g["F4"],
        "TYB": TYB,
        "KIJUN": g["F1b"],
        "TYBO": TYBO,
    }
    cols = [c for k, v in groups.items() if k != "F0m" for c in v]  # F0m は F0 の部分集合(感度用)
    if len(cols) != len(set(cols)) or any(c not in h.columns for c in cols):
        raise SystemExit("GROUPS_OVERLAP_OR_MISSING")
    return h, groups


def sets() -> dict[str, list[str]]:
    s = {"F0": ["F0"], "F0m": ["F0m"], "ALL": ["F0", *CORE7]}
    for g in CORE7:
        s[f"F0+{g}"] = ["F0", g]
        s[f"ALL-{g}"] = ["F0", *[x for x in CORE7 if x != g]]
    s["ALL+KIJUN"] = ["F0", *CORE7, "KIJUN"]
    s["ALL+TYBO"] = ["F0", *CORE7, "TYBO"]
    return s


def fit(fold: str) -> None:
    h, groups = load()
    tr_end, va_end, ev_start, ev_end, seeds = FOLDS[fold]
    d = h.race_date
    tr = (d <= tr_end).to_numpy()
    va = ((d > tr_end) & (d <= va_end)).to_numpy()
    ev = ((d >= ev_start) & (d <= ev_end)).to_numpy()
    e = h[ev].reset_index(drop=True)
    st = N.race_bounds(e.race_id.to_numpy())
    y = e.y_win.to_numpy()
    out = OUT_DIR / fold
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"race_id": e.race_id.to_numpy()[st], "race_date": e.race_date.to_numpy()[st],
                  "market": N.race_loss_win(e.log_q.to_numpy(), st, y)}).to_parquet(out / "races.parquet")
    todo = sets() if fold == "V" else {k: v for k, v in sets().items()
                                       if k in ("F0", "F0m", "ALL") or k.startswith("ALL-") or k in
                                       ("F0+PACE", "F0+DIST", "F0+TYB")}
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
        cols = {f"seed{s}": N.race_loss_win(sc, st, y) for s, sc in zip(seeds, scores)}
        cols["mean"] = N.race_loss_win(np.mean(scores, axis=0), st, y)
        pd.DataFrame(cols).to_parquet(path)
        meta[name] = {"rounds": rounds, "features": len(feats), "loss": float(cols["mean"].mean())}
        print(json.dumps({"fold": fold, "set": name, **meta[name]}), flush=True)
    (out / "meta.json").write_text(json.dumps({"groups": groups, "sets": todo, "fits": meta}, ensure_ascii=False,
                                              indent=1))


def _ci(diff: np.ndarray, blocks: np.ndarray) -> list[float]:
    return list(N.boot(diff, blocks))


def report() -> None:
    rep = {}
    for fold in FOLDS:
        out = OUT_DIR / fold
        if not (out / "races.parquet").exists():
            continue
        r = pd.read_parquet(out / "races.parquet")
        days = r.race_date.to_numpy()
        weeks = pd.to_datetime(r.race_date).dt.to_period("W-SUN").dt.start_time.to_numpy()
        years = pd.to_datetime(r.race_date).dt.year.to_numpy()
        L = {p.stem: pd.read_parquet(p) for p in out.glob("*.parquet") if p.stem != "races"}
        res = {"races": int(len(r)), "market_loss": float(r.market.mean())}

        def cmp(a: str, b: str) -> dict:
            diff = (L[a]["mean"] - L[b]["mean"]).to_numpy()
            m, lo, hi = _ci(diff, days)
            seeds = [float((L[a][c] - L[b][c]).mean()) for c in L[a].columns if c.startswith("seed")]
            return {"diff": round(m, 5), "lo": round(lo, 5), "hi": round(hi, 5),
                    "week_block": [round(x, 5) for x in _ci(diff, weeks)[1:]],
                    "seeds": [round(x, 5) for x in seeds],
                    "by_year": {str(k): round(float(v), 5) for k, v in pd.Series(diff).groupby(years).mean().items()}}

        res["F0_vs_market"] = {"diff": round(float((L["F0"]["mean"] - r.market).mean()), 5)}
        res["F0m_vs_market"] = {"diff": round(float((L["F0m"]["mean"] - r.market).mean()), 5)}
        res["ALL_vs_F0"] = cmp("ALL", "F0")
        res["add"] = {g: cmp(f"F0+{g}", "F0") for g in CORE7 if f"F0+{g}" in L}
        res["drop"] = {g: cmp(f"ALL-{g}", "ALL") for g in CORE7 if f"ALL-{g}" in L}
        res["market_extras"] = {g: cmp(f"ALL+{g}", "ALL") for g in ("KIJUN", "TYBO") if f"ALL+{g}" in L}
        rep[fold] = res
    DOC.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2])
    else:
        report()
