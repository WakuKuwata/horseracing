"""確定市場そのものの偏りを測る(2026-12-11・探索・記述のみ。D で決めた規則はラウンド 8 で台帳へ)。

  training/.venv/bin/python scripts/roi_loop/final_bias_study.py
    → docs/roi-loop-20261211/final-bias-study.json
    → artifacts/roi_loop/panel/bias_horse.parquet・bias_pair.parquet(ラウンド 8 の選定用)

1. 単勝: 確定オッズ帯・人気順の回収率(過去の網羅結果の再現確認)。
2. 複勝(プール間の歪み・Hausch-Ziemba-Rubinstein 型): 単勝市場から Harville(λ 084)で導いた 3 着以内確率 × 複勝オッズ下限
   = 期待値。確定(SED 確定複勝下限)・10 時(SED)・直前(TYB)の 3 時点。実回収率は公式複勝配当。
3. ワイド: 推定価格(0.775 ÷ 単勝市場の Harville 組確率・λ 0.75/0.70)の帯と、「複勝プールの 2 頭 ÷ 単勝プール」の組確率比の帯で、
   全組を買った場合の実回収率(公式ワイド配当)。
8 頭以上・全頭の価格がそろうレースだけ。D = 2010-01-01〜2023-11-08、V = 2023-11-09〜2026-11-08(既読)。
区間は開催日の復元抽出 95%。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402
from place_wide_study import LAM_PRICE, LAM_PROB, WIDE_RATE, harville  # noqa: E402

OUT = C.ROOT / "docs" / "roi-loop-20261211" / "final-bias-study.json"
MIN_FIELD = 8
BOOT = 1000
MARKETS = {  # 時点 → (単勝の列, 複勝下限の列)
    "final": ("odds", "place_final_low"),
    "t10": ("odds_t10", "place_t10"),
    "tyb": ("odds_tyb", "place_tyb"),
}
PLACE_EV_EDGES = [0, 0.8, 0.9, 1.0, 1.05, 1.1, 1.2, 1.5, np.inf]
WIDE_PRICE_EDGES = [1, 3, 6, 12, 25, 50, 100, 200, np.inf]
WIN_EDGES = [1, 1.5, 2, 3, 5, 8, 11, 21, 51, 101, np.inf]


def period(d: pd.Series) -> np.ndarray:
    return np.where(d <= C.D_END, "D", np.where((d >= C.V_START) & (d <= C.V_END), "V", ""))


def band_roi(values, pay, band, days, per, labels) -> list[dict]:
    """帯 × 期間の回収率と開催日の復元抽出区間。pay は 1 点 100 円あたりの払戻倍率(外れは 0)。"""
    out = []
    df = pd.DataFrame({"b": band, "pay": pay, "day": days, "per": per, "v": values})
    for (p_, b), g in df.groupby(["per", "b"], observed=True):
        if p_ == "" or len(g) == 0:
            continue
        t = g.groupby("day").agg(s=("pay", "sum"), n=("pay", "size")).to_numpy()
        w = np.random.default_rng(11).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
        s, n = (w @ t).T
        lo, hi = np.quantile(s / n, [0.025, 0.975])
        top = np.sort(g.pay.to_numpy())[::-1]
        out.append({"period": p_, "band": labels[int(b)], "n": int(len(g)), "hits": int((g.pay > 0).sum()),
                    "roi": float(g.pay.mean()), "lo": float(lo), "hi": float(hi),
                    "roi_ex_top10": float(top[10:].sum() / max(len(g) - 10, 1)) if len(g) > 10 else None,
                    "mean_value": float(g.v.mean())})
    return out


def year_roi(pay, mask, years) -> dict:
    s = pd.Series(pay[mask]).groupby(years[mask]).mean()
    return {str(k): round(float(v), 4) for k, v in s.items()}


def labels_of(edges):
    return [f"[{edges[i]}, {edges[i + 1]})" for i in range(len(edges) - 1)]


def compute(h: pd.DataFrame, win_col: str, place_col: str):
    """レースごとに Harville を回し、馬(3 着以内確率)と組(組確率・推定価格・複勝プール比)を返す。"""
    h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    start = np.flatnonzero(~h.race_id.duplicated().to_numpy())
    ends = np.r_[start[1:], len(h)]
    o = h[win_col].to_numpy(float)
    pl = h[place_col].to_numpy(float)
    num = h.horse_number.to_numpy(int)
    w3 = np.empty(len(h))
    pm = np.empty(len(h))
    P_race, P_key, P_i, P_wp, P_est, P_ratio = [], [], [], [], [], []
    for a, b in zip(start, ends, strict=True):
        q = 1 / o[a:b]
        q = q / q.sum()
        t3, wp = harville(q, *LAM_PROB)
        _, pp = harville(q, *LAM_PRICE)
        w3[a:b] = t3
        inv = 1 / pl[a:b]
        pmr = np.minimum(3 * inv / inv.sum(), 0.999)
        pm[a:b] = pmr
        i, j = np.triu_indices(b - a, 1)
        prod = pmr[i] * pmr[j]
        prod = 3 * prod / prod.sum()
        x, y = num[a:b][i], num[a:b][j]
        P_race.append(np.full(len(i), a))
        P_key.append(np.char.add(np.char.add(np.minimum(x, y).astype(str), "-"), np.maximum(x, y).astype(str)))
        P_i.append(np.c_[a + i, a + j])
        P_wp.append(wp[i, j])
        P_est.append(WIDE_RATE / pp[i, j])
        P_ratio.append(prod / wp[i, j])
    h["w3"], h["pm"] = w3, pm
    pairs = pd.DataFrame({"row": np.concatenate(P_race), "key": np.concatenate(P_key)})
    ij = np.concatenate(P_i)
    pairs["i"], pairs["j"] = ij[:, 0], ij[:, 1]
    pairs["wp"] = np.concatenate(P_wp)
    pairs["est"] = np.concatenate(P_est)
    pairs["ratio"] = np.concatenate(P_ratio)
    pairs["race_id"] = h.race_id.to_numpy()[pairs.row]
    return h, pairs


def main() -> None:
    h0, ex, races = C.load_panel(timed=True)
    h0 = h0[(h0.race_date <= C.V_END)]
    report = {}

    # ---------------- 1. 単勝(確定オッズ帯・人気順)
    w = h0[h0.odds > 0]
    wins = (w.win_payout > 0).groupby(w.race_id).sum()
    w = w[w.race_id.isin(wins[wins >= 1].index)]
    per = period(w.race_date)
    pay = w.win_payout.fillna(0).to_numpy() / 100
    band = np.digitize(w.odds.to_numpy(), WIN_EDGES[1:-1])
    report["win_by_final_odds"] = band_roi(w.odds.to_numpy(), pay, band, w.race_date.to_numpy(), per, labels_of(WIN_EDGES))
    pop = w.popularity.clip(upper=10).fillna(10).astype(int).to_numpy() - 1
    report["win_by_popularity"] = band_roi(pop + 1, pay, pop, w.race_date.to_numpy(), per, [str(i) for i in range(1, 11)])
    yrs = w.race_date.dt.year.to_numpy()
    report["win_11_21_by_year"] = year_roi(pay, (w.odds >= 11).to_numpy() & (w.odds < 21).to_numpy(), yrs)

    wide_pay = ex[ex.bet_type.eq("wide")][["race_id", "key", "payout_yen"]]
    horse_out, pair_out = [], []
    for name, (wc, pc) in MARKETS.items():
        h = h0[(h0[wc] > 0) & (h0[pc] > 0)]
        field_all = h0.groupby("race_id").horse_id.transform("size")
        full = h.groupby("race_id").horse_id.transform("size") == field_all.reindex(h.index)
        h = h[full & (field_all.reindex(h.index) >= MIN_FIELD)]
        placed = (h.place_payout > 0).groupby(h.race_id).sum()
        h = h[h.race_id.isin(placed[placed >= 3].index)]
        if name == "t10":
            lead = h.x_t10_min
            h = h[lead >= C.T10_MIN_LEAD]
        if name == "tyb":
            h = h[h.x_tyb_min.between(*C.TYB_LEAD)]
        h, pairs = compute(h, wc, pc)
        per = period(h.race_date)
        days = h.race_date.to_numpy()
        yrs = h.race_date.dt.year.to_numpy()
        # ---------------- 2. 複勝
        ev = h.w3.to_numpy() * h[pc].to_numpy()
        ppay = h.place_payout.fillna(0).to_numpy() / 100
        band = np.digitize(ev, PLACE_EV_EDGES[1:-1])
        rep = {"races": int(h.race_id.nunique()),
               "by_ev": band_roi(ev, ppay, band, days, per, labels_of(PLACE_EV_EDGES)),
               "ev_ge_1_by_year": year_roi(ppay, ev >= 1.0, yrs),
               "ev_ge_1.05_by_year": year_roi(ppay, ev >= 1.05, yrs)}
        placed_m = ppay > 0
        lowb = np.digitize(h[pc].to_numpy(), [1.5, 2, 3, 5, 10])
        rep["payout_over_low_by_low_band"] = {
            str(k): float(np.exp(np.mean(np.log(ppay[placed_m & (lowb == k)] / h[pc].to_numpy()[placed_m & (lowb == k)]))))
            for k in range(6) if (placed_m & (lowb == k)).any()}
        report[f"place_{name}"] = rep
        # ---------------- 3. ワイド
        pairs = pairs.merge(wide_pay, on=["race_id", "key"], how="left")
        wpay = pairs.payout_yen.fillna(0).to_numpy() / 100
        pd_ = h.race_date.to_numpy()[pairs.i.to_numpy()]
        pper = period(pd.Series(pd_))
        sold = pairs.race_id.isin(set(wide_pay.race_id)).to_numpy()
        band = np.digitize(pairs.est.to_numpy(), WIDE_PRICE_EDGES[1:-1])
        rq = pairs.ratio.to_numpy()
        r_edges = [0, *np.quantile(rq[(pper == "D") & sold], [0.1, 0.25, 0.5, 0.75, 0.9]), np.inf] if (pper == "D").any() else [0, 0.8, 0.9, 1.0, 1.1, 1.25, np.inf]
        rb = np.digitize(rq, r_edges[1:-1])
        report[f"wide_{name}"] = {
            "pairs": int(sold.sum()),
            "by_estimated_price": band_roi(pairs.est.to_numpy()[sold], wpay[sold], band[sold], pd_[sold], pper[sold],
                                          labels_of(WIDE_PRICE_EDGES)),
            "ratio_edges": [float(x) for x in r_edges],
            "by_placepool_over_winpool": band_roi(rq[sold], wpay[sold], rb[sold], pd_[sold], pper[sold],
                                                 labels_of([round(float(x), 3) for x in r_edges])),
        }
        horse_out.append(h[["race_id", "horse_id"]].assign(**{f"w3_{name}": h.w3.to_numpy(), f"pev_{name}": ev}))
        pair_out.append(pairs[["race_id", "key"]].assign(**{f"est_{name}": pairs.est.to_numpy(),
                                                            f"pr_{name}": pairs.ratio.to_numpy()}))
        print(name, "races", rep["races"], "pairs", int(sold.sum()), flush=True)

    hz = horse_out[0]
    for x in horse_out[1:]:
        hz = hz.merge(x, on=["race_id", "horse_id"], how="outer")
    pz = pair_out[0]
    for x in pair_out[1:]:
        pz = pz.merge(x, on=["race_id", "key"], how="outer")
    hz.to_parquet(C.PANEL / "bias_horse.parquet", index=False)
    pz.to_parquet(C.PANEL / "bias_pair.parquet", index=False)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))

    def show(rows, title):
        print(title)
        for r in rows:
            print(f"  {r['period']} {r['band']:>16s} n={r['n']:>8d} 的中={r['hits']:>6d} 回収率 {100*r['roi']:6.1f}% [{100*r['lo']:5.1f},{100*r['hi']:5.1f}]"
                  + (f" 上位10除く {100*r['roi_ex_top10']:5.1f}%" if r['roi_ex_top10'] is not None else ""))

    show(report["win_by_final_odds"], "単勝 確定オッズ帯")
    print("単勝 11〜21 倍 年別", report["win_11_21_by_year"])
    for name in MARKETS:
        show(report[f"place_{name}"]["by_ev"], f"複勝 期待値帯({name})")
        print("  期待値≥1.0 年別", report[f"place_{name}"]["ev_ge_1_by_year"])
        print("  配当÷下限(下限帯)", report[f"place_{name}"]["payout_over_low_by_low_band"])
        show(report[f"wide_{name}"]["by_estimated_price"], f"ワイド 推定価格帯({name})")
        show(report[f"wide_{name}"]["by_placepool_over_winpool"], f"ワイド 複勝プール÷単勝プール({name})")


if __name__ == "__main__":
    main()
