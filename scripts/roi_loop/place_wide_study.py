"""複勝・ワイドを「確定市場への上積み」で測る(2026-12-11・探索・記述のみ。購入の採点は round_07 で台帳へ)。

  training/.venv/bin/python scripts/roi_loop/place_wide_study.py
    → docs/roi-loop-20261211/place-wide-study.json
    → artifacts/roi_loop/panel/place_wide_horse.parquet・place_wide_pair.parquet(ラウンド 7 の選定用)

対象は 8 頭以上のレース(複勝が 3 着まで払う)。結果の「3 着以内」は複勝の払戻がある馬(同着を含む)。
- 市場: 単勝市場から Harville(段階割引 λ)で導いた 3 着以内・組の確率と、複勝市場(確定は SED の確定複勝下限、
  直前は TYB の複勝)の逆数をレース内で合計 3 にしたもの。モデル: 前日モデル p_pre から同じ Harville で導いたもの。
- λ は文脈ごとに分ける(リポジトリの方針)。確率の比較では 084 の値(市場 q・上位 3 着の構成に fit)を使い、
  ワイドの推定価格はリポジトリの想定オッズ式の値(0.75/0.70・実価格グリッドに fit)を使う。係数はロジスティックで D に合わせる。
- D: 確定市場の比較は 2019-01-01〜2023-11-08、直前の比較とラウンド 7 の係数は 2023-01-01〜2023-11-08。V は既読(探索)。
- 区間は開催日の復元抽出(同じレースの組・馬の相関は開催日の塊ごと動かす)。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core as C  # noqa: E402

OUT = C.ROOT / "docs" / "roi-loop-20261211" / "place-wide-study.json"
COEF = C.PANEL / "place_wide_coefficients.json"
LAM_PROB = (0.83036893, 0.71110581)   # 084: 市場 q → 上位 3 着の構成
LAM_PRICE = (0.75, 0.70)              # 想定オッズ(market_odds.py)
WIDE_RATE = 0.775
MIN_FIELD = 8
D_FINAL = (pd.Timestamp("2019-01-01"), C.D_END)
D_TYB = (pd.Timestamp("2023-01-01"), C.D_END)
BOOT = 2000


def harville(p: np.ndarray, lam2: float, lam3: float):
    """1 レースの 3 着以内確率(馬)と、2 頭とも 3 着以内の確率(組の行列)。段階 2・3 は p^λ に比例。"""
    p = p / p.sum()
    s2, s3 = p ** lam2, p ** lam3
    n = len(p)
    eye = np.eye(n, dtype=bool)
    second = s2[None, :] / (s2.sum() - s2)[:, None]          # [a, b]
    second[eye] = 0
    ab = p[:, None] * second                                  # 1 着 a・2 着 b
    denom = s3.sum() - s3[:, None] - s3[None, :]              # [a, b]
    third = s3[None, None, :] / denom[:, :, None]             # [a, b, c]
    abc = ab[:, :, None] * third
    same = eye[:, None, :] | eye[None, :, :] | eye[:, :, None]  # c=a・c=b・a=b を消す
    abc[same] = 0
    top3 = abc.sum(axis=(1, 2)) + abc.sum(axis=(0, 2)) + abc.sum(axis=(0, 1))
    pair = np.zeros((n, n))
    for x in range(3):  # 着順 (2,3)(1,3)(1,2) の組を足す
        m = abc.sum(axis=x)
        pair += m + m.T
    return top3, pair


def per_race(h: pd.DataFrame, win_col: str, place_col: str | None, prefix: str):
    """馬の表と組の表を作る(win_col の単勝市場・p_pre・複勝市場)。"""
    horses, pairs = [], []
    for rid, g in h.groupby("race_id", sort=False):
        o = g[win_col].to_numpy()
        q = (1 / o) / (1 / o).sum()
        pm = g.p_pre.to_numpy() / g.p_pre.sum()
        w3, wp = harville(q, *LAM_PROB)
        m3, mp = harville(pm, *LAM_PROB)
        _, pp = harville(q, *LAM_PRICE)
        num = g.horse_number.astype(int).to_numpy()
        hcols = {"race_id": rid, "horse_id": g.horse_id.to_numpy(), f"w3_{prefix}": w3, f"m3_{prefix}": m3}
        if place_col is not None:
            inv = 1 / g[place_col].to_numpy()
            hcols[f"pm_{prefix}"] = np.minimum(3 * inv / inv.sum(), 0.999)
        horses.append(pd.DataFrame(hcols))
        i, j = np.triu_indices(len(num), 1)
        a, b = num[i], num[j]
        key = np.where(a < b, a.astype(str) + "-" + b.astype(str), b.astype(str) + "-" + a.astype(str))
        pc = {"race_id": rid, "key": key, "i": g.index.to_numpy()[i], "j": g.index.to_numpy()[j],
              f"wp_{prefix}": wp[i, j], f"mp_{prefix}": mp[i, j], f"est_wide_{prefix}": WIDE_RATE / pp[i, j]}
        pairs.append(pd.DataFrame(pc))
    return pd.concat(horses, ignore_index=True), pd.concat(pairs, ignore_index=True)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def fit_logistic(X, y, train):
    X1 = np.column_stack([np.ones(len(X)), X])

    def obj(w):
        z = X1[train] @ w
        pr = 1 / (1 + np.exp(-z))
        eps = 1e-12
        ll = -(y[train] * np.log(pr + eps) + (1 - y[train]) * np.log(1 - pr + eps)).mean()
        return ll, X1[train].T @ (pr - y[train]) / train.sum()

    w0 = np.zeros(X1.shape[1])
    w0[1] = 1.0
    r = minimize(obj, w0, jac=True, method="BFGS", tol=1e-10)
    return r.x, 1 / (1 + np.exp(-(X1 @ r.x)))


def bin_loss(pr, y):
    pr = np.clip(pr, 1e-12, 1 - 1e-12)
    return -(y * np.log(pr) + (1 - y) * np.log(1 - pr))


def boot_diff(la, lb, days, mask):
    d = (la - lb)[mask]
    t = pd.DataFrame({"d": d, "n": 1}).groupby(days[mask]).sum().to_numpy()
    w = np.random.default_rng(11).multinomial(len(t), np.full(len(t), 1 / len(t)), BOOT)
    s, c = (w @ t).T
    lo, hi = np.quantile(s / c, [0.025, 0.975])
    return {"diff_per_row": float(d.mean()), "lo": float(lo), "hi": float(hi), "rows": int(mask.sum()),
            "days": int(len(t))}


def compare(feats_market: dict, feats_model: dict, y, dates, d_range):
    """市場だけ vs 市場+モデル を D で fit し、V の行あたり対数損失差(負=モデルが情報を足す)。"""
    train = ((dates >= d_range[0]) & (dates <= d_range[1])).to_numpy()
    V = ((dates >= C.V_START) & (dates <= C.V_END)).to_numpy()
    Xm = np.column_stack(list(feats_market.values()))
    Xb = np.column_stack([Xm, *feats_model.values()])
    wm, pm = fit_logistic(Xm, y, train)
    wb, pb = fit_logistic(Xb, y, train)
    res = boot_diff(bin_loss(pb, y), bin_loss(pm, y), dates.to_numpy(), V)
    res.update({"loss_market_V": float(bin_loss(pm, y)[V].mean()), "loss_both_V": float(bin_loss(pb, y)[V].mean()),
                "coef_market": [float(x) for x in wm], "coef_both": [float(x) for x in wb],
                "features_market": list(feats_market), "features_model": list(feats_model)})
    return res, (wm, pm), (wb, pb)


def load(timings: list[str], d_start) -> pd.DataFrame:
    h0, ex, races = C.load_panel(timed=True)
    elig = C.eligible_races(h0, timings)
    h = h0[h0.race_id.isin(elig) & (h0.race_date >= d_start) & (h0.race_date <= C.V_END)]
    h = h[h.p_pre.notna() & h.place_final_low.notna()]
    field = h.groupby("race_id").horse_id.transform("size")
    full = h.groupby("race_id").p_pre.transform("size") == h0.groupby("race_id").horse_id.transform("size").reindex(h.index)
    h = h[(field >= MIN_FIELD) & full]
    placed = (h.place_payout > 0).groupby(h.race_id).sum()
    h = h[h.race_id.isin(placed[placed >= 3].index)]  # 複勝が売られ 3 頭以上に払ったレース
    return h.sort_values(["race_id", "horse_number"]).reset_index(drop=True), ex


def main() -> None:
    report = {}
    coef = {}
    # ---------------- 確定市場(2019〜)
    h, ex = load(["final"], D_FINAL[0])
    hz, pz = per_race(h, "odds", "place_final_low", "final")
    y = (h.place_payout > 0).to_numpy().astype(float)
    dates = h.race_date
    report["sample_final"] = {"races": int(h.race_id.nunique()), "horses": int(len(h))}
    res, _, _ = compare({"logit_w3": logit(hz.w3_final.to_numpy())}, {"logit_m3": logit(hz.m3_final.to_numpy())},
                        y, dates, D_FINAL)
    report["place_final_winpool_only"] = res
    res, _, _ = compare({"logit_w3": logit(hz.w3_final.to_numpy()), "log_pm": np.log(hz.pm_final.to_numpy())},
                        {"logit_m3": logit(hz.m3_final.to_numpy())}, y, dates, D_FINAL)
    report["place_final"] = res
    yrs = dates.dt.year.to_numpy()
    # 年別(V)
    Vmask = ((dates >= C.V_START) & (dates <= C.V_END)).to_numpy()
    # 組
    yp = (y[pz.i.to_numpy()] * y[pz.j.to_numpy()])
    pdates = dates.to_numpy()[pz.i.to_numpy()]
    pd_dates = pd.Series(pdates)
    pm_prod = np.log(hz.pm_final.to_numpy()[pz.i.to_numpy()] * hz.pm_final.to_numpy()[pz.j.to_numpy()])
    res, _, _ = compare({"logit_wp": logit(pz.wp_final.to_numpy()), "log_pm_pair": pm_prod},
                        {"logit_mp": logit(pz.mp_final.to_numpy())}, yp, pd_dates, D_FINAL)
    report["wide_final"] = res
    # 払戻側(V): 3 着以内の馬の確定配当 ÷ 確定複勝下限、的中組のワイド配当 ÷ 推定価格(確定単勝から)
    pl = Vmask & (y > 0)
    report["place_payout_over_final_low_V"] = float(np.exp(np.mean(np.log(h.place_payout.to_numpy()[pl] / 100 / h.place_final_low.to_numpy()[pl]))))

    # ---------------- 直前(2023〜・ラウンド 7 の係数)
    ht, ex = load(["tyb", "final"], D_TYB[0])
    ht = ht[ht.place_tyb.notna()]
    full = ht.groupby("race_id").place_tyb.transform("size") == ht.groupby("race_id").horse_id.transform("size")
    ht = ht[full].reset_index(drop=True)
    ht_ids = set(ht.race_id)
    ht = ht.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    tz, tp = per_race(ht, "odds_tyb", "place_tyb", "tyb")
    fz, fp = per_race(ht, "odds", "place_final_low", "final")
    yt = (ht.place_payout > 0).to_numpy().astype(float)
    dt_ = ht.race_date
    report["sample_tyb"] = {"races": int(len(ht_ids)), "horses": int(len(ht))}
    feats_mt = {"logit_w3": logit(tz.w3_tyb.to_numpy()), "log_pm": np.log(tz.pm_tyb.to_numpy())}
    feats_md = {"logit_m3": logit(tz.m3_tyb.to_numpy())}
    res, (wm, pmk), (wb, pcb) = compare(feats_mt, feats_md, yt, dt_, D_TYB)
    report["place_tyb"] = res
    coef["place_tyb"] = {"market": list(map(float, wm)), "both": list(map(float, wb))}
    feats_mf = {"logit_w3": logit(fz.w3_final.to_numpy()), "log_pm": np.log(fz.pm_final.to_numpy())}
    res, (wmf, pmkf), (wbf, pcbf) = compare(feats_mf, {"logit_m3": logit(fz.m3_final.to_numpy())}, yt, dt_, D_TYB)
    report["place_final_same_races"] = res
    coef["place_final"] = {"market": list(map(float, wmf)), "both": list(map(float, wbf))}
    ypt = yt[tp.i.to_numpy()] * yt[tp.j.to_numpy()]
    pdt = pd.Series(dt_.to_numpy()[tp.i.to_numpy()])
    pmp_t = np.log(tz.pm_tyb.to_numpy()[tp.i.to_numpy()] * tz.pm_tyb.to_numpy()[tp.j.to_numpy()])
    res, (wwm, pwm), (wwb, pwb) = compare({"logit_wp": logit(tp.wp_tyb.to_numpy()), "log_pm_pair": pmp_t},
                                          {"logit_mp": logit(tp.mp_tyb.to_numpy())}, ypt, pdt, D_TYB)
    report["wide_tyb"] = res
    coef["wide_tyb"] = {"market": list(map(float, wwm)), "both": list(map(float, wwb))}
    pmp_f = np.log(fz.pm_final.to_numpy()[fp.i.to_numpy()] * fz.pm_final.to_numpy()[fp.j.to_numpy()])
    res, (wwmf, pwmf), (wwbf, pwbf) = compare({"logit_wp": logit(fp.wp_final.to_numpy()), "log_pm_pair": pmp_f},
                                              {"logit_mp": logit(fp.mp_final.to_numpy())}, ypt, pdt, D_TYB)
    report["wide_final_same_races"] = res
    coef["wide_final"] = {"market": list(map(float, wwmf)), "both": list(map(float, wwbf))}

    # 払戻側(V・直前)
    Vt = ((dt_ >= C.V_START) & (dt_ <= C.V_END)).to_numpy()
    pl = Vt & (yt > 0)
    ratio = ht.place_payout.to_numpy()[pl] / 100 / ht.place_tyb.to_numpy()[pl]
    band = pd.cut(ht.place_tyb.to_numpy()[pl], [1, 1.5, 2, 3, 5, 10, 1000], right=False)
    report["place_payout_over_tyb_V"] = {
        "geo_mean": float(np.exp(np.mean(np.log(ratio)))),
        "by_tyb_band": {str(k): float(np.exp(np.mean(np.log(v)))) for k, v in pd.Series(ratio).groupby(band, observed=True)},
    }
    wide_pay = ex[ex.bet_type.eq("wide")][["race_id", "key", "payout_yen"]]
    tpx = tp.merge(wide_pay, on=["race_id", "key"], how="left")
    hit = tpx.payout_yen.notna().to_numpy() & np.isin(tpx.race_id, ht.race_id[Vt])
    r_w = tpx.payout_yen.to_numpy()[hit] / 100 / tpx.est_wide_tyb.to_numpy()[hit]
    band = pd.cut(tpx.est_wide_tyb.to_numpy()[hit], [1, 3, 6, 12, 25, 50, 100, 1e6], right=False)
    report["wide_payout_over_estimate_V"] = {
        "geo_mean": float(np.exp(np.mean(np.log(r_w)))), "hits": int(hit.sum()),
        "by_estimate_band": {str(k): float(np.exp(np.mean(np.log(v)))) for k, v in pd.Series(r_w).groupby(band, observed=True)},
    }

    # ラウンド 7 の選定表(直前と確定の時点ごとに、市場だけ・市場+モデルの確率と価格)
    horse = ht[["race_id", "horse_id"]].copy()
    horse["pc3_tyb"], horse["pk3_tyb"] = pcb, pmk
    horse["pc3_final"], horse["pk3_final"] = pcbf, pmkf
    horse.to_parquet(C.PANEL / "place_wide_horse.parquet", index=False)
    pair = tp[["race_id", "key"]].copy()
    pair["pcp_tyb"], pair["pkp_tyb"], pair["est_wide_tyb"] = pwb, pwm, tp.est_wide_tyb.to_numpy()
    pair["pcp_final"], pair["pkp_final"], pair["est_wide_final"] = pwbf, pwmf, fp.est_wide_final.to_numpy()
    pair.to_parquet(C.PANEL / "place_wide_pair.parquet", index=False)
    COEF.write_text(json.dumps(coef, indent=1))
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for k, v in report.items():
        if isinstance(v, dict) and "diff_per_row" in v:
            print(f"{k:28s} 差 {v['diff_per_row']:+.6f} [{v['lo']:+.6f},{v['hi']:+.6f}] 行 {v['rows']} 市場 {v['loss_market_V']:.5f} 係数 {[round(x, 3) for x in v['coef_both']]}")
        else:
            print(k, json.dumps(v, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
