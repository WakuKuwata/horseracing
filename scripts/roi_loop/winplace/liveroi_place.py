"""複勝: 発走の数十分前の期待値の帯ごとの過去の回収率(docs/roi-loop-20261211/live-roi-place-20261216.md)。説明の表で、採否ではない。

  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_place.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev as D  # noqa: E402
import liveroi as L  # noqa: E402
import r6  # noqa: E402
import r8dev  # noqa: E402

DESIGN = D.DOC / "live-roi-place-20261216.md"
DESIGN_SHA = "b5a051bffccbd07fc0c3515d43d78351d1bb9182cc7298b767915433a8d89546"
OUT = D.DOC / "live-roi-place-20261216.json"
PANEL = D.OUT / "panel.parquet"
ODDS = [0, 2, 5, np.inf]
KEYS = ["race_id", "horse_number"]


def place_prob(p: pd.Series, race_id: pd.Series) -> np.ndarray:
    """勝つ確率 p から、複勝圏(8 頭以上は 3 着まで・7 頭以下は 2 着まで)に入る確率。行はレースごとに並んでいること。"""
    rid = race_id.to_numpy()
    if not (rid[1:] >= rid[:-1]).all():
        raise ValueError("UNSORTED")
    pos = race_id.groupby(race_id).cumcount().to_numpy()
    n = race_id.groupby(race_id).transform("size").to_numpy()
    code = pd.factorize(race_id)[0]
    w = np.zeros((code.max() + 1, pos.max() + 1))
    w[code, pos] = p.to_numpy()
    three = np.zeros(len(w), dtype=bool)
    three[code] = n >= 8
    return r8dev.places(w, three)[code, pos]


def frame() -> pd.DataFrame:
    o = L.table()
    pn = pd.read_parquet(PANEL, columns=KEYS + ["started", "tyb_place", "fin_place", "res_place", "hjc_place_n"])
    o = o.merge(pn, on=KEYS, how="left", validate="1:1")
    if o.started.ne(True).any() or o.tyb_place.isna().any():
        raise ValueError("PANEL_MISSING")
    o["pp"] = place_prob(o.p1, o.race_id)
    o["n"] = o.groupby("race_id").race_id.transform("size")
    o["sold"] = o.groupby("race_id").hjc_place_n.transform("max") > 0
    o = o[o.sold].reset_index(drop=True)
    o["ev_win"] = o.ev
    o["ev"] = o.pp * o.tyb_place  # 以下、ev・pay・evb は複勝の値(L.roi・L.cell をそのまま使うため)
    o["pay"] = o.res_place / 100.0
    o["evb"] = pd.cut(o.ev, L.EV, right=False)
    o["ob"] = pd.cut(o.tyb_place, ODDS, right=False)
    return o


def ev_with(o: pd.DataFrame, f: np.ndarray, log_q: np.ndarray, price: pd.Series) -> pd.Series:
    p = pd.Series(r6._softmax(log_q + f, o.race_id), index=o.index)
    return pd.Series(place_prob(p, o.race_id), index=o.index) * price


def bands(o: pd.DataFrame, ev: pd.Series) -> dict:
    return {str(k): L.roi(g) for k, g in o.assign(ev=ev).groupby(pd.cut(ev, L.EV, right=False), observed=True)}


def checks(o: pd.DataFrame) -> dict:
    rep: dict = {}
    s = o.groupby("race_id").pp.sum()
    rep["place_prob_sum"] = {"three_err_max": float((s - 3).abs()[o.groupby("race_id").n.first() >= 8].max()),
                             "two_err_max": float((s - 2).abs()[o.groupby("race_id").n.first().between(3, 7)].max())}
    # 確定のオッズで計算し直す(補正 f はそのまま)
    fin = o.fin_place.notna() & (o.groupby("race_id").fin_place.transform("count") == o.n)
    log_qf = np.log(1 / o.odds) - np.log((1 / o.odds).groupby(o.race_id).transform("sum"))
    e = ev_with(o, o.f.to_numpy(), log_qf.to_numpy(), o.fin_place)
    rep["at_final_odds"] = {"rows": int(fin.sum()), "same_band_among_ev_ge_09": float((pd.cut(e, L.EV, right=False) == o.evb)[fin & (o.ev >= 0.9)].mean()),
                            "abs_change_median": float((e - o.ev).abs()[fin & (o.ev >= 0.9)].median()), "ev": bands(o[fin], e[fin]),
                            "ev_ge_09": L.roi(o[fin & (e >= 0.9)])}
    # レースの中で f を入れ替える・f を 0 にする
    rng = np.random.default_rng(20261216)
    g = o.groupby("race_id").f.transform(lambda x: rng.permutation(x.to_numpy()))
    e = ev_with(o, g.to_numpy(), o.log_q.to_numpy(), o.tyb_place)
    rep["shuffled_f_ev_ge_09"] = L.roi(o[e >= 0.9])
    e = ev_with(o, np.zeros(len(o)), o.log_q.to_numpy(), o.tyb_place)
    rep["market_only"] = {"ev": bands(o, e), "ev_ge_09": L.roi(o[e >= 0.9])}
    rep["three_vs_two"] = {k: {str(b): L.roi(x) for b, x in g2.groupby("evb", observed=True)} for k, g2 in (("three", o[o.n >= 8]), ("two", o[o.n < 8]))}
    return rep


def main() -> None:
    if hashlib.sha256(DESIGN.read_bytes()).hexdigest() != DESIGN_SHA:
        raise SystemExit("DESIGN_CHANGED")
    o = frame()
    rep = {"design_sha256": DESIGN_SHA, "rows": len(o), "races": int(o.race_id.nunique()), "all": L.cell(o),
           "ev": {str(k): L.cell(g) for k, g in o.groupby("evb", observed=True)},
           "ev_odds": {f"{a}|{b}": L.cell(g) for (a, b), g in o.groupby(["evb", "ob"], observed=True)},
           "ev_ge_09": L.cell(o[o.ev >= 0.9]), "ev_ge_10": L.cell(o[o.ev >= 1.0]),
           "by_year_ev_ge_09": {int(y): float(v) for y, v in o[o.ev >= 0.9].groupby("year").pay.mean().items()},
           "per_race_ev_ge_09": float((o.ev >= 0.9).groupby(o.race_id).sum().mean()),
           "races_with_ev_ge_09": float((o.ev >= 0.9).groupby(o.race_id).any().mean()),
           "lead_ev_ge_09": {str(k): L.roi(g) for k, g in o[o.ev >= 0.9].groupby(pd.cut(o.lead, L.LEAD), observed=True)},
           "win_ev_band_vs_place": {str(k): L.roi(g) for k, g in o[o.ev >= 0.9].groupby(pd.cut(o.ev_win, L.EV, right=False), observed=True)},
           "checks": checks(o)}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n")
    f = lambda x: f"{x['bets']:7d} 的中 {x['hit_rate']:.3f} 見込み {x['expected']:.2f} 実際 {x['roi']:.3f} 下限 {x['lower95']:.3f}"  # noqa: E731
    for n in ("ev", "ev_odds"):
        for k, x in rep[n].items():
            print(f"{k:28s}", f(x), "期間", [round(v.get("roi", np.nan), 3) for v in x["period"].values()], "参考" if x["reference"] else "")
    print("全頭", f(rep["all"]), "/ 0.9 以上", f(rep["ev_ge_09"]), "/ 1.0 以上", f(rep["ev_ge_10"]))


def freeze(path: Path) -> None:
    """結果の JSON から、API が読む帯の表だけを写す(計算し直さない・specs/222 §11)。"""
    rep = json.loads(OUT.read_text())
    if rep["design_sha256"] != DESIGN_SHA:
        raise SystemExit("DESIGN_CHANGED")
    bands = []
    for (key, x), lo, hi in zip(rep["ev"].items(), L.EV[:-1], L.EV[1:], strict=True):
        if key != f"[{float(lo)}, {float(hi)})":
            raise ValueError(f"帯の並びが違う: {key}")
        bands.append({"lower": float(lo), "upper": None if np.isinf(hi) else float(hi), "bets": x["bets"], "hit_rate": x["hit_rate"], "roi": x["roi"],
                      "roi_lower95": x["lower95"], "roi_since_2019": x["period"]["2019-2026"]["roi"],
                      "roi_at_final_odds": rep["checks"]["at_final_odds"]["ev"][key]["roi"], "reference": x["reference"]})
    out = {"table": "live-roi-place-v1", "model": "limited-v1", "period": "2003-01-01..2026-11-08", "source": str(OUT.relative_to(D.ROOT)),
           "source_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "all_horses_roi": rep["all"]["roi"], "bands": bands}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    freeze(Path(sys.argv[2])) if sys.argv[1:2] == ["freeze"] else main()
