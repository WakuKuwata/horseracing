"""ニューラルネットの点数まで足した形(第 25 回)で、画面の「過去の回収率」の帯の表を作り直す(specs/251)。説明の表で、採否ではない。

  live/.venv/bin/python scripts/roi_loop/winplace/liveroi_net.py win | place | early | freeze <置き場>

early = 10 時・直前・確定のオッズで計算し直しても帯と回収率が合うか(liveroi_early.py と同じ確認を、新しい形と今の形で並べる)。

帯・頭数・下限の計算は liveroi.py・liveroi_place.py のまま。変わるのは期待値の式だけ:
勝率 ∝ (1/オッズ)^A × exp(C·f + B·net)。A・B・C は、その年より前だけで決めた採点のときの値(2013 年〜)。点数の無いレースと 2012 年までは第 19 回の形(A = 1)。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "info_screen")]
import liveroi_flow as F
import liveroi_reading as RD
import r14

L, P, DOC = F.L, F.P, F.L.D.DOC
NETS = L.D.ROOT / "artifacts/roi_loop/info_screen/r25"
F.WIN, F.PLACE = DOC / "live-roi-table-net-20261225.json", DOC / "live-roi-place-net-20261225.json"
SRC = NETS / "oos_tyb_net.parquet"


def source() -> None:
    o = pd.read_parquet(RD.F.SRC)  # 第 19 回の f(2003 年〜・30 分前以内)
    h = pd.read_parquet(r14.WP / "panel.parquet", columns=[*r14.WK, "horse_id"])
    n = pd.concat([pd.concat([pd.read_parquet(NETS / f"net/no_cyb/{y}-{k}.parquet").set_index(r14.KEYS).score for k in (1, 2, 3)], axis=1).mean(axis=1, skipna=False) for y in range(2013, 2027)])
    x = o.merge(h, on=r14.WK, how="left", validate="one_to_one").merge(n.rename("net").reset_index().astype({k: str for k in r14.KEYS}), on=r14.KEYS, how="left", validate="one_to_one")
    dev, scored = (json.loads((DOC / n).read_text()) for n in ("r25-dev.json", "r25.json"))
    w = {int(y): v for y, v in (dev["weights"]["clean_free"] | scored["described"]["weights"]).items()}  # 小数第 4 位まで
    on = x.groupby("race_id").net.transform("count") > 0
    net = (x.net - x.groupby("race_id").net.transform("mean")).fillna(0.0)
    b, a, c = (x.year.map({y: v[i] for y, v in w.items()}).fillna(0.0).where(on, 0.0) for i in range(3))
    if (on & ~x.year.isin(list(w))).any():
        raise SystemExit("WEIGHTS_MISSING")
    x["power"] = 1 + a
    x["f"], x["raw_log_q"] = (1 + c) * x.f + b * net, x.log_q
    x["log_q"] = x.power * x.log_q
    print("点数のあるレースの割合", x.groupby("year").power.apply(lambda v: round(float((v != 1).mean()), 3)).to_dict())
    x.drop(columns=["horse_id", "net"]).to_parquet(SRC, index=False)


def ev_at(o: pd.DataFrame, odds: pd.Series, f: str = "f", power=None) -> pd.Series:
    z = o[f] - (o.power if power is None else power) * np.log(odds)
    e = np.exp(z - z.groupby(o.race_id).transform("max"))
    return e / e.groupby(o.race_id).transform("sum") * odds


def early() -> None:
    h = pd.read_parquet(L.D.ROOT / "artifacts/roi_loop/winplace/panel.parquet", columns=["race_id", "horse_number", "t10_win", "t10_lead"])
    old = pd.read_parquet(RD.F.SRC, columns=["race_id", "horse_number", "f"]).rename(columns={"f": "f_now"})
    o = L.table().merge(h, on=["race_id", "horse_number"], how="left", validate="one_to_one").merge(old, on=["race_id", "horse_number"], validate="one_to_one")
    s = o[o.t10_win.gt(0).groupby(o.race_id).transform("all") & (o.year >= 2019)].copy()
    out = {"races": int(s.race_id.nunique()), "lead_median_min": float(s.drop_duplicates("race_id").t10_lead.median())}
    line = lambda g, ev: L.roi(g.assign(ev=ev[g.index]))  # noqa: E731
    for form, args in (("now", ("f_now", 1.0)), ("net", ("f", None))):
        ev = {k: ev_at(s, s[c], *args) for k, c in (("t10", "t10_win"), ("tyb", "O"), ("final", "odds"))}
        out[form] = {k: {str(b): line(g, v) for b, g in s.groupby(pd.cut(v, L.EV, right=False), observed=True)} | {"ge_1.0": line(s[v >= 1], v)} for k, v in ev.items()}
        out[form]["t10_ge1_also_tyb_ge1"] = float((ev["tyb"] >= 1)[ev["t10"] >= 1].mean())
        for k in ev:
            print(form, k, {b: (x["bets"], round(x["roi"], 3), round(x["lower95"], 3)) for b, x in out[form][k].items() if b[:4] not in ("[0.0", "[0.7", "[0.8")}, flush=True)
        print(form, "10 時に 1.0 以上で直前も 1.0 以上", round(out[form]["t10_ge1_also_tyb_ge1"], 3))
    (DOC / "live-roi-early-odds-net-20261225.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")


def later(o: pd.DataFrame) -> dict:
    """liveroi.later と同じ端の確認を、市場の強さ A つきで行う。"""
    ev = ev_at(o, o.odds)
    b = pd.cut(ev, L.EV, right=False)
    return {"same_band_among_ev_ge_09": float((b == o.evb)[o.ev >= L.LINE].mean()), "abs_change_median": float((ev - o.ev).abs()[o.ev >= L.LINE].median()),
            "ev": {str(k): L.roi(g) for k, g in o.assign(ev=ev).groupby(b, observed=True)}}


def place() -> None:
    o = P.frame()
    fin = o.fin_place.notna() & (o.groupby("race_id").fin_place.transform("count") == o.n)
    e = P.ev_with(o, o.f.to_numpy(), (-o.power * np.log(o.odds)).to_numpy(), o.fin_place)
    final = {"rows": int(fin.sum()), "same_band_among_ev_ge_09": float((pd.cut(e, L.EV, right=False) == o.evb)[fin & (o.ev >= 0.9)].mean()), "ev": P.bands(o[fin], e[fin])}
    out = {"rows": len(o), "races": int(o.race_id.nunique()), "all": L.cell(o), "ev": {str(k): L.cell(g) for k, g in o.groupby("evb", observed=True)},
           "per_race_ev_ge_12_since_2019": float((o.ev >= 1.2)[o.year >= 2019].sum() / o.race_id[o.year >= 2019].nunique()), "checks": {"at_final_odds": final}}
    F.PLACE.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n")
    print({k: (v["bets"], round(v["roi"], 3), round(v["lower95"], 3), v["reference"]) for k, v in out["ev"].items()}, out["per_race_ev_ge_12_since_2019"], final["same_band_among_ev_ge_09"])


def level() -> None:
    """採点の数字と同じになることの確認(2019 年からの期待値 1.0 以上)。"""
    o = L.table()
    o = o[o.year >= 2019]
    on = o[o.ev >= 1]
    print("2019 年〜・期待値 1.0 以上", len(on), "点 回収率", round(float(on.pay.mean()), 4), "的中", int((on.pay > 0).sum()))


if __name__ == "__main__":
    if not SRC.exists():
        source()
    L.SRC, L.later = SRC, later
    if sys.argv[1] == "freeze":
        F.freeze(Path(sys.argv[2]))
    elif sys.argv[1] == "early":
        early()
    elif sys.argv[1] == "win":
        level()
        L.OUT = F.WIN
        L.main()
    else:
        place()
