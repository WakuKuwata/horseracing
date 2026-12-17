"""発走の数十分前の期待値の帯ごとの過去の回収率(docs/roi-loop-20261211/live-roi-table-20261216.md)。説明の表で、採否ではない。

  training/.venv/bin/python scripts/roi_loop/winplace/liveroi.py                  # 表を計算
  training/.venv/bin/python scripts/roi_loop/winplace/liveroi.py freeze <出力先>   # 画面用(specs/222)に写す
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
import r6  # noqa: E402

SRC = D.ROOT / "artifacts/roi_loop/timed/oos_tyb.parquet"
OUT = D.DOC / "live-roi-table-20261216.json"
EV = [0, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, np.inf]
ODDS = [0, 10, 30, np.inf]
PERIOD = {"2003-2009": (2003, 2009), "2010-2018": (2010, 2018), "2019-2026": (2019, 2026)}
LEAD = [0, 15, 25, 30]
LINE, MIN = 0.90, 500


def table() -> pd.DataFrame:
    o = pd.read_parquet(SRC)
    o = o[o.year.between(2003, 2026) & (o.lead <= 30)].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    o["p1"] = r6._softmax((o.log_q + o.f).to_numpy(), o.race_id)  # 直前の表示と同じ(市場の確率 × exp(補正))
    o["ev"] = o.p1 * o.O
    o["pay"] = o.pay / 100.0  # 100 円券の払戻(円)→ 倍率
    o["evb"] = pd.cut(o.ev, EV, right=False)
    o["ob"] = pd.cut(o.O, ODDS, right=False)
    return o


def roi(d: pd.DataFrame) -> dict:
    g = d.groupby("race_date").pay.agg(["size", "sum"]).to_numpy(float)
    if len(g) < 2:
        return {"bets": len(d)}
    r, lb = D.lower(g[:, 0], g[:, 1])
    return {"bets": len(d), "hit_rate": float((d.pay > 0).mean()), "roi": r, "lower95": lb, "expected": float(d.ev.mean())}


def cell(d: pd.DataFrame) -> dict:
    x = roi(d) | {"period": {k: roi(d[d.year.between(*v)]) for k, v in PERIOD.items()}}
    last = x["period"]["2019-2026"].get("roi")
    x["reference"] = bool(x["bets"] >= MIN and x["roi"] >= LINE and x["lower95"] >= LINE and last is not None and last >= LINE)
    return x


def later(o: pd.DataFrame) -> dict:
    """締切まで見直し続けた場合の端の確認: 補正は同じまま、オッズだけを確定に替えて期待値を計算し直す。
    期待値 = e^f ÷ Σ(1/オッズ × e^f) なので、レースの中の並びは変わらず、共通の倍率だけが変わる。"""
    ef = np.exp(o.f)
    ev = ef / (ef / o.odds).groupby(o.race_id).transform("sum")
    b = pd.cut(ev, EV, right=False)
    return {"same_band_among_ev_ge_09": float((b == o.evb)[o.ev >= LINE].mean()), "abs_change_median": float((ev - o.ev).abs()[o.ev >= LINE].median()),
            "ev": {str(k): roi(g) for k, g in o.assign(ev=ev).groupby(b, observed=True)}}


def main() -> None:
    o = table()
    rep = {"rows": len(o), "races": int(o.race_id.nunique()), "all": cell(o), "ev": {str(k): cell(g) for k, g in o.groupby("evb", observed=True)},
           "ev_odds": {f"{a}|{b}": cell(g) for (a, b), g in o.groupby(["evb", "ob"], observed=True)},
           "ev_ge_09": cell(o[o.ev >= 0.9]), "ev_ge_10": cell(o[o.ev >= 1.0]), "by_year_ev_ge_09": {int(y): float(v) for y, v in o[o.ev >= 0.9].groupby("year").pay.mean().items()},
           "at_final_odds": later(o),
           "lead_ev_ge_1": {str(k): roi(g) for k, g in o[o.ev >= 1].groupby(pd.cut(o.lead, LEAD), observed=True)},
           "lead_ev_09_10": {str(k): roi(g) for k, g in o[o.ev.between(0.9, 1, inclusive="left")].groupby(pd.cut(o.lead, LEAD), observed=True)},
           "races_by_lead_and_period": {k: pd.cut(o[o.year.between(*v)].groupby("race_id").lead.first(), LEAD).value_counts().sort_index().rename(str).to_dict() for k, v in PERIOD.items()}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n")
    f = lambda x: f"{x['bets']:7d} 的中 {x['hit_rate']:.3f} 見込み {x['expected']:.2f} 実際 {x['roi']:.3f} 下限 {x['lower95']:.3f}"  # noqa: E731
    for n in ("ev", "ev_odds"):
        for k, x in rep[n].items():
            print(f"{k:28s}", f(x), "期間", [round(v.get("roi", np.nan), 3) for v in x["period"].values()], "参考" if x["reference"] else "")
    for n in ("lead_ev_ge_1", "lead_ev_09_10"):
        print(n, {k: (x["bets"], round(x["roi"], 3), round(x["lower95"], 3)) for k, x in rep[n].items()})
    print({k: {str(a): b for a, b in v.items()} for k, v in rep["races_by_lead_and_period"].items()}, f(rep["all"]))


def freeze(path: Path) -> None:
    """表の JSON から、API が読む帯の表だけを写す(計算し直さない)。"""
    rep = json.loads(OUT.read_text())
    bands = []
    for (key, x), lo, hi in zip(rep["ev"].items(), EV[:-1], EV[1:], strict=True):
        if key != f"[{float(lo)}, {float(hi)})":
            raise ValueError(f"帯の並びが違う: {key}")
        bands.append({"lower": float(lo), "upper": None if np.isinf(hi) else float(hi), "bets": x["bets"], "hit_rate": x["hit_rate"], "roi": x["roi"], "roi_lower95": x["lower95"],
                      "roi_since_2019": x["period"]["2019-2026"]["roi"], "roi_at_final_odds": rep["at_final_odds"]["ev"][key]["roi"], "reference": x["reference"]})
    out = {"table": "live-roi-v1", "model": "limited-v1", "period": "2003-01-01..2026-11-08", "source": str(OUT.relative_to(D.ROOT)),
           "source_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(), "all_horses_roi": rep["all"]["roi"], "bands": bands}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    freeze(Path(sys.argv[2])) if sys.argv[1:2] == ["freeze"] else main()
