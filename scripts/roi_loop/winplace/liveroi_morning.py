"""朝(10 時)に出す暫定の期待値の帯ごとの過去の回収率(2026-12-19・説明の確認で採否ではない)。

朝は馬体重がまだ無いので、補正は馬体重なし(f_nw・年外)を使い、オッズは 10 時の単勝オッズにする。
期待値の作り方は直前の表示と同じ: p = softmax(log 市場の確率 + 補正)、期待値 = p × その時点のオッズ。
材料は第 6 回(scripts/roi_loop/timed/r6.py)が作った年外の予測 oos_t10(2012 年から・r6 の EVAL_FROM と同じ)。

  training/.venv/bin/python scripts/roi_loop/winplace/liveroi_morning.py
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
import liveroi as LR  # noqa: E402
import r6  # noqa: E402

T = D.ROOT / "artifacts/roi_loop/timed"
OUT = D.DOC / "live-roi-morning-20261219.json"
PERIOD = {"2012-2018": (2012, 2018), "2019-2026": (2019, 2026)}


def frame(name: str, start: int) -> pd.DataFrame:
    o = pd.read_parquet(T / f"oos_{name}.parquet")
    o = o[o.year.between(start, 2026)].sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    o["p1"] = r6._softmax((o.log_q + o.f).to_numpy(), o.race_id)
    o["ev"] = o.p1 * o.O
    o["pay"] = o.pay / 100.0
    return o


def cell(d: pd.DataFrame) -> dict:
    x = LR.roi(d) | {"period": {k: LR.roi(d[d.year.between(*v)]) for k, v in PERIOD.items()}}
    last = x["period"]["2019-2026"].get("roi")
    x["reference"] = bool(x["bets"] >= LR.MIN and x["roi"] >= LR.LINE and x["lower95"] >= LR.LINE and last is not None and last >= LR.LINE)
    return x


def later_odds(m: pd.DataFrame) -> dict:
    """朝の補正(馬体重なし)のまま、オッズだけを直前(TYB)・確定に替えて期待値を計算し直す。
    朝の値を、そのあとのオッズで更新して出してよいかの確認(期待値 = e^f ÷ Σ(e^f ÷ オッズ))。"""
    t = pd.read_parquet(T / "oos_tyb.parquet", columns=["race_id", "horse_number", "O"]).rename(columns={"O": "O_tyb"})
    j = m.merge(t, on=["race_id", "horse_number"], how="inner", validate="one_to_one")
    nm, nj, nt = m.groupby("race_id").size(), j.groupby("race_id").size(), t.groupby("race_id").size()
    full = nj[(nj == nm.reindex(nj.index)) & (nj == nt.reindex(nj.index))].index  # 出走馬が 3 つでそろうレースだけ
    j = j[j.race_id.isin(full)].copy()
    e = np.exp(j.f)
    out = {"races": int(j.race_id.nunique())}
    for col, name in (("O", "t10"), ("O_tyb", "tyb"), ("odds", "final")):
        g = j.assign(ev=e / (e / j[col]).groupby(j.race_id).transform("sum"))
        out[name] = {str(k): LR.roi(x) for k, x in g.groupby(pd.cut(g.ev, LR.EV, right=False), observed=True)}
        ge = g[g.ev >= 1.0]
        out[name]["ge_1.0"] = LR.roi(ge) | {"since2019": LR.roi(ge[ge.year >= 2019]).get("roi")}
    return out


PREV_PERIOD = {"2003-2009": (2003, 2009), "2010-2018": (2010, 2018), "2019-2026": (2019, 2026)}
PREV_OUT = D.DOC / "live-ev-prev-20261219.json"


def prev_cell(d: pd.DataFrame) -> dict:
    x = LR.roi(d) | {"period": {k: LR.roi(d[d.year.between(*v)]) for k, v in PREV_PERIOD.items()}}
    last = x["period"]["2019-2026"].get("roi")
    x["reference"] = bool(x["bets"] >= LR.MIN and x["roi"] >= LR.LINE and x["lower95"] >= LR.LINE and last is not None and last >= LR.LINE)
    return x


def prev_check() -> dict:
    """前日(23:30)に出せる値: 馬体重なしの補正 × JRDB 基準オッズ(前日の予想オッズ)。
    期待値 = softmax(log q + f) × O(直前の表と同じ式。timed-v1 の a・b の較正は使わない=較正したほうは帯と回収率が合わない)。
    同じ補正のまま確定のオッズに替えた場合も。"""
    m = frame("prev", 2003)
    e = np.exp(m.f)
    fin = e / (e / m.odds).groupby(m.race_id).transform("sum")
    fb = pd.cut(fin, LR.EV, right=False)
    u = m.a * m.log_q + m.b * m.f
    cal = pd.Series(r6._softmax(u.to_numpy(), m.race_id) * m.O.to_numpy(), index=m.index)
    return {"races": int(m.race_id.nunique()), "rows": len(m), "all": prev_cell(m),
            "ev": {str(k): prev_cell(g) for k, g in m.groupby(pd.cut(m.ev, LR.EV, right=False), observed=True)},
            "ge_1.0": prev_cell(m[m.ev >= 1.0]),
            "at_final_odds": {"ev": {str(k): LR.roi(g) for k, g in m.assign(ev=fin).groupby(fb, observed=True)}},
            "final_odds_ge_1.0": prev_cell(m.assign(ev=fin)[fin >= 1.0]),
            "calibrated_ab": {str(k): LR.roi(g) for k, g in m.assign(ev=cal).groupby(pd.cut(cal, LR.EV, right=False), observed=True)}}


def freeze_prev(path: Path) -> None:
    """前日の帯の表(PREV_OUT)から、API が読む帯の表だけを写す(計算し直さない)。形は live_roi_v1.json と同じ。"""
    rep = json.loads(PREV_OUT.read_text())
    bands = []
    for (key, x), lo, hi in zip(rep["ev"].items(), LR.EV[:-1], LR.EV[1:], strict=True):
        if key != f"[{float(lo)}, {float(hi)})":
            raise ValueError(f"帯の並びが違う: {key}")
        bands.append({"lower": float(lo), "upper": None if np.isinf(hi) else float(hi), "bets": x["bets"], "hit_rate": x["hit_rate"], "roi": x["roi"],
                      "roi_lower95": x["lower95"], "roi_since_2019": x["period"]["2019-2026"]["roi"],
                      "roi_at_final_odds": rep["at_final_odds"]["ev"][key]["roi"], "reference": x["reference"]})
    out = {"table": "live-ev-prev-v1", "model": "timed-v1 の補正 f(馬体重なし)× JRDB 基準オッズ", "period": "2003-01-01..2026-11-08",
           "source": str(PREV_OUT.relative_to(D.ROOT)), "source_sha256": hashlib.sha256(PREV_OUT.read_bytes()).hexdigest(),
           "all_horses_roi": rep["all"]["roi"], "bands": bands}
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


def main() -> None:
    m = frame("t10", 2012)
    late = LR.table()[["race_id", "horse_number", "ev"]].rename(columns={"ev": "ev_late"})
    j = m.merge(late, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    b10, bl = pd.cut(j.ev, LR.EV, right=False), pd.cut(j.ev_late, LR.EV, right=False)
    has = j.ev_late.notna()
    rep = {
        "rows": len(m), "races": int(m.race_id.nunique()), "lead_median_min": float(m.drop_duplicates("race_id").lead.median()),
        "all": cell(m),
        "ev": {str(k): cell(g) for k, g in m.groupby(pd.cut(m.ev, LR.EV, right=False), observed=True)},
        "ev_odds": {f"{a}|{b}": cell(g) for (a, b), g in m.groupby([pd.cut(m.ev, LR.EV, right=False), pd.cut(m.O, LR.ODDS, right=False)], observed=True)},
        "ev_ge_09": cell(m[m.ev >= 0.9]), "ev_ge_10": cell(m[m.ev >= 1.0]),
        "by_year_ev_ge_10": {int(y): float(v) for y, v in m[m.ev >= 1].groupby("year").pay.mean().items()},
        # 朝の値が直前(馬体重あり・TYB のオッズ)の値とどれだけ同じ帯に残るか
        "vs_late": {"matched_rows": int(has.sum()),
                    "same_band": float((b10 == bl)[has].mean()),
                    "morning_ge1_late_ge1": float((j.ev_late >= 1)[has & (j.ev >= 1)].mean()),
                    "morning_ge09_late_ge09": float((j.ev_late >= 0.9)[has & (j.ev >= 0.9)].mean()),
                    "late_ge1_morning_ge1": float((j.ev >= 1)[has & (j.ev_late >= 1)].mean()),
                    "per_race_ev_ge1_morning": float(m.assign(k=m.ev >= 1).groupby("race_id").k.sum().mean())},
    }
    rep["later_odds"] = later_odds(m)
    PREV_OUT.write_text(json.dumps(prev_check(), ensure_ascii=False, indent=1, default=float) + "\n")
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float) + "\n")
    f = lambda x: f"{x['bets']:7d} 的中 {x['hit_rate']:.3f} 見込み {x['expected']:.2f} 実際 {x['roi']:.3f} 下限 {x['lower95']:.3f}"  # noqa: E731
    print(rep["rows"], rep["races"], "lead", rep["lead_median_min"])
    for n in ("ev", "ev_odds"):
        for k, x in rep[n].items():
            print(f"{k:28s}", f(x), "期間", [round(v.get("roi", np.nan), 3) for v in x["period"].values()], "参考" if x["reference"] else "")
    for n in ("ev_ge_09", "ev_ge_10", "all"):
        print(n, f(rep[n]), [round(v.get("roi", np.nan), 3) for v in rep[n]["period"].values()])
    print("年別 1.0 以上", {y: round(v, 2) for y, v in rep["by_year_ev_ge_10"].items()})
    print(rep["vs_late"])
    for name in ("t10", "tyb", "final"):
        x = rep["later_odds"][name]
        print(name, {k: round(v["roi"], 3) for k, v in x.items()}, "1.0 以上", x["ge_1.0"]["bets"], round(x["ge_1.0"]["lower95"], 3), round(x["ge_1.0"]["since2019"], 3))


if __name__ == "__main__":
    freeze_prev(Path(sys.argv[2])) if sys.argv[1:2] == ["freeze-prev"] else main()
