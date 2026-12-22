"""買う線(期待値の下限)ごとの過去の回収率・下限・点数・的中率の表(2026-12-22・説明の表で、採否ではない)。

  training/.venv/bin/python scripts/roi_loop/winplace/lines.py

市場の扱いは docs/roi-loop-20261211/market-use-policy-20261222.md のとおり(当日のオッズは判断時点の値だけ・動きは使わない)。
- 直前: 画面の期待値の表(liveroi.py)と同じ行・同じ期待値。線 × 買う頭数(線以上の全部 / レースで 1 頭)× 金額(均等 / 1 万円 ÷ オッズ)。
- 確認: 判断時点の出馬表の馬を対象にした版(第 11 回の比べる相手)。取消・除外は返還。
- 前日: 前日の参考の買い(211)と同じ規則で、線だけを替える(20 倍以下・レースで 1 頭)。
保存済みの表(liveroi・r11)の数字を再現できなければ止める。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "info_screen")]
import liveroi as L  # noqa: E402
import r11 as Q  # noqa: E402

D, W, WK = L.D, Q.W, Q.WK
OUT = D.DOC / "buy-lines-20261222.json"
LINES = [0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30]
PERIOD = {"2003-2026": (2003, 2026), "2010-2018": (2010, 2018), "2019-2026": (2019, 2026)}


def stats(b: pd.DataFrame, races: int, days: int) -> dict:
    """b: day・year・race_id・O・cost・paid(有効な購入だけ)。"""
    if len(b) < 2:
        return {"bets": len(b)}
    g = b.groupby("day")[["cost", "paid"]].sum().to_numpy(float)
    roi, lb = D.lower(g[:, 0], g[:, 1])
    y = b.groupby("year")[["cost", "paid"]].sum()
    y = y.paid / y.cost
    trimmed = b.paid.drop(b.paid.nlargest(10).index).sum() / b.cost.sum()  # 払戻の大きい 10 点を外れとみなす
    won = b.paid.gt(0)
    return {"bets": len(b), "bets_per_day": len(b) / days, "races": int(b.race_id.nunique()), "race_share": b.race_id.nunique() / races,
            "hit_rate": float(won.mean()), "race_hit_rate": float(won.groupby(b.race_id).any().mean()), "odds_median": float(b.O.median()),
            "roi": roi, "lower95": lb, "roi_without_top10": float(trimmed), "years": len(y), "years_ge_1": int((y >= 1).sum()),
            "worst_year": float(y.min()), "by_year": {int(k): float(v) for k, v in y.items()}}


def grid(o: pd.DataFrame, sels: tuple[str, ...], stakes: tuple[str, ...]) -> list[dict]:
    """o: race_id・horse_number・day・year・O・ev・mult(1 円あたりの払戻)・valid。"""
    o = o.sort_values(["race_id", "ev", "horse_number"], ascending=[True, False, True])
    first = ~o.race_id.duplicated()
    out = []
    for sel in sels:
        for line in LINES:
            m = (o.ev >= line) & (first if sel == "top1" else True) & o.valid
            for stake in stakes:
                b = o[m].assign(cost=100.0 if stake == "flat" else 10000.0 / o.O[m])
                b["paid"] = b.cost * b.mult
                row = {"line": line, "select": sel, "stake": stake}
                for k, (a, z) in PERIOD.items():
                    pool = o[o.year.between(a, z)]
                    row[k] = stats(b[b.year.between(a, z)], pool.race_id.nunique(), pool.day.nunique())
                out.append(row)
    return out


def near(a: float, b: float, name: str) -> None:
    if abs(a - b) > 1e-9:
        raise SystemExit(f"NOT_REPRODUCED:{name}:{a}:{b}")


def pick(rows: list[dict], line: float, sel: str, stake: str) -> dict:
    return next(r for r in rows if (r["line"], r["select"], r["stake"]) == (line, sel, stake))


def settled(u: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    s = W.settle(panel, u[WK].assign(kind="win", stake=1.0))
    if not s[WK].equals(u[WK].reset_index(drop=True)):
        raise SystemExit("SETTLE_ORDER")
    return u.reset_index(drop=True).assign(day=s.race_date.dt.normalize(), mult=s.paid, valid=s.status.eq("valid"))


def main() -> None:
    t = L.table()
    main_ = t.assign(day=t.race_date, mult=t.pay, valid=True)
    tyb = grid(main_, ("all", "top1"), ("flat", "inverse"))
    saved = json.loads(L.OUT.read_text())
    for line, key in ((0.90, "ev_ge_09"), (1.00, "ev_ge_10")):
        x = pick(tyb, line, "all", "flat")["2003-2026"]
        near(x["roi"], saved[key]["roi"], key)
        near(x["lower95"], saved[key]["lower95"], key)
        near(x["bets"], saved[key]["bets"], key)

    panel, r11 = Q.full_panel(), json.loads((D.DOC / "r11.json").read_text())
    u = Q.tyb_frame()
    u["ev"] = Q.r6._softmax((np.log(u.qw) + u.f_old).to_numpy(), u.race_id) * u.Ow.to_numpy()
    strict = grid(settled(u.assign(O=u.Ow), panel), ("all", "top1"), ("flat", "inverse"))
    near(pick(strict, 1.00, "all", "flat")["2019-2026"]["roi"], r11["tyb"]["old"]["roi"], "r11.tyb.old")

    o = pd.read_parquet(Q.WP / "r7/pred.parquet").sort_values(WK).reset_index(drop=True)
    o["ev"] = o.M1_p_win * o.M1_r_win * o.Ow
    o = settled(o.assign(O=o.Ow), panel)
    pool = {k: (int(o[o.year.between(*v)].race_id.nunique()), int(o[o.year.between(*v)].day.nunique())) for k, v in PERIOD.items()}
    rid, prev = pd.factorize(o.race_id)[0], []
    for line in LINES:
        m = D.pick(o.ev.to_numpy(), o.O.to_numpy(), rid, line, 20, "top1", strict=True)  # 211 と同じ選び方(線だけ替える)
        for stake in ("flat", "inverse"):
            b = o[m & o.valid.to_numpy()]
            b = b.assign(cost=100.0 if stake == "flat" else 10000.0 / b.O)
            b["paid"] = b.cost * b.mult
            prev.append({"line": line, "select": "top1", "stake": stake}
                        | {k: stats(b[b.year.between(*v)], *pool[k]) for k, v in PERIOD.items()})
    near(pick(prev, 0.90, "top1", "flat")["2019-2026"]["roi"], r11["prev"]["old"]["roi"], "r11.prev.old")

    OUT.write_text(json.dumps({"tyb": tyb, "tyb_as_of_entries": strict, "prev": prev}, ensure_ascii=False, indent=1, default=float) + "\n")
    print("REPRODUCED ev_ge_09 / ev_ge_10 / r11.tyb.old / r11.prev.old")
    for name, rows in (("直前", tyb), ("直前・出馬表の馬", strict), ("前日", prev)):
        for r in rows:
            print(name, f"{r['line']:.2f} {r['select']:5s} {r['stake']:7s}", end="")
            for k in PERIOD:
                x = r[k]
                print(f" | {k} {x['roi']:.3f}({x['lower95']:.3f}) 点{x['bets']} 日{x['bets_per_day']:.1f} R{x['race_share']:.2f} 的{x['hit_rate']:.3f} "
                      f"上位除{x['roi_without_top10']:.3f} 年{x['years_ge_1']}/{x['years']} 最悪{x['worst_year']:.2f}", end="")
            print()


if __name__ == "__main__":
    main()
