"""第 20 回の点検(判定の後・採否には使わない): 前日の夜に無いはずの情報が混ざっていないかを疑う(2026-12-23)。

  live/.venv/bin/python scripts/roi_loop/info_screen/r20_why.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import r20

R, Y = r20.R, r20.Y


def loss(d: pd.DataFrame, c: str) -> pd.Series:
    return R.nll(d.assign(v=d[c]), "v", Y.DEV)


def main() -> None:
    target = R.once("r20-why.json")
    f, _ = r20.ready()
    ys = {tp: r20.Timed(f, tp) for tp in r20.TPS}
    d = ys["prev"].d
    race = d.drop_duplicates("race_id").set_index("race_id")
    now = loss(d, "now")
    gain = {c: loss(d, c) - now for c in ("both", "final", "deep")}
    gw = loss(d, "w_deep") - loss(d, "w_base")
    day = race.race_date.reindex(now.index).dt.normalize()
    # 調教分析の配布ファイルの時刻が、当時のまま前日 23 時より前の日
    m = pd.read_parquet(Y.INFO / "r11_src/raw/CYB.parquet", columns=["file_day", "member", "member_time"]).drop_duplicates("member")
    t = pd.to_datetime(m.file_day)
    on_time = set(t[pd.to_datetime(m.member_time) < t - pd.Timedelta(hours=1)].dt.normalize())
    ok = day.isin(on_time).to_numpy()
    se = lambda x, k: float(x.groupby(k).sum().pipe(lambda b: np.sqrt(((b - x.mean() * k.value_counts().reindex(b.index)) ** 2).sum())) / len(x))  # noqa: E731
    part = lambda x, q: {"races": int(q.sum()), "diff": round(float(x[q].mean()), 5), "se": round(se(x[q], day[q]), 5)}  # noqa: E731
    rep = {"steps_now_to": {c: round(float(g.mean()), 5) for c, g in gain.items()},
           "with_body_weight_base_to_deep": round(float(gw.mean()), 5),
           "cyb_file_on_time": {c: {"on_time": part(g, ok), "rewritten_later": part(g, ~ok)} for c, g in gain.items()},
           "years_on_time": {int(k): int(v) for k, v in pd.Series(ok).groupby(day.dt.year.to_numpy()).sum().items()}, "roi_on_time": {}, "overlap": {}, "odds_band": {}}
    dd = d[ys["prev"].dev].reset_index(drop=True)
    on = dd.race_date.dt.normalize().isin(on_time).to_numpy()
    for tp, y in ys.items():
        rep["roi_on_time"][tp] = {c: {n: [int((y.line[c] & q).sum()), round(float(y.pay[y.line[c] & q].mean()), 4)] for n, q in (("on_time", on), ("later", ~on))} for c in ("now", "deep")}
        b = pd.cut(y.odds, [0, 5, 10, 20, 50, 1000])
        rep["odds_band"][tp] = {str(k): [int(v["size"]), round(float(v["mean"]), 4)] for k, v in pd.Series(y.pay[y.line["deep"]]).groupby(b[y.line["deep"]], observed=True).agg(["size", "mean"]).iterrows()}
    a, b = (ys[tp].line["deep"] for tp in r20.TPS)
    pay = ys["prev"].pay
    for n, q in (("both", a & b), ("prev_only", a & ~b), ("t10_only", ~a & b)):
        rep["overlap"][n] = [int(q.sum()), round(float(pay[q].mean()), 4)]
    R.dump(target, rep)


if __name__ == "__main__":
    main()
