"""Export all pre-race forecasts plus an independent ticket and sensitivity check."""

from pathlib import Path

import evaluate_pace as ep
import pandas as pd

sc, s, OUT = ep.sc, ep.s, ep.OUT


def main():
    for name in ("manifest", "checks", "audit"):
        assert all(
            s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / (name + ".json")).items()
        )
    z, y = sc.load()
    both = z.extension & z.flow & z.retention_fit
    z["ticket"] = both
    z["course"] = z.venue + z.surface + z.distance.astype(str)
    z["time"] = pd.to_timedelta(z.decision, unit="m").astype(str).str[7:15]
    z["expect"] = z.pace_normal + z.pace_shift
    z["held_expect"] = z.retain_normal + z.retain_shift
    cols = "source race_date race_id time course horse_number frame D extension old27 d_rank market_rank d_p low d_ev first3 last3 inside outside_fast near pos pos_rank pace_normal pace_shift expect retain_normal retain_shift held_expect flow_class flow retention_fit neutral situated lift upgrade ticket".split()
    a = z[cols].copy()
    a.columns = "出典 日付 レースID 時刻 コース 馬番 枠 D基準 前回117 前回27 D順位 人気 D勝率 単勝 期待倍率 過去前半順位比 過去上がり順位比 内の先行型 外の先行型 両隣の先行型 先行確率 先行予測順位 基準秒 予測秒差 予測秒 基準前残り数 予測前残り増減 予測前残り数 展開分類 展開有利 前残り適合 基準3着内率 展開込3着内率 変化 1pt上昇 両方一致22".split()
    a.to_csv(
        OUT / "pregame.csv.gz",
        index=False,
        encoding="utf-8-sig",
        compression={"method": "gzip", "mtime": 0},
    )
    t = pd.read_csv(OUT / "tickets.csv")
    u = t[t.前回117 & t.展開有利 & t.前残り適合 & t.出典.eq("JRDB")]
    assert (len(u), u.的中.sum(), u.払戻円.sum()) == (22, 4, 3310)
    assert u.loc[u.前回27, "払戻円"].sum() == 2890
    j = z.source.eq("JRDB")
    assert (
        not (both & (z.D | z.prior234)).any() and y.loc[both & j, "paid"].sum() == 3310
    )
    assert (z.loc[j, "D"].sum(), y.loc[j & z.D, "paid"].sum()) == (151, 33560)
    out = []
    for eps in (0, 0.01, 0.05, 0.10):
        for name, m in [("all", j), ("later", j & z.race_date.ge("2024"))]:
            b = y[both & m & z.pace_shift.abs().ge(eps)]
            out.append(
                dict(
                    threshold=eps,
                    period=name,
                    n=len(b),
                    hits=int(b.win.sum()),
                    roi=b.paid.mean(),
                )
            )
    print(pd.DataFrame(out))
    pd.DataFrame(out).to_csv(OUT / "sensitivity.csv", index=False)
    s.eh.write(
        OUT / "delivery.json",
        {
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                OUT / "audit.json",
                OUT / "sensitivity.csv",
                OUT / "pregame.csv.gz",
            ]
        },
    )


if __name__ == "__main__":
    main()
