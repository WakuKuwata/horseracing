"""Post hoc class and exclusion sensitivity. The full/unrestricted panel is never incremental."""

from pathlib import Path

import evaluate_finish as e
import pandas as pd

sc, s, OUT = e.sc, e.s, e.OUT


def main():
    assert all(
        s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "delivery.json").items()
    )
    z, y, _, _ = sc.data()
    m = z.class_name.eq("未勝利")
    price = z.r45 & z.d_ev.between(0.8, 1)
    rise = z.gain_win.ge(0.005)
    free = z.free
    both = z.vulnerable
    x = free & z.short & price & rise
    masks = dict(
        maiden=x & m,
        other=x & ~m,
        all_short=z.short & price & rise,
        all_maiden=z.short & price & rise & m,
        excluded=z.short & price & rise & m & ~free,
        weak=x & m & both,
        solid=x & m & ~both,
        over=free & ~z.short & price & rise & m,
        over_both=free & ~z.short & price & rise & m & both,
        over_other=free & ~z.short & price & rise & ~m,
        maiden_price=free & z.short & price & m,
        maiden_not_up=free & z.short & price & m & ~rise,
        maiden_67=free
        & z.short
        & m
        & z.d_rank.between(6, 7)
        & z.d_ev.between(0.8, 1)
        & rise,
        maiden_value=free & z.short & m & z.r45 & z.band & rise,
        no1150=x & m & z.distance.ne(1150),
        prior=x & m & z.history_runs.ge(1),
    )
    flags = {k: e.one(z, a) for k, a in masks.items()}
    v = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    t = pd.concat([z, y], axis=1)
    t["placed"] = v.placed
    t["press_win"] = t.win & v.final_corner.le(3)
    t["rally_win"] = t.win & v.final_corner.gt(3)
    t["missed"] = ~(t.win & t.top).groupby(t.race_id).transform("max")
    t["year"] = t.race_date.str[:4].astype(int)
    rows = []
    for src, part in t.groupby("source"):
        for period, u in e.sd.et.periods(part):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            w = (
                e.sd.ev.weights(len(days))
                if period in ("all", "early", "later")
                else None
            )
            for name, b in flags.items():
                a = u[b.loc[u.index]]
                row = e.sd.et.sc.metrics(a, days, w)
                row.update(e.profile(a))
                rows.append(dict(source=src, period=period, rule=name, **row))
    pd.DataFrame(rows).to_csv(
        OUT / "class_check.csv", index=False, encoding="utf-8-sig"
    )
    a = pd.read_csv(OUT / "candidates.csv", dtype={"レースID": str})
    a["クラス"] = a.レースID.map(
        t.drop_duplicates("race_id").set_index("race_id").class_name
    )
    a["短距離未勝利52"] = a.短距離97 & a.クラス.eq("未勝利")
    assert a.loc[a.出典.eq("JRDB") & a.短距離未勝利52, "的中"].sum() == 16
    a.to_csv(OUT / "details.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        OUT / "report.json",
        {
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                OUT / "delivery.json",
                OUT / "class_check.csv",
                OUT / "details.csv",
            ]
        },
    )


if __name__ == "__main__":
    main()
