"""Outcome-free construction of comparisons, then read results for explanation."""

from pathlib import Path

import evaluate_finish as e
import numpy as np
import pandas as pd

sc, s, OUT = e.sc, e.s, e.OUT


def main():
    assert all(
        s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "checked.json").items()
    )
    z, y, _, _ = sc.data()
    z = z.copy()
    pick = e.one(
        z, z.free & z.r45 & z.short & z.d_ev.between(0.8, 1) & z.gain_win.ge(0.005)
    )
    low = z.free & z.r45 & z.short & z.d_ev.between(0.8, 1)
    # Reference at identical races, plus a negative control from different races.
    P = e.one(z, low)
    comp = dict(
        selected=pick,
        other=P & ~z.race_id.isin(z.loc[pick, "race_id"]),
        same=P & z.race_id.isin(z.loc[pick, "race_id"]),
        weak=pick & z.vulnerable,
        kept_out=pick & ~z.vulnerable,
    )
    a = pd.read_csv(OUT / "candidates.csv")
    j = z.source.eq("JRDB")
    assert (j & pick).sum() == 97 and (a.短距離97 & a.出典.eq("JRDB")).sum() == 97
    v = pd.read_parquet(sc.r.q.OUT / "observed.parquet")
    t = pd.concat([z, y], axis=1)
    t["placed"] = v.placed
    t["press_win"] = t.win & v.final_corner.le(3)
    t["rally_win"] = t.win & v.final_corner.gt(3)
    t["lead"] = v.early.le(3)
    t["finish_lead"] = v.final_corner.le(3)
    t["missed"] = ~(t.win & t.top).groupby(t.race_id).transform("max")
    t["mwon"] = (t.win & t.midrank).groupby(t.race_id).transform("max")
    t["style"] = np.where(t.push_ratio.ge(0.5), "press", "rally")
    t["year"] = t.race_date.str[:4].astype(int)
    rows = []
    for period, u in e.sd.et.periods(t[j]):
        if period not in ("all", "early", "later"):
            continue
        for name, flag in comp.items():
            a = u[flag.loc[u.index]]
            for axis, groups in dict(
                total=pd.Series("all", index=a.index),
                race_class=a.class_name,
                style=a["style"],
                hist=a.history_runs.eq(0),
                earlier=a.history_wins.gt(0),
                gate=a.frame,
                course=a.distance,
            ).items():
                for level, b in a.groupby(groups):
                    rows.append(
                        dict(
                            period=period,
                            pool=name,
                            axis=axis,
                            level=level,
                            early=int(b.lead.sum()),
                            last=int(b.finish_lead.sum()),
                            **e.profile(b),
                        )
                    )
        for label, mask in dict(
            direct=u.gain_win.ge(0.005),
            conversion=u.positive,
            prior_won=u.history_wins.gt(0),
            press=u.press_p.ge(0.04) & u.push_ratio.ge(0.5),
            rally=u.rally_p.ge(0.04) & u.push_ratio.lt(0.5),
        ).items():
            pop = u[u.midrank & u.free]
            for (high, own), b in pop.groupby([pop.vulnerable, mask.loc[pop.index]]):
                rows.append(
                    dict(
                        period=period,
                        pool="all47",
                        axis=label,
                        level=f"{int(high)}_{int(own)}",
                        early=int(b.lead.sum()),
                        last=int(b.finish_lead.sum()),
                        **e.profile(b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "mechanism.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        OUT / "delivery.json",
        {
            str(p): s.eh.sha(p)
            for p in [Path(__file__), OUT / "checked.json", OUT / "mechanism.csv"]
        },
    )


if __name__ == "__main__":
    main()
