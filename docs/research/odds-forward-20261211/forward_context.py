"""Check whether the post hoc rule transfers to previously excluded races."""

from pathlib import Path

import numpy as np
import pandas as pd
from forward_fit import OUT, check, record


def main():
    for k in ["fits", "selection", "result", "audit", "delivery"]:
        check(OUT / (k + ".json"))
    cols = "source race_id race_date horse_number short p_switch adv low d_ev joint track_code prev_surface midrank unused_forward score d_rank paid win maiden_race converted early group47".split()
    t = pd.read_parquet(OUT / "replay.parquet", columns=cols)
    q = t.midrank & t.prev_surface.eq(t.track_code) & t.joint.ge(0.035)
    b = t.short & t.p_switch.ge(0.15) & t.adv.ge(0.05) & t.low.between(3, 20)
    c = ~t.short & t.p_switch.ge(0.20) & t.d_ev.between(0.60, 1)
    a = (
        t[q & (b | c)]
        .sort_values(["score", "d_rank", "horse_number"], ascending=[False, True, True])
        .drop_duplicates("race_id")
    )
    log = pd.read_csv(OUT / "post_tickets.csv", dtype={"race_id": str})
    assert set(
        zip(a.loc[a.unused_forward, "race_id"], a.loc[a.unused_forward, "horse_number"])
    ) == set(zip(log.loc[log.joint84, "race_id"], log.loc[log.joint84, "horse_number"]))
    rows = []
    for src, z in a.groupby("source"):
        for key, m in dict(
            all=z.win.notna(), past=~z.unused_forward, new=z.unused_forward
        ).items():
            for segment, y in dict(
                full=m,
                other=m & ~z.maiden_race,
                maiden=m & z.maiden_race,
                short=m & z.short,
                over=m & ~z.short,
            ).items():
                for period, v in dict(
                    all=y,
                    early=y & z.race_date.lt("2024"),
                    later=y & z.race_date.ge("2024"),
                ).items():
                    x = z[v]
                    rows.append(
                        dict(
                            source=src,
                            period=period,
                            scope=key,
                            rule=segment,
                            n=len(x),
                            wins=x.win.sum(),
                            roi=x.paid.mean(),
                            net=x.paid.sum() - 100 * len(x),
                            fronts=x.converted.sum(),
                            front_wins=(x.converted & x.win).sum(),
                        )
                    )
    u = a[a.source.eq("JRDB") & a.unused_forward]
    assert len(u) == 84 and u.win.sum() == 16 and u.paid.sum() == 14030
    assert np.isclose(u.loc[u.race_date.ge("2024"), "paid"].mean(), 145.2173913043478)
    path = OUT / "transfer.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    u.sort_values("race_date").to_csv(
        OUT / "joint84.csv", encoding="utf-8-sig", index=False
    )
    record(
        "verified.json",
        [OUT / "delivery.json", Path(__file__), path, OUT / "joint84.csv"],
    )


if __name__ == "__main__":
    main()
