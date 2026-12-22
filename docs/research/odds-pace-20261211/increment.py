"""Decompose the prior additions into previously found and additional tickets."""

from pathlib import Path

import evaluate_pace as e
import pandas as pd

sc, s, OUT = e.sc, e.s, e.OUT


def main():
    z, y = sc.load()
    fields = sc.grid(z)
    flags = {}
    for k, b in fields.items():
        if k.startswith("prior."):
            flags[k + ".ex27"] = b & ~z.old27
            flags[k + ".in27"] = b & z.old27
    both = fields["prior.all.both"]
    flags.update(
        both=both,
        D_both=z.D | both,
        both_new=both & ~z.D_race,
        all_both=z.prior234 | z.D | both,
        both_long=both & z.long,
        both_mid=both & z.mid,
        both_front=both & z.front_fit,
        both_late=both & z.late_fit,
        duel=fields["prior.all.speed_duel"],
        old27=z.old27,
        only_new=both & ~z.D_race & ~z.old27,
        old_plus_both=z.old27 | both,
    )
    data = pd.concat([z, y], axis=1)
    data["year"] = data.race_date.str[:4].astype(int)
    rows = []
    for src, part in data.groupby("source"):
        for period, u in e.sd.et.periods(part):
            if u.empty or period == "forward":
                continue
            days = sorted(u.race_date.unique())
            w = (
                e.sd.ev.weights(len(days))
                if period in ("all", "early", "later")
                else None
            )
            for k, b in flags.items():
                a = u[b.loc[u.index]]
                if k.startswith("prior.") and period not in ("all", "early", "later"):
                    continue
                d = e.sd.et.sc.metrics(a, days, None if k.startswith("prior.") else w)
                rows.append(dict(source=src, period=period, rule=k, **d))
    pd.DataFrame(rows).to_csv(OUT / "increment.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        OUT / "audit.json",
        {
            str(p): s.eh.sha(p)
            for p in [Path(__file__), OUT / "checks.json", OUT / "increment.csv"]
        },
    )


if __name__ == "__main__":
    main()
