"""Post-hoc checks. Test identical races and compare to frozen probabilities."""

from pathlib import Path

import evaluate_pace as ep
import pandas as pd

sc, s, OUT = ep.sc, ep.s, ep.OUT


def main():
    assert all(
        s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "manifest.json").items()
    )
    z, y = sc.load()
    t = z.merge(
        pd.read_parquet(OUT / "actual.parquet"), on=sc.f.key, how="left", validate="1:1"
    )
    t = pd.concat([t, y], axis=1)
    t["year"] = t.race_date.str[:4].astype(int)
    assert (t[sc.f.key].to_numpy() == z[sc.f.key].to_numpy()).all()
    pool = s.groups(z)
    lone = sc.gates(z)["lone"]
    masks = {
        "lone": lone,
        "dirt_lone": lone & z.dirt,
        "field_front": z.ready & z.pos_rank.eq(1),
        "flow": z.flow,
        "unfavorable": z.flow_class.isin(["先行逆風", "差し逆風"]),
        "up": z.upgrade,
        "down": z.ready & z.lift.le(-0.01),
        "old27": z.old27,
        "prior": z.extension,
        "rest": z.extension & ~z.old27,
        "left33": z.extension & z.dirt & ~z.old27,
    }
    for k, base in pool.items():
        for m, gate in [
            ("flow", z.flow),
            ("up", z.upgrade),
            ("lone", lone),
            ("dirt_lone", lone & z.dirt),
            ("dirt_not_lone", ~lone & z.dirt),
            ("dirt_1", z.ready & z.dirt & z.pos_rank.eq(1)),
            ("base_1", z.ready & z.dirt & z.pos_base_rank.eq(1)),
            ("fast_1", z.ready & z.dirt & z.front_rank.eq(1)),
            ("up_or_flow", z.upgrade | z.flow),
            ("no_signal", ~(z.upgrade | z.flow)),
        ]:
            masks[k + "." + m] = sc.pick(z, base & gate)
    for name, side in [("over", ~z.short), ("short", z.short)]:
        for signal, good, bad in [
            ("lift", z.upgrade, z.ready & z.lift.le(-0.01)),
            ("flow", z.flow, masks["unfavorable"]),
        ]:
            # One pair per race, closest D probability within 1 percentage point.
            cols = ["race_id", "d_p", "horse_number"]
            a = z.loc[side & good, cols].reset_index()
            b = z.loc[side & bad, cols].reset_index()
            pairs = a.merge(b, on="race_id")
            pairs["gap"] = (pairs.d_p_x - pairs.d_p_y).abs()
            pairs = (
                pairs[pairs.gap.le(0.01)]
                .sort_values(["gap", "horse_number_x", "horse_number_y"])
                .drop_duplicates("race_id")
            )
            masks[name + "." + signal + ".A"] = z.index.isin(pairs.index_x)
            masks[name + "." + signal + ".B"] = z.index.isin(pairs.index_y)
    rows = []
    for source, part in t.groupby("source"):
        for period, u in ep.sd.et.periods(part):
            if period not in ("all", "early", "later") or not len(u):
                continue
            for k, m in masks.items():
                a = u.loc[u.index.intersection(t.index[m])]
                if not k.startswith("short."):
                    a = a[~a.short]
                if a.empty:
                    continue
                r = dict(
                    source=source,
                    period=period,
                    rule=k,
                    n=len(a),
                    hits=int(a.win.sum()),
                    win=a.win.mean(),
                    roi=a.paid.mean(),
                    d=a.d_p.mean(),
                    q=a.market.mean(),
                    early=a.front.mean(),
                    placed=a.placed.mean(),
                    base=a.neutral.mean(),
                    lift=a.lift.mean(),
                    pos=a.pos.mean(),
                    tempo=(a.seconds - a.pace_normal).mean(),
                    forecast=a.pace_shift.mean(),
                    old27=int(a.old27.sum()),
                )
                rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "diagnostic.csv", index=False, encoding="utf-8-sig")
    s.eh.write(
        OUT / "checks.json",
        {
            str(p): s.eh.sha(p)
            for p in [Path(__file__), OUT / "manifest.json", OUT / "diagnostic.csv"]
        },
    )


if __name__ == "__main__":
    main()
