"""Check whether few known next starts are a proxy for recency. Post hoc."""

from chase import OUT, write, s, HERE
import pandas as pd


def main():
    x = pd.read_parquet(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "flags.parquet")
    records = pd.read_csv(
        HERE / "opponents.csv", dtype={"race_id": str, "horse_id": str}
    )
    evidence = records.set_index(["race_id", "horse_id"]).evidence
    tag = x.join(evidence, on=["race_id", "horse_id"]).evidence
    days = (pd.to_datetime(x.race_date) - x.last_date).dt.days
    flags = {}
    for k in ["C081", "C088"]:
        base = z[k]
        assert tag[base].notna().all()
        flags[k + "_unknown"] = base & tag.eq("unknown")
        flags[k + "_known"] = base & ~tag.eq("unknown")
        for limit in [21, 28, 35]:
            flags[k + "_within" + str(limit)] = base & days.le(limit)
        flags[k + "_beyond28"] = base & days.gt(28)
        flags[k + "_card28"] = base & x.f_previous_days_ago.le(28)
        flags[k + "_card29up"] = base & x.f_previous_days_ago.gt(28)
    flags["extra_unknown"] = flags["C081_unknown"] & ~z.C088
    f = pd.DataFrame(flags)
    assert not f.loc[~x.remain].any().any()
    rows = []
    compare = []
    for src, t in x.groupby("source"):
        for period, a in [
            ("all", t),
            ("early", t[t.year.lt(2024)]),
            ("late", t[t.year.ge(2024)]),
        ]:
            if not len(a):
                continue
            out = s.groups(a, f.loc[a.index], ci=period == "all" and src == "JRDB")
            rows.append(
                out.rename_axis("rule").reset_index().assign(period=period, source=src)
            )
        for k, base in [("old104", x.prior104), ("C081", z.C081), ("C088", z.C088)]:
            u = x[base & x.source.eq(src)]
            for (known, within), v in u.groupby([tag.eq("unknown"), days.le(28)]):
                compare.append(
                    dict(
                        source=src,
                        group=k,
                        no_known=known,
                        within28=within,
                        n=len(v),
                        win=v.win.sum(),
                        paid=v.paid.sum(),
                        roi=v.paid.mean(),
                    )
                )
    write(pd.concat(rows), "interval")
    write(pd.DataFrame(compare), "interval-groups")


if __name__ == "__main__":
    main()
