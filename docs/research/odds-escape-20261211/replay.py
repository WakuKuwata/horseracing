"""Reconstruct the previous broad tickets, freeze 100 new masks and settle."""

import json
import numpy as np
import pandas as pd
from train import HERE, KEY, OUT, PREV, sha, folder
import score as h

s = h.s


def write(df, name):
    df.to_csv(HERE / name, index=False, float_format="%.7f")


def data():
    fit = json.loads((HERE / "fit.json").read_text())
    for k in ("pred", "facts"):
        assert sha(OUT / (k + ".parquet")) == fit[k]
    x = h.data()
    _, w, _ = h.rules(x)
    x["previous388"] = x.existing
    x["pair"] = w.H084 | w.H016
    old = pd.read_csv(PREV / "wide-extra.csv", dtype={"race_id": str, "horse_id": str})
    old = old[old.pair]
    match = x[x.pair].merge(
        old, on=KEY + ["source", "low", "paid", "win"], validate="1:1"
    )
    assert len(match) == len(old) == x.pair.sum() and np.allclose(
        match.decision_x, match.decision_y, rtol=0, atol=5.1e-8
    )
    x["existing"] = x.previous388 | x.pair
    assert not (x.previous388 & x.pair).any() and x[x.existing].race_id.is_unique
    assert x[x.existing].groupby("source").paid.agg(["size", "sum"]).to_dict(
        "index"
    ) == {"JRDB": dict(size=623, sum=97250), "JRA": dict(size=23, sum=1630)}
    for f in (OUT / "pred.parquet", folder("hold") / "leader.parquet"):
        x = x.merge(pd.read_parquet(f), on=KEY, how="left", validate="1:1")
    assert x["head"].notna().equals(x.lead.notna()) and x["head"].notna().sum() == 59600
    x["free"] = ~x.groupby("race_id").existing.transform("any") & x["head"].notna()
    assert x[x.free].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 3280,
        "JRA": 109,
    }
    x["old_joint"] = x.lead * x.lead_win
    x["escape"] = x["head"] * x.head_win
    x["overall"] = x.escape + (1 - x["head"]) * x.holdout
    return x


def rules(x):
    r = x.D_rank
    parts = (
        [("all", r.notna()), ("1-3", r.le(3))]
        + [(str(i), r.eq(i)) for i in range(4, 8)]
        + [
            ("8+", r.ge(8)),
            ("short", x.short),
            ("mid", x.mid),
            ("4-7", r.between(4, 7)),
        ]
    )
    popular = x.market_rank.le(5)
    b = popular & x["head"].ge(0.15)
    c = b & x.head_win.ge(0.20)
    choices = [
        popular & x.lead.ge(0.15),
        b,
        c,
        c & x.weak,
        c & x.quiet.ge(0.5),
        c & x.relaunch.ge(0.2),
        c & x.front_resist.ge(0.5),
        c & x.head_win.gt(x.lead_win),
        x["head"].ge(0.15) & x.market_rank.le(7) & (x.escape * x.low >= 1),
        b & (x.overall * x.low >= 1),
    ]
    order = {
        k: x.sort_values([k, "horse_number"], ascending=[False, True]).index
        for k in ["old_joint", "escape"]
    }
    flags = {}
    meta = []
    for i, (scope, part) in enumerate(parts):
        for j, cond in enumerate(choices, 1):
            name = f"P{i * 10 + j:03d}"
            idx = order["old_joint" if j == 1 else "escape"]
            rows = idx[
                (x.free & x.valid & part & cond).loc[idx].fillna(False).to_numpy(bool)
            ]
            flags[name] = x.index.isin(rows[~x.race_id.loc[rows].duplicated()])
            meta.append(dict(rule=name, scope=scope, condition=j))
    z = pd.DataFrame(flags)
    assert (
        z.groupby(x.race_id).sum().max().max() == 1 and not z.loc[~x.free].any().any()
    )
    return z, pd.DataFrame(meta).set_index("rule")


def main():
    x = data()
    z, t = rules(x)
    fixed, roll, sel = s.choose(x, z)
    write(sel, "selection.csv")
    f = z.assign(fixed=fixed, annual=roll)
    for y in range(2023, 2027):
        changed = x.assign(paid=x.paid.mask(x.year.ge(y) | x.source.eq("JRA"), 99999))
        assert s.choose(changed, z)[1][x.year.eq(y)].equals(roll[x.year.eq(y)])
    # Only attach realized position and timing labels after all selection.
    prev = pd.read_parquet(folder("hold") / "audit.parquet")
    assert prev[KEY].equals(x[KEY])
    for k in ["name", "s3", "s4", "rank_end", "real_finish", "final", "track_code"]:
        x[k] = prev[k]
    facts = pd.read_parquet(OUT / "facts.parquet")
    x = x.merge(
        facts.rename(columns={k: "y_" + k for k in facts if k not in KEY}),
        on=KEY,
        how="left",
        validate="1:1",
    )
    assert np.allclose(x.y_known4, x.s4, equal_nan=True) and x[KEY].equals(prev[KEY])
    x["route"] = x.s4.eq(1) & x.win
    cols = (
        KEY
        + "name source decision low paid win refund class_name track_code distance year D_rank D_win D_ev A_ev mean_ev top favsupport weak market_rank support s3 s4 rank_end real_finish final previous388 pair existing X074 free valid skipped total reach convert lead lead_win old_joint escape overall route".split()
    )
    cols += list(pd.read_parquet(OUT / "pred.parquet").columns.difference(KEY)) + [
        k for k in x if k.startswith("y_")
    ]
    audit = x[cols].join(f)
    audit.to_parquet(OUT / "audit.parquet", index=False)
    write(audit.loc[f.any(axis=1) | x.existing], "tickets.csv")
    rows = []
    stats = []
    for (src, year), u in x.groupby(["source", "year"]):
        rows.append(
            dict(
                source=src,
                year=year,
                races=u.race_id.nunique(),
                existing=u.existing.sum(),
                free=u.loc[u.free, "race_id"].nunique(),
                skipped=u.loc[u.free & u.skipped, "race_id"].nunique(),
                runners=u.free.sum(),
            )
        )
        a = f.loc[u.index].assign(existing=u.existing)
        pay = a.mul(u.paid, axis=0)
        n = a.sum()
        stats.append(
            pd.DataFrame(
                dict(
                    source=src,
                    year=year,
                    tickets=n,
                    hits=a.mul(u.win, axis=0).sum(),
                    lead_hits=a.mul(u.route, axis=0).sum(),
                    roi=pay.sum() / n,
                    profit=pay.sum() - 100 * n,
                    zero1=(pay.sum() - pay.max()) / n,
                )
            )
        )
    write(pd.DataFrame(rows), "coverage.csv")
    write(pd.concat(stats).rename_axis("rule").reset_index(), "years.csv")
    write(
        f.assign(existing=x.existing)
        .mul(x.paid - 100, axis=0)
        .groupby([x.source, x.race_date])
        .sum()
        .reset_index(),
        "daily-net.csv",
    )
    jr = x.source.eq("JRDB")
    out = []
    for name, mask in [
        ("early", jr & x.year.lt(2024)),
        ("late", jr & x.year.ge(2024)),
        ("all", jr),
        ("walk", jr & x.year.ge(2023)),
        ("official", ~jr),
        ("skipped", jr),
        ("official_skipped", ~jr),
    ]:
        u = x[mask].assign(A_high=x.existing[mask])
        a = f[mask]
        if name.endswith("skipped"):
            a = a.mul(u.skipped, axis=0)
        if name in ["early", "all", "skipped"]:
            a = a.drop(columns="annual")
        v = s.groups(u, a, ci=name in ["all", "late"])
        for col, val in dict(
            led=u.s4.eq(1),
            lead_hits=u.route,
            lead_paid=u.paid * u.route,
            expected_led=u["head"],
            expected_lead_hits=u.escape,
            expected_wins=u.overall,
        ).items():
            v[col] = a.mul(val, axis=0).sum()
        out.append(v.rename_axis("rule").reset_index().assign(period=name))
        if name in ["early", "late", "all", "official", "skipped"]:
            t = t.join(v.add_prefix(name + "_"))
    write(pd.concat(out, ignore_index=True), "results.csv")
    t["train_pass"] = (t.early_tickets >= 50) & (t.early_zero_top1 > 100)
    t["late_pass"] = (
        (t.late_roi_adj_lo > 100)
        & (t.late_combined_adj_lo > 100)
        & (t.late_net_adj_lo > 0)
        & (t.late_zero_top1 > 100)
        & (t.late_combined_zero_top1 > 100)
    )
    t["pass_both"] = t.train_pass & t.late_pass
    assert t.train_pass.equals(sel[sel.year == 2024].set_index("rule").passed)
    write(t.reset_index(), "candidates.csv")
    info = dict(
        selected=sel[sel.selected][["year", "rule"]].to_dict("records"),
        positive=int((t.all_roi > 100).sum()),
        nonempty=int((t.all_tickets > 0).sum()),
        distinct=len(np.unique(z.to_numpy().T, axis=0)),
        passed=t.index[t.pass_both].tolist(),
        early=t.index[t.train_pass].tolist(),
        late=t.index[t.late_pass].tolist(),
        hashes={
            str(p.name): sha(p)
            for p in [
                HERE / "protocol.md",
                HERE / "fit.json",
                HERE / "replay.py",
                OUT / "audit.parquet",
                PREV / "wide-extra.csv",
                folder("hold") / "leader.parquet",
            ]
        },
    )
    (HERE / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
