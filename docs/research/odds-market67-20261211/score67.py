"""Replay only races outside the frozen 964, separately by quote source."""

import json
import numpy as np
import pandas as pd
from model67 import HERE, KEY, OUT, PREV, sha, folder
import settle as previous

s = previous.s


def write(df, name):
    df.to_csv(HERE / name, index=False, float_format="%.8f")


def data():
    fit = json.loads((HERE / "fit.json").read_text())
    assert (
        sha(OUT / "pred.parquet") == fit["pred"]
        and sha(HERE / "model67.py") == fit["code"]
    )
    path = folder("turn14") / "audit.parquet"
    assert (
        sha(path)
        == json.loads((PREV / "result.json").read_text())["hashes"]["audit.parquet"]
    )
    x = pd.read_parquet(path)
    x = x[
        [
            k
            for k in x
            if (not k.startswith("T") or k == "T079") and k not in ["fixed", "annual"]
        ]
    ]
    x["maiden"] = x.class_name.eq("未勝利")
    x["debut"] = x.class_name.eq("新馬")
    x["old82"] = x.T079 & ~x.maiden
    x["prior882"] = x.existing
    x["existing"] = x.prior882 | x.old82
    assert x[x.existing].race_id.is_unique
    for src, n, pay in [("JRDB", 964, 152890), ("JRA", 44, 5010)]:
        check = pd.read_csv(
            PREV / (src + "-without-maiden.csv"), dtype={"レースID": str}
        )
        v = x[x.old82 & x.source.eq(src)]
        a = v.merge(
            check,
            left_on=["race_id", "horse_number", "low", "paid"],
            right_on=["レースID", "馬番", "単勝", "払戻円"],
            validate="1:1",
        )
        assert len(a) == len(check) == len(v) and np.allclose(
            a.decision, a.判断時点JST分, atol=5.1e-8, rtol=0
        )
        u = x[x.existing & x.source.eq(src)]
        assert len(u) == n and u.paid.sum() == pay
    x = x.merge(
        pd.read_parquet(OUT / "pred.parquet"), on=KEY, how="left", validate="1:1"
    )
    x["free"] = ~x.groupby("race_id").existing.transform("any") & x.retained.notna()
    assert x[x.free].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 2939,
        "JRA": 88,
    }
    x["virgin"] = ~x.groupby("race_id").T079.transform("any")
    x["six"] = x.market_rank.between(6, 7)
    x["path67"] = x.retained * x.convert67
    x["total67"] = x.path67 + (1 - x.retained) * x.outside67
    x["value67"] = x.total67 * x.low
    x["improving"] = x.f_idm_velocity.gt(0).fillna(False) | x.f_gap_improve.round(7).gt(
        0
    )
    return x


def rules(x):
    ok = ~x.maiden
    parts = [
        ("maiden", x.maiden),
        ("debut", x.debut),
        ("one", x.class_name.eq("1勝")),
        ("upper", x.class_name.isin(["2勝", "3勝", "オープン"])),
        ("short", ok & x.distance.le(1200)),
        ("14", ok & x.distance.eq(1400)),
        ("mid", ok & x.distance.between(1500, 2000)),
        ("long", ok & x.distance.gt(2000)),
        ("except", ok),
        ("all", x.distance.notna()),
    ]
    m = x.six & x.D_rank.between(4, 7)
    k = x.retained.ge(0.2)
    b = m & k
    val = x.value67.ge(1)
    choices = [
        m & x.keep.ge(0.2) & (x.turn_total * x.low >= 1),
        b,
        b & val,
        b & x.f_workout_rank.ge(0.75),
        b & x.f_cross.gt(0),
        b & x.f_rival_fast.le(3),
        b & x.trip_change.ge(0),
        b & x.improving,
        b & x.f_work_supported.eq(1) & x.f_blood.gt(0),
        x.six & x.D_rank.between(3, 8) & k & val,
    ]
    order = {
        k: x.sort_values([k, "horse_number"], ascending=[False, True]).index
        for k in ["turn_path", "path67"]
    }
    flags = {}
    meta = []
    for i, (scope, part) in enumerate(parts):
        for j, cond in enumerate(choices, 1):
            name = f"M{i * 10 + j:03d}"
            idx = order["turn_path" if j == 1 else "path67"]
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
    audit = x.join(f)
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
                    second_hits=a.mul(u.second_hit, axis=0).sum(),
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
        ("strict", jr),
        ("official_strict", ~jr),
        ("official_skipped", ~jr),
    ]:
        u = x[mask].assign(A_high=x.existing[mask])
        a = f[mask]
        if name.endswith("strict"):
            a = a.mul(u.virgin, axis=0)
        if name.endswith("skipped"):
            a = a.mul(u.skipped, axis=0)
        if name in ["early", "all", "skipped"]:
            a = a.drop(columns="annual")
        v = s.groups(u, a, ci=name in ["all", "late"])
        for col, val in dict(
            led=u.s4.eq(1),
            lead_hits=u.route,
            lead_paid=u.paid * u.route,
            second=u.s4.eq(2),
            second_hits=u.second_hit,
            second_paid=u.paid * u.second_hit,
            expected_led=u.onlead,
            expected_lead_hits=u.lead_path,
            expected_second=u.second,
            expected_second_hits=u.second_path,
            expected_wins=u.total67,
            kept=u.y_keep.eq(1),
            kept_hits=u.kept_hit,
            kept_paid=u.kept_hit * u.paid,
            pred_kept=u.retained,
            pred_kept_hits=u.path67,
        ).items():
            v[col] = a.mul(val, axis=0).sum()
        out.append(v.rename_axis("rule").reset_index().assign(period=name))
        if name in ["early", "late", "all", "official", "skipped"]:
            t = t.join(v.add_prefix(name + "_"))
    write(pd.concat(out, ignore_index=True), "results.csv")
    t = t.copy()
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
                HERE / "score67.py",
                OUT / "audit.parquet",
                PREV / "result.json",
            ]
        },
    )
    (HERE / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
