"""Replay new decisions without buying any of the previous 882 races."""

import json
import numpy as np
import pandas as pd
from turn import HERE, KEY, OUT, PREV, sha, folder
import evaluate as prior

s = prior.s


def write(df, name):
    df.to_csv(HERE / name, index=False, float_format="%.7f")


def data():
    fit = json.loads((HERE / "fit.json").read_text())
    for k in ["pred", "facts"]:
        assert sha(OUT / (k + ".parquet")) == fit[k]
    path = folder("dual") / "audit.parquet"
    assert (
        sha(path)
        == json.loads((PREV / "result.json").read_text())["hashes"]["audit.parquet"]
    )
    x = pd.read_parquet(path)
    x = x[
        [k for k in x if not k.startswith(("Q", "y_")) and k not in ["fixed", "annual"]]
    ]
    x["old171"] = (
        x.free
        & x.valid
        & x.D_rank.eq(4)
        & x.market_rank.le(5)
        & x.distance.le(1400)
        & x.both_n.gt(0)
    )
    x["prior711"] = x.existing
    x["existing"] = x.prior711 | x.old171
    assert x[x.existing].race_id.is_unique
    for src, n, pay in [("JRDB", 882, 134010), ("JRA", 37, 5010)]:
        check = pd.read_csv(PREV / (src + "-history4.csv"), dtype={"レースID": str})
        v = x[x.old171 & x.source.eq(src)]
        z = v.merge(
            check,
            left_on=["race_id", "horse_number", "low", "paid"],
            right_on=["レースID", "馬番", "単勝オッズ", "払戻円"],
            validate="1:1",
        )
        assert len(z) == len(check) == len(v) and np.allclose(
            z.decision, z.判断時点JST分, atol=5.1e-8, rtol=0
        )
        base = x[x.existing & x.source.eq(src)]
        assert len(base) == n and base.paid.sum() == pay
    x = x.merge(
        pd.read_parquet(OUT / "pred.parquet"), on=KEY, how="left", validate="1:1"
    )
    x["free"] = ~x.groupby("race_id").existing.transform("any") & x.keep.notna()
    assert x[x.free].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 3021,
        "JRA": 95,
    }
    assert (
        x.loc[x.keep.notna(), "c_n_one"]
        .notna()
        .equals(x.loc[x.keep.notna(), "class_name"].eq("1勝"))
    )
    x["turn_path"] = x.keep * x.reach_win
    x["turn_total"] = x.turn_path + (1 - x.keep) * x.other_win
    x["old_turn"] = (
        x.base_keep * x.base_reach_win + (1 - x.base_keep) * x.base_other_win
    )
    x["held_n"] = (x.keep_rate * x.keep_n).round()
    return x


def rules(x):
    one = x.class_name.eq("1勝")
    a = x.distance.eq(1200)
    b = x.distance.eq(1400)
    short = x.distance.le(1400)
    parts = [
        ("one12", one & a),
        ("one14", one & b),
        ("oneLong", one & ~short),
        ("other12", ~one & a),
        ("other14", ~one & b),
        ("oneShort", one & short),
        ("one", one),
        ("all14", b),
        ("short", short),
        ("all", x.distance.notna()),
    ]
    r = x.D_rank.between(4, 7)
    top = x.market_rank.le(5)
    m = r & top
    both = x.both_n.gt(0)
    k = x.keep.ge(0.2)
    w = x.reach_win.ge(0.15)
    exp = (one & x.c_maiden.eq(1) & x.c_n_one.ge(1)) | (~one & x.held_n.ge(1))
    choices = [
        m & both,
        m & both & k,
        m & k & w,
        m & k & w & x.pass3.ge(0.5),
        m & k & x.rapid.ge(0.3),
        m & k & x.held_n.ge(2),
        m & x.keep.ge(0.15) & exp,
        x.D_rank.between(3, 8) & top & both & k,
        r & x.market_rank.le(7) & k & (x.turn_total * x.low >= 1),
        m & x.keep.ge(0.15) & w & x.step.ge(0.20),
    ]
    order = {
        k: x.sort_values([k, "horse_number"], ascending=[False, True]).index
        for k in ["front_paths", "turn_path"]
    }
    flags = {}
    meta = []
    for i, (scope, part) in enumerate(parts):
        for j, cond in enumerate(choices, 1):
            name = f"T{i * 10 + j:03d}"
            idx = order["front_paths" if j == 1 else "turn_path"]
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
    facts = pd.read_parquet(OUT / "facts.parquet")
    x = x.merge(facts, on=KEY, how="left", validate="1:1")
    assert np.allclose(x.y_known4, x.s4, equal_nan=True)
    positions = pd.read_parquet(
        folder("sustain") / "panel.parquet",
        columns=KEY + ["space3", "gap_reduction", "move", "slowing"],
    )
    x = x.merge(positions, on=KEY, how="left", validate="1:1")
    x["kept_hit"] = x.y_keep.eq(1) & x.win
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
            second=u.s4.eq(2),
            second_hits=u.second_hit,
            second_paid=u.paid * u.second_hit,
            expected_led=u.onlead,
            expected_lead_hits=u.lead_path,
            expected_second=u.second,
            expected_second_hits=u.second_path,
            expected_wins=u.turn_total,
            kept=u.y_keep.eq(1),
            kept_hits=u.kept_hit,
            kept_paid=u.kept_hit * u.paid,
            pred_kept=u.keep,
            pred_kept_hits=u.turn_path,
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
                HERE / "settle.py",
                OUT / "audit.parquet",
                PREV / "result.json",
            ]
        },
    )
    (HERE / "result.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
