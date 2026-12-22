"""Same-time outcome replay; role observations never select tickets."""

from pathlib import Path

import numpy as np
import pandas as pd
import position_select as c
from position_panel import HORSES, OUT, check, f, s, write


def choices(z, tests):
    masks = {}
    for label, m in dict(core=z.d_rank.le(7), middle=z.mid, upper3=z.top).items():
        p = z.new & m & z.low.between(3, 20)
        for tag, x in dict(
            any=p,
            fit=p & z.fit,
            match=p & z.evidence,
            low=p & z.reserve,
            peak=p & z.optimal & z.reserve,
            experience=p & z.fit & z.breadth.ge(2),
            little=p & z.fit & z.breadth.lt(2),
            best=p & z.tested & z.optimal,
            better=p & z.adv.gt(0) & z.reserve,
        ).items():
            masks[label + "_" + tag] = c.pick(z, x)
    plan = s.eh.read(OUT / "selection.json")
    for k, key in plan["choices"].items():
        masks[k] = tests[key] if key else pd.Index([], dtype=int)
        if key:
            family, price, angle, condition = key.split(".")
            m = z.new & c.families(z)[family] & c.prices(z)[price]
            a = c.angles(z)[angle]
            b = c.conditions(z)[condition]
            assert set(masks[k]) == set(c.pick(z, m & a & b))
            for tag, mask in dict(price=m, angle=m & a, condition=m & b).items():
                masks[k + "_" + tag] = c.pick(z, mask)
    for v in ("", "_wide"):
        masks["union" + v] = c.pick(
            z, z.index.isin(masks["upper" + v].union(masks["mid" + v]))
        )
    for k, idx in list(masks.items()):
        assert z.loc[idx, "new"].all() and z.loc[idx, "race_id"].is_unique
        if k in [
            "upper",
            "mid",
            "first7",
            "all",
            "union",
            "core_fit",
            "first7_wide",
            "union_wide",
            "all_wide",
        ] and len(idx):
            eligible = z.new & z.race_id.isin(z.loc[idx, "race_id"])
            if k == "upper":
                eligible &= z.top
            elif k == "mid":
                eligible &= z.mid
            elif not k.startswith("all"):
                eligible &= z.d_rank.le(7)
            for var in ["market", "d_p", "direct", "mix", "value"]:
                masks[k + "_same_" + var] = c.pick(z, eligible, var)
    return masks


def periods(z):
    yield "all", z
    for k, m in dict(early=z.year.le(2023), later=z.year.ge(2024)).items():
        if m.any():
            yield k, z[m]
    for k, u in z.groupby("year"):
        yield str(k), u


def weights(days):
    n = len(days)
    return (
        np.random.default_rng(1211)
        .multinomial(n, np.full(n, 1 / n), 10000)
        .astype(float)
        if n >= 20
        else None
    )


def basic(a):
    n = len(a)
    net = int(a.paid.sum() - 100 * n)
    return dict(
        n=n,
        hits=int(a.win.sum()),
        roi=a.paid.mean(),
        net=net,
        stress=net - int(a.paid.max() if n else 0),
    )


def score(a, days, w):
    v = basic(a)
    if a.empty:
        return v
    daily = a.groupby("race_date").paid.agg(["sum", "size"])
    net = daily["sum"] - 100 * daily["size"]
    lo, hi = None, None
    if w is not None:
        d = daily.reindex(days, fill_value=0)
        cnt = w @ d["size"].values
        ok = cnt > 0
        if ok.mean() > 0.98:
            lo, hi = np.quantile((w @ d["sum"].values)[ok] / cnt[ok], [0.025, 0.975])
    return dict(
        **v,
        hit=a.win.mean(),
        days=len(daily),
        red=int(net.lt(0).sum()),
        without_day=v["net"] - int(net.max()),
        zero=100 + v["stress"] / len(a),
        lo=lo,
        hi=hi,
        quote=(a.win * a.low * 100 + 100 * a.refund).mean(),
        refunds=int(a.refund.sum()),
        D=a.d_p.mean(),
        model=a.mix.mean(),
        market=a.market.mean(),
        expected_slow=a.drain.mean(),
        slow=a.fade.mean(),
        role_matches=int(a.likely.eq(a.role).sum()),
        ideal=int(a.best.eq(a.role).sum()),
        supported=int(a.supported.eq(a.role).sum()),
        proven=int(a.evidence.sum()),
    )


def predictions(z):
    keys = "source race_date race_id decision class_name distance track_code horse_id horse_number frame d_rank low d_ev d_p market year short maiden role_runs previous eligible new rival_fast matched adjacent clash likely best supported breadth tested repeat near_peak adv wear_change coverage p_best p_likely p_supported drain optimal evidence benefit mix direct value front_chance".split()
    export = z[
        keys
        + [
            k + str(i)
            for k in ["pos", "win", "drain", "count", "victory"]
            for i in range(5)
        ]
    ].copy()
    export.to_csv(OUT / "pregame.csv.gz", index=False)


def load():
    check(OUT / "selection.json")
    z = c.panel()
    tests = c.grid(z)
    flags = choices(z, tests)
    predictions(z)
    truth = pd.read_parquet(HORSES, columns=f.key + ["paid", "win", "refund"])
    labels = pd.read_parquet(
        OUT / "panel.parquet",
        columns=f.key
        + [
            "role",
            "early",
            "final_corner",
            "fight",
            "won",
            "placed",
            "fade",
            "slow",
            "gap",
        ],
        filters=[("evaluate", "=", True)],
    )
    t = z.merge(truth, on=f.key, validate="1:1").merge(labels, on=f.key, validate="1:1")
    assert (t[f.key] == z[f.key]).all().all() and len(t) == 60205
    assert t.win.eq(t.won.eq(1)).all()
    return t, flags, tests


def main():
    t, flags, tests = load()
    rows, trials, daily = [], [], []
    for src, panel in t.groupby("source"):
        for period, u in periods(panel):
            ident = dict(source=src, period=period)
            days = sorted(u.race_date.unique())
            core = period in ("all", "early", "later")
            w = weights(days) if core else None
            if core:
                valid = t.index.isin(u.index)
                paid = t.paid.to_numpy()
                win = t.win.to_numpy(bool)
                for key, q in tests.items():
                    i = q[valid[q]]
                    net = int(paid[i].sum() - len(i) * 100)
                    trials.append(
                        dict(
                            **ident,
                            rule=key,
                            n=len(i),
                            hits=int(win[i].sum()),
                            roi=paid[i].mean() if len(i) else None,
                            net=net,
                            stress=net - int(paid[i].max(initial=0)),
                        )
                    )
            for k, i in flags.items():
                if not core and (
                    "_same_" in k or k.endswith(("_angle", "_price", "_condition"))
                ):
                    continue
                a = t.loc[i.intersection(u.index)]
                rows.append(dict(**ident, rule=k, **score(a, days, w)))
                if period == "all" and not a.empty:
                    d = a.groupby("race_date").paid.agg(["size", "sum"]).reset_index()
                    daily.append(
                        d.assign(source=src, rule=k, net=d["sum"] - d["size"] * 100)
                    )
    t.to_parquet(OUT / "replay.parquet", index=False)
    m = pd.DataFrame({k: t.index.isin(i) for k, i in flags.items()})
    index = t[f.key + ["source"]].join(m)
    files = [
        Path(__file__),
        OUT / "selection.json",
        OUT / "replay.parquet",
        OUT / "pregame.csv.gz",
    ]
    for name, data in dict(
        scores=pd.DataFrame(rows),
        grid=pd.DataFrame(trials),
        daily=pd.concat(daily),
        flags=index[m.any(axis=1)],
    ).items():
        path = OUT / (name + ".csv")
        data.to_csv(path, index=False, encoding="utf-8-sig")
        files.append(path)
    write("scored.json", files)


if __name__ == "__main__":
    main()
