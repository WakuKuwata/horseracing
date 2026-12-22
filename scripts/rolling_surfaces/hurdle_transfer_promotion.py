"""Exploratory class split for horses promoted since their second jump."""

from datetime import date
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_transfer_scores as main

m = main.model
OUT, c, n, t, rs = main.OUT, main.c, main.n, main.t, main.rs


def predict(z, pop, fits):
    sizes, a, _ = m.m.structure(z, pop)
    raw = z[n.H].to_numpy(float)
    small = np.repeat(sizes < 8, sizes)
    base = raw.copy()
    base[small, 2] = base[small, 1]
    outputs = {}
    for name in ["class", "promoted"]:
        # Preserve the incumbent correction on experienced open-class entrants.
        select = (
            a if name == "class" else a & (z.op.eq(0) | z.promoted.eq(1)).to_numpy()
        )
        x = np.zeros((len(z), 4))
        for j, k in enumerate(["class0", "class1" if name == "class" else "promoted"]):
            fit = fits[k]
            x += m.m.design(z, select & z.op.eq(j).to_numpy(), fit) @ fit["beta"]
        trial = n.balance(raw, x, z.race_id)
        trial[small, 2] = trial[small, 1]
        trial = m.compatible(base, trial, sizes)
        if name == "promoted":
            outputs[name] = trial
        outputs[name + "_near"] = m.allocate(base, trial, sizes, select, "near")
    return outputs


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(m.__file__) and proof["inputs"] == c.file_sha(
        OUT / "inputs.json"
    )
    assert c.read(OUT / "inputs.json")["sha"] == c.file_sha(OUT / "panel.parquet")
    panel = pd.read_parquet(OUT / "panel.parquet")
    stamps = panel.race_date.map(t.h.study.prior._anchor)
    parts, params = {}, {}
    for day, fold in proof["folds"].items():
        if day < "2018":
            continue
        train = panel[panel.race_date.between(fold["start"], fold["cutoff"])]
        test = panel[stamps.eq(date.fromisoformat(day))].reset_index(drop=True)
        assert train.race_date.max() == fold["last"] < test.race_date.min()
        feed = test[
            ["race_id", "jump_starts", "idm", "op", "promoted", *n.H, *m.inp.BASE]
        ]
        for pop in m.inp.POP:
            active = m.m.prev.eligible(train, pop)
            fit = m.shared(train[active & train.promoted.eq(1)], m.inp.BASE)
            params[day + "_" + pop] = fit
            fits = dict(**fold[pop]["fits"], promoted=fit)
            probe = predict(feed.assign(**t.h.PROBE), pop, fits)
            for name, a in predict(feed, pop, fits).items():
                np.testing.assert_array_equal(a, probe[name])
                z = test[n.K + n.EVENTS].copy()
                z[["base_" + k for k in n.EVENTS]] = t.hv.paid(
                    test, test[n.H].to_numpy(float)
                )
                z[["new_" + k for k in n.EVENTS]] = a
                parts.setdefault(pop + "_" + name, []).append(z)
    files = {}
    for name, blocks in parts.items():
        path = OUT / (name + ".parquet")
        pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "promotion.json",
        c.seal(
            dict(
                parent=c.file_sha(OUT / "report.json"),
                fits=params,
                code=c.file_sha(__file__),
                files=files,
                odds_invariant=True,
            ),
            "promotion_sha",
        ),
    )
    paths = [
        t.OUT / "archive-market.parquet",
        main.prev.prior.market.OUT / "market.parquet",
    ]
    ev = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    assert ev["prices"] == [c.file_sha(path) for path in paths]
    prices = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    result = []
    for name, blocks in parts.items():
        rows = pd.concat(blocks, ignore_index=True)
        for scope, (start, end) in main.prev.prior.SCOPES.items():
            z = rows[rows.race_date.between(start, end, inclusive="left")].reset_index(
                drop=True
            )
            frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
            x, y = rs.cohorts_for(z, prices, frozen, True)
            for period, b in rs.slices(x):
                if period == "2022-23":
                    continue
                a = z.loc[b.index]
                market = y[y.race_id.isin(a.race_id)]
                changes = rs.vs.losses(a, "base_", "new_") + [rs.vs.group_loss(market)]
                result.append(
                    dict(
                        model=name,
                        scope=scope,
                        period=period,
                        races=a.race_id.nunique(),
                        market_races=market.race_id.nunique(),
                        **dict(zip(main.KEYS, changes, strict=True)),
                    )
                )
    result = pd.DataFrame(result)
    result.to_csv(main.DOCS / "hurdle-transfer-promotion.csv", index=False)
    print(result.query("period=='all' or period=='latest_year'").to_string(index=False))


if __name__ == "__main__":
    run()
