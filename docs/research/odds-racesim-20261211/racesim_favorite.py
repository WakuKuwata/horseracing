"""Post-hoc favorite sensitivity and single-ticket union, without outcome-based sorting."""

from pathlib import Path

import numpy as np
import pandas as pd
import racesim_run as sim
from racesim_fit import KEY, OUT, SEED, check, s, store
from racesim_score import ci, load, periods, stats


def main():
    check(OUT / "capacity.json")
    z, m = load()
    a = z[z.strict & z.fav & z.recent_pos.le(0.4)].copy()
    contest = (
        pd.concat([pd.read_parquet(q) for q in sorted(OUT.glob("contest*.parquet"))])
        .set_index("race_id")
        .contest.to_dict()
    )
    sizes = {f["year"]: f["size"] for f in s.eh.read(OUT / "fit.json")["folds"]}
    x = pd.read_parquet(OUT / "bids.parquet").merge(
        z[KEY + ["fav", "dtop"]], on=KEY, validate="1:1"
    )
    x = x[x.race_id.isin(a.race_id)]
    prob = [a.loss]
    for rep in range(1, 4):
        sim.SEED = SEED + rep * 10000019
        vals = {}
        for key, g in x.groupby("race_id", sort=False):
            yr = int(g.year.iloc[0])
            b = sim.simulate(g, contest[key], sizes[yr].get(str(len(g)), {}))
            vals[key] = b.loc[g.fav, "loss"].iloc[0]
        prob.append(a.race_id.map(vals))
        print(rep, flush=True)
    a["alt"] = pd.concat(prob, axis=1).mean(axis=1)
    a["votes"] = pd.concat(prob, axis=1).lt(0.30).sum(axis=1)
    a.to_csv(OUT / "favorite_ledger.csv", index=False)
    rows = []
    mask = pd.read_parquet(OUT / "replicas.parquet")
    pooled = z[mask.pool8]
    first = z[m.selected]
    assert mask[KEY].equals(z[KEY])
    sets = {}
    for k in [0.20, 0.25, 0.275, 0.30, 0.325, 0.35, 0.40, 0.45, 1.0]:
        for var in ["alt", "loss"]:
            sets[f"{var}_{k}"] = a[a[var].lt(k)]
    for k, b in enumerate(prob):
        sets[f"rep{k}"] = a[b.lt(0.30)]
    sets["votes"] = a[a.votes.eq(4)]
    sets["prior"] = a[a.prior_risk.lt(0.15)]
    for tag, left, right in [
        ("both", sets["loss_0.3"], first),
        ("combined", sets["alt_0.3"], pooled),
        ("old", sets["alt_0.3"], z[m.original]),
    ]:
        sets[tag + "_same"] = left[left.race_id.isin(right.race_id)]
        sets[tag + "_extra"] = left[~left.race_id.isin(right.race_id)]
        sets[tag + "_outsider_first"] = pd.concat([right, sets[tag + "_extra"]])
        sets[tag + "_favorite_first"] = pd.concat(
            [left, right[~right.race_id.isin(left.race_id)]]
        )
        if tag == "combined":
            picked = sets[tag + "_outsider_first"]
            ledger = pd.read_csv(
                OUT / "disagree-ja.csv", dtype={"レースID": str, "馬ID": str}
            )
            active = set(zip(picked.race_id, picked.horse_number))
            ledger["候補種別"] = np.where(
                ledger.市場首位.eq(ledger.馬番), "人気馬", "相手"
            )
            ledger["人気馬再計算"] = (
                ledger.レースID.map(a.set_index("race_id").alt) * 100
            )
            v = ledger[[k in active for k in zip(ledger.レースID, ledger.馬番)]]
            assert len(v) == len(picked) and v.レースID.is_unique
            v.sort_values(["開催日", "レースID"]).to_csv(
                OUT / "union-ja.csv", index=False, encoding="utf-8-sig"
            )
    for name, g in sets.items():
        assert g.race_id.is_unique
        for src, b in g.groupby("source"):
            for per, v in periods(b):
                if not len(v):
                    continue
                ids = v.race_id
                d = z[z.race_id.isin(ids) & z.dtop].set_index("race_id").loc[ids]
                diff = v.paid - d.paid.to_numpy()
                lo, hi = ci(v, diff) if per == "all" else (None, None)
                rows.append(
                    dict(
                        source=src,
                        period=per,
                        rule=name,
                        D=d.paid.mean(),
                        dlo=lo,
                        dhi=hi,
                        **stats(v, per in ["all", "early", "later"]),
                    )
                )
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sensitivity.csv", index=False)
    print(
        r.query("source=='JRDB' and period=='all'")[
            ["rule", "n", "hits", "roi", "net", "zero", "lo", "hi"]
        ]
        .round(2)
        .to_string(index=False)
    )
    store(
        "sensitivity",
        [
            Path(__file__),
            OUT / "capacity.json",
            OUT / "sensitivity.csv",
            OUT / "union-ja.csv",
            OUT / "favorite_ledger.csv",
        ],
    )


if __name__ == "__main__":
    main()
