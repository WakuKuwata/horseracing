"""Repeat the already selected rule with independent race seeds. No rule reselection."""

from pathlib import Path

import numpy as np
import pandas as pd
import racesim_run as sim
from racesim_fit import KEY, OUT, SEED, check, s, store
from racesim_rules import panel, pick


def choose(z):
    a = (
        z.basis
        & ~z.fav
        & z.role_runs.gt(0)
        & z.d_ev.between(0.5, 1)
        & z.prior_risk.ge(0.15)
        & z.prior_delta.ge(0.005)
    )
    m = (
        a
        & z.fav_loss.ge(0.15)
        & z.transfer.gt(0)
        & z.n_bad.ge(100)
        & z.n_normal.ge(100)
    )
    return z.index.isin(pick(z, m, "if_bad"))


def main():
    check(OUT / "selection.json")
    assert (
        s.eh.read(OUT / "selection.json")["chosen"]["selected"]
        == "any.fair.loss.prior.if_bad"
    )
    z = panel()
    m = pd.read_parquet(OUT / "flags.parquet")
    assert np.array_equal(choose(z), m.selected)
    ids = z[m.original].race_id
    x = pd.read_parquet(OUT / "bids.parquet").merge(
        z[KEY + ["fav", "dtop"]], on=KEY, validate="1:1"
    )
    assert x[KEY].equals(z[KEY])
    x = x[x.race_id.isin(ids)]
    folds = s.eh.read(OUT / "fit.json")["folds"]
    sizes = {f["year"]: f["size"] for f in folds}
    contest = (
        pd.concat([pd.read_parquet(q) for q in sorted(OUT.glob("contest*.parquet"))])
        .set_index("race_id")
        .contest.to_dict()
    )
    fields = ["joint_bad", "joint_normal", "n_bad", "n_normal"]
    sums = z.loc[x.index, fields].copy()
    picks = z[KEY].copy()
    picks["seed0"] = m.selected
    for rep in range(1, 8):
        sim.SEED = SEED + rep * 10000019
        frames = []
        for key, g in x.groupby("race_id", sort=False):
            yr = int(g.year.iloc[0])
            frames.append(
                sim.simulate(g, contest[key], sizes[yr].get(str(len(g)), {}))[fields]
            )
        b = pd.concat(frames)
        assert b.index.equals(sums.index)
        sums += b
        for label, q in [
            ("seed" + str(rep), b),
            ("pool" + str(rep + 1), sums / (rep + 1)),
        ]:
            u = z.loc[q.index].copy()
            for col in fields:
                u[col] = q[col]
            u["fav_loss"] = u.joint_bad.groupby(u.race_id).transform("sum")
            u["if_bad"] = u.joint_bad / u.fav_loss
            u["transfer"] = u.if_bad - u.joint_normal / u.joint_normal.groupby(
                u.race_id
            ).transform("sum")
            picks[label] = False
            picks.loc[u.index, label] = choose(u)
        print(rep, flush=True)
    picks.to_parquet(OUT / "replicas.parquet", index=False)
    u[KEY + ["fav_loss", "transfer", "if_bad", "n_bad", "n_normal"]].to_parquet(
        OUT / "pooled.parquet", index=False
    )
    store(
        "repeat",
        [
            Path(__file__),
            OUT / "selection.json",
            OUT / "replicas.parquet",
            OUT / "pooled.parquet",
        ],
    )


if __name__ == "__main__":
    main()
