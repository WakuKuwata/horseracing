"""Monte Carlo draws of simultaneous positions, contention and late cost."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from racesim_fit import KEY, OUT, PREV, SEED, check, cuts, role_of, s, store

N = 4096


@lru_cache(None)
def slots(n):
    a, b = cuts(n)
    ends = np.array([1, 3, int(a), int(b), n])
    start = np.r_[0, ends[:-1]]
    trios = list(combinations(range(n), 3))
    lookup = np.zeros((n, n, n), int)
    lookup[tuple(np.array(trios).T)] = np.arange(len(trios))
    return start, ends - start, role_of(np.arange(1, n + 1), n), lookup


def simulate(g, contest, dist):
    n = len(g)
    rng = np.random.default_rng(SEED + int(g.race_id.iloc[0]))
    start, width, bins, lookup = slots(n)
    t = np.arange(n)
    fav = g.fav.to_numpy().argmax()
    d = g.dtop.to_numpy().argmax()

    def table(k, j=5):
        return g[[k + str(i) for i in range(j)]].to_numpy(float).T

    # The requested position is a continuous priority inside a sampled role.
    prob = table("want")
    u = rng.random((N, n))
    bid = np.zeros_like(u, dtype=np.int8)
    for c in prob.cumsum(0)[:-1]:
        bid += u >= c
    desire = start[bid] + width[bid] * rng.random((N, n))
    order = desire.argsort(axis=1)
    rank = order.argsort(axis=1)
    assert np.all(rank.sum(1) == n * (n - 1) // 2)
    area = bins[rank]
    trio = np.sort(order[:, :3], axis=1)
    p = contest[lookup[tuple(trio.T)]]
    conflict = rng.random(N) < p
    # Contenders drawn without replacement. Size distribution learned per year and field.
    mass = np.array([dist.get(str(i), 0) for i in range(3, n + 1)], float)
    if mass.sum() == 0:
        mass[0] = 1
    k = rng.choice(np.arange(3, n + 1), N, p=mass / mass.sum()) * conflict
    pm = table("member")[area, t].clip(1e-5, 1 - 1e-5)
    priority = np.log(pm / (1 - pm)) + rng.gumbel(size=pm.shape)
    involved = (-priority).argsort(axis=1).argsort(axis=1) < k[:, None]
    assert np.array_equal(involved.sum(1), k)
    mode = conflict[:, None].astype(int) + involved
    ix = area + 5 * mode
    fatigue = table("fade", 15)
    w = np.vstack((table("win0_", 15), table("win1_", 15)))
    draw = rng.random((N, n))

    def state(j):
        cost = fatigue[j, t]
        late = draw < cost
        weights = w[j + 15 * late, t]
        shares = weights / weights.sum(1, keepdims=True)
        return cost, late, shares

    f0, _, free = state(bid)
    f1, _, held = state(area)
    f2, late, win = state(ix)
    assert np.allclose(win.sum(1), 1)
    recent = g.recent_pos.to_numpy(float)
    front = rank < 3
    drop = (recent <= 0.40) & ~front & (rank / (n - 1) - recent >= 0.18)
    burn = late & involved
    fail = drop | burn
    head = (bid <= 1).sum(1)
    out = dict(
        crowded=(head > 3).mean(),
        requests=head.mean(),
        contest=p.mean(),
        shared_front=(front[:, fav] & front[:, d]).mean(),
        both_want=((bid[:, fav] <= 1) & (bid[:, d] <= 1)).mean(),
        fight_both=(involved[:, fav] & involved[:, d]).mean(),
    )
    for tag, b in dict(
        wish=desire + 0.5,
        place=rank + 1,
        front=front,
        displaced=(bid <= 1) & ~front,
        awarded=(bid >= 2) & front,
        drop=drop,
        duel=involved,
        burn=burn,
        fatigue=f2,
        slot_cost=f1 - f0,
        fight_cost=f2 - f1,
        free=free,
        held=held,
        sim=win,
        slot_gain=held - free,
        fight_gain=win - held,
        change=win - free,
        loss=fail * (1 - win),
        forced=drop * (1 - win),
        spent=burn * (1 - win),
    ).items():
        out[tag] = b.mean(0)
    for i in range(5):
        out["area" + str(i)] = (area == i).mean(0)
    for tag, cond in dict(
        back=drop[:, fav],
        cost=burn[:, fav],
        bad=fail[:, fav],
        normal=~fail[:, fav],
        squeezed=(bid[:, fav] <= 1) & ~front[:, fav],
    ).items():
        q = (win * cond[:, None]).mean(0)
        q[fav] = 0
        out["joint_" + tag] = q
        out["if_" + tag] = q / q.sum() if q.sum() > 0 else np.full(n, np.nan)
        out["n_" + tag] = cond.sum()
    out["transfer"] = out["if_bad"] - out["if_normal"]
    out["half_change"] = (win - free)[: N // 2].mean(0)
    out["half_sim"] = win[: N // 2].mean(0)
    out["ahead"] = (rank < rank[:, fav, None]).mean(0)
    return pd.DataFrame(out, index=g.index)


def main():
    check(OUT / "fit.json")
    folds = s.eh.read(OUT / "fit.json")["folds"]
    sizes = {f["year"]: f["size"] for f in folds}
    odds = pd.read_parquet(
        PREV / "replay.parquet",
        columns=KEY
        + "source low decision d_rank d_p d_ev market_rank market class_name mix clash drain front_chance".split(),
    )
    x = (
        pd.read_parquet(OUT / "bids.parquet")
        .merge(odds, on=KEY, validate="1:1")
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    contest = (
        pd.concat([pd.read_parquet(q) for q in sorted(OUT.glob("contest*.parquet"))])
        .set_index("race_id")
        .contest.to_dict()
    )
    x["fav"] = x.low.groupby(x.race_id).rank(method="first").eq(1)
    x["dtop"] = x.d_rank.eq(1)
    x["ties"] = x.market_rank.eq(1).groupby(x.race_id).transform("sum")
    x["different"] = ~(x.fav & x.dtop).groupby(x.race_id).transform("any")
    x["strict"] = x.different & x.ties.eq(1)
    assert x.groupby("race_id").decision.nunique().eq(1).all()
    assert x[x.strict].groupby("source").race_id.nunique().to_dict() == {
        "JRDB": 988,
        "JRA": 31,
    }
    rows = []
    for idx, (key, g) in enumerate(x.groupby("race_id", sort=False)):
        yr = int(g.year.iloc[0])
        rows.append(simulate(g, contest[key], sizes[yr].get(str(len(g)), {})))
        if idx % 500 == 0:
            print(idx, flush=True)
    a = pd.concat(rows)
    assert a.index.equals(x.index)
    z = pd.concat(
        [
            x[[k for k in x if not k.startswith(("member", "fade", "win0_", "win1_"))]],
            a,
        ],
        axis=1,
    )
    z["wish_front"] = z.want0 + z.want1
    for k in ["free", "held", "sim"]:
        assert np.allclose(z.groupby("race_id")[k].sum(), 1)
    assert np.allclose(z.groupby("race_id").front.sum(), 3)
    assert np.allclose(z.groupby("race_id").change.sum(), 0)
    for k in ["fav", "dtop"]:
        y = z[z[k]].set_index("race_id")
        for col in "horse_number role_runs recent_pos front wish_front displaced drop duel burn loss forced spent change slot_gain fight_gain fatigue sim d_p market low".split():
            if col in y:
                z[k + "_" + col] = z.race_id.map(y[col])
    assert np.allclose(
        z.groupby("race_id").joint_bad.sum(),
        z[z.fav].set_index("race_id").fav_loss.sort_index(),
    )
    z.to_parquet(OUT / "forecasts.parquet", index=False)
    print(
        z[z.fav & z.strict]
        .groupby("source")[["loss", "change", "fatigue", "duel", "crowded"]]
        .mean()
    )
    store(
        "simulation",
        [Path(__file__), OUT / "fit.json", OUT / "forecasts.parquet"],
        N=N,
        seed=SEED,
    )


if __name__ == "__main__":
    main()
