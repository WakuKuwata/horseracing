"""Selection uses only JRDB through 2023. No changes to D or to the earlier 27."""

from pathlib import Path

import numpy as np
import pandas as pd
import train_resilience as tr

s, OUT = tr.s, tr.OUT
PLAN = [
    "Over 1400m, remove D and previous dirt 27 by horse first. Separately exclude all those races. Fresh removes prior372 races too.",
    "One ticket per race, highest eligible conditional mixture top-three estimate, D rank / horse number break ties.",
    "Primary hypotheses: own-role lift >= 1pp plus two role histories, all-scenario floor above base, or at least 1pp gain in mixture.",
    "Grid: pooled, turf, dirt. Freeze one per family with 20+ early tickets and 3+ wins, largest positive profit with largest return zeroed, then net and n. No late selection.",
    "2021-23 JRDB screen, 2024+ JRDB evaluation. Official separate. Previously explored time span.",
]


def load():
    assert all(
        s.eh.sha(Path(k)) == v
        for k, v in s.eh.read(OUT / "fits.json")["hashes"].items()
    )
    z, y = tr.sc.load()
    u = pd.read_parquet(OUT / "forecast.parquet")
    assert set(z).intersection(u) == set(tr.f.key), set(z).intersection(u) - set(
        tr.f.key
    )
    z = z.merge(u, on=tr.f.key, validate="1:1", how="left")
    assert z.prob_mix.notna().all()
    z["prior"] = z.D | z.old27
    z["prior_race"] = z.race_id.isin(z.loc[z.prior, "race_id"])
    z["novel"] = ~z.prior_race & ~z.race_id.isin(z.loc[z.prior372, "race_id"])
    z["increment"] = ~z.short & ~z.prior
    z["role_est"] = np.where(z.ahead, "lead", "chase")
    z["role_n"] = np.where(z.ahead, z.lead_n, z.chase_n)
    z["role_lift"] = np.where(z.ahead, z.lead - z.base_lead, z.chase - z.base_chase)
    z["gain"] = z.prob_mix - z.base_prob_mix
    z["preferred"] = np.array(tr.SCENES)[
        np.argmax(z[["prob_" + k for k in tr.SCENES]].to_numpy(), axis=1)
    ]
    z["predicted"] = np.array(tr.SCENES)[
        np.argmax(z[["p_" + k for k in tr.SCENES]].to_numpy(), axis=1)
    ]
    z["floor"] = z[["prob_" + k for k in tr.SCENES]].min(axis=1)
    z["spread"] = z[["prob_" + k for k in tr.SCENES]].max(axis=1) - z.floor
    z["tilt"] = z.prob_fast - z.prob_slow
    z["relative_pace"] = z.prob_mix - sum(
        z["prob_" + k] * z["null_" + k] for k in tr.SCENES
    )
    z["experienced"] = z.all_n.ge(3)
    j = z.source.eq("JRDB")
    assert [(j & m).sum() for m in (z.D, z.old27, z.increment & z.extension)] == [
        151,
        27,
        90,
    ]
    assert z.loc[j & z.increment & ~z.prior_race, "race_id"].nunique() == 2363
    return z, y


def families(z):
    b = z.increment
    d5 = z.d_rank.le(5)
    value = d5 & z.d_gap.ge(1) & z.d_ev.gt(1)
    return dict(
        remain=b & z.extension,
        value=b & value,
        fresh=b & z.novel & value,
        deep=b & z.novel & d5 & z.d_gap.ge(3) & z.d_ev.gt(1.2),
        joint=b & z.novel & d5 & z.market_rank.le(3) & z.low.ge(2),
        market=b & z.novel & z.market_rank.eq(1),
        broad=b & z.novel & d5 & z.d_ev.ge(0.8) & z.low.ge(3),
    )


def signals(z):
    role = z.role_n.ge(2) & z.role_lift.ge(0.01)
    robust = z.experienced & z.floor.ge(z.base_prob_mix)
    up = z.experienced & z.gain.ge(0.01)
    return dict(
        role=role,
        robust=robust,
        up=up,
        lead=role & z.ahead,
        chase=role & ~z.ahead,
        prior_close=role & ~z.ahead & z.deep_n.ge(2),
        long_run=up & z.same_n.ge(2),
        drive=up & z.chase_drive.gt(0),
        final3=up & z.strong_end_n.ge(1),
        stay=up & z.lead_n.ge(1) & z.lead_drive.ge(-0.1),
        stable=up & z.spread.le(0.04),
        push=up & z.gain.ge(0.03),
        align=up & z.preferred.eq(z.predicted),
        high=up & z.prob_mix.ge(0.4),
        both=role & up,
        scenario=z.experienced & z.relative_pace.ge(0.002),
        tolerant=z.fast_total_n.ge(2)
        & z.fast_total_rel.gt(0)
        & z.prob_fast.ge(z.base_prob_fast),
        quick=z.fast_total_n.ge(1) & z.tilt.ge(0.02) & z.p_fast.gt(z.p_slow),
        steady=z.slow_total_n.ge(1) & z.tilt.le(-0.02) & z.p_slow.gt(z.p_fast),
        lowrisk=robust & z.prob_mix.ge(0.4),
    )


def grid(z):
    flags = {}
    checks = signals(z)
    for name, pool in families(z).items():
        idx = (
            z[pool]
            .sort_values(
                ["prob_mix", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .index
        )
        for surf, m in [("all", ~z.short), ("turf", ~z.dirt), ("dirt", z.dirt)]:
            for k, b in {"baseline": ~z.short, **checks}.items():
                ix = idx[(m & b).loc[idx].to_numpy(dtype=bool)]
                use = z.loc[ix, "race_id"].drop_duplicates().index
                flags[".".join([name, surf, k])] = use
    return flags


def select(z, y, flags):
    early = z.source.eq("JRDB") & z.race_date.lt("2024")
    scores = {}
    for k, idx in flags.items():
        b = y.loc[idx[early.loc[idx]]]
        net = int(b.paid.sum() - 100 * len(b))
        scores[k] = dict(
            n=len(b),
            hits=int(b.win.sum()),
            net=net,
            stress=net - (int(b.paid.max()) if len(b) else 0),
        )
    winners = {}
    for name in families(z):
        valid = [
            k
            for k, v in scores.items()
            if k.startswith(name + ".")
            and not k.endswith("baseline")
            and v["n"] >= 20
            and v["hits"] >= 3
        ]
        best = max(
            valid,
            key=lambda k: tuple(scores[k][v] for v in ["stress", "net", "n"]),
            default=None,
        )
        winners[name] = dict(
            best=best, pick=best if best and scores[best]["stress"] > 0 else None
        )
    return dict(
        plan=PLAN,
        choices=winners,
        scores=scores,
        hashes={str(k): s.eh.sha(k) for k in [Path(__file__), OUT / "fits.json"]},
    )


if __name__ == "__main__":
    z, y = load()
    p = select(z, y, grid(z))
    assert not (OUT / "selection.json").exists()
    s.eh.write(OUT / "selection.json", p)
    for k, v in p["choices"].items():
        print(k, v, p["scores"].get(v["best"]))
