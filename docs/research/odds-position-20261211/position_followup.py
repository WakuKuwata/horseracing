"""Retrospective stress tests. No use as holdout selection."""

from pathlib import Path

import pandas as pd
from position_analysis import stat
from position_panel import NAMES, OUT, check, f, write
from position_score import periods, score, weights
from position_select import pick


def load():
    check(OUT / "assessed.json")
    check(OUT / "speciality.json")
    t = pd.read_parquet(OUT / "replay.parquet").merge(
        pd.read_parquet(OUT / "speciality.parquet"), on=f.key, validate="1:1"
    )
    t["assessable"] = t.distinct.ge(2)
    t["aligned"] = t.assessable & t.likely.eq(t.speciality)
    t["chance"] = t.p_special.ge(0.30)
    t["uplift"] = t.assessable & t.weighted.gt(0)
    t["high_support"] = t.assessable & t.evidence_n.ge(2)
    t["forecast_fit"] = t.chance & t.reserve
    t["transition"] = t.previous.ne(t.likely)
    return t


def cases(t):
    discount = t.d_ev.between(0.5, 1)
    broad = t.low.between(3, 20)
    angles = dict(
        fast=t.top & discount & t.p_supported.ge(0.30) & t.front_like,
        shift=discount & t.adv.ge(0.002) & t.reserve,
        slowclose=discount & t.adv.ge(0.002) & t.reserve & t.pursuit,
        first7=t.d_rank.le(7)
        & t.d_ev.between(0.8, 1.5)
        & t.evidence
        & t.rival_fast.le(3),
    )
    for label, m in dict(
        upper=t.top, mid=t.mid, seven=t.d_rank.le(7), all=t.low.gt(0)
    ).items():
        for price, p in dict(common=broad, fair=discount).items():
            for name, b in dict(
                base=t.assessable,
                aligned=t.aligned,
                chance=t.chance,
                fit=t.forecast_fit,
                match=t.aligned & t.reserve,
                positive=t.uplift & t.reserve,
                support=t.high_support & t.forecast_fit,
            ).items():
                angles[label + "_" + price + "_" + name] = m & p & b
    masks = {}
    for k, b in angles.items():
        idx = pick(t, t.new & b)
        masks[k] = t.index.isin(idx)
        if k in ["fast", "shift", "first7", "seven_common_fit", "seven_fair_fit"]:
            for label, m in dict(prior=~t.unused & t.eligible, full=t.eligible).items():
                masks[k + "_" + label] = t.index.isin(pick(t, b & m))
            for label, m in dict(
                maiden=t.maiden,
                other=~t.maiden,
                short=t.short,
                long=~t.short,
                matched=t.aligned,
                good=t.forecast_fit,
                multi=t.assessable,
            ).items():
                masks[k + "_" + label] = masks[k] & m
            for key in ["d_p", "market", "value"]:
                masks[k + "_same_" + key] = t.index.isin(
                    pick(
                        t,
                        t.new
                        & t.race_id.isin(t.loc[idx, "race_id"])
                        & (
                            t.top
                            if k == "fast"
                            else t.d_rank.le(7)
                            if k.startswith("seven") or k == "first7"
                            else True
                        ),
                        key,
                    )
                )
            masks[k + "_once"] = t.index.isin(
                t.loc[idx]
                .sort_values("race_date")
                .drop_duplicates(["source", "horse_id"])
                .index
            )
            if k == "fast":
                for q in [0.25, 0.35, 0.40]:
                    masks["fast_" + str(q)] = t.index.isin(
                        pick(
                            t,
                            t.new
                            & t.top
                            & discount
                            & t.p_supported.ge(q)
                            & t.front_like,
                        )
                    )
                for name, b2 in dict(
                    nop=t.top & discount & t.front_like,
                    nolead=t.top & discount & t.p_supported.ge(0.3),
                    only=t.top & discount,
                ).items():
                    masks["fast_" + name] = t.index.isin(pick(t, t.new & b2))
    for key, flag in masks.items():
        assert t.loc[flag, "race_id"].is_unique
        if not key.endswith(("_prior", "_full")):
            assert t.loc[flag, "new"].all()
    return pd.DataFrame(masks, index=t.index)


def summarize(u):
    x = u[u.assessable]
    if x.empty:
        return
    for k, b in dict(
        all=x.role.ge(-1),
        matched=x.aligned,
        not_matched=~x.aligned,
        fit=x.forecast_fit,
        chance=x.chance,
        actual=x.speciality.eq(x.role),
        elsewhere=x.role.ne(x.speciality) & x.role.ge(0),
        high=x.high_support,
        reserved=x.reserve,
        low_wear=x.drain.lt(0.10),
        lift=x.uplift,
        others=~x.uplift,
    ).items():
        a = x[b]
        if len(a):
            yield dict(
                group=k,
                avg_resid=a.residual_now.mean(),
                match_now=a.speciality.eq(a.role).mean(),
                exp_match=a.p_special.mean(),
                **stat(a),
            )
    for k, x1 in x.groupby("speciality"):
        yield dict(
            group=NAMES[k],
            avg_resid=x1.residual_now.mean(),
            match_now=x1.speciality.eq(x1.role).mean(),
            exp_match=x1.p_special.mean(),
            **stat(x1),
        )


def main():
    t = load()
    flags = cases(t)
    t = t.merge(
        pd.read_parquet(OUT / "residual_truth.parquet"), on=f.key, validate="1:1"
    )
    t = pd.concat([t, flags.add_prefix("flag_")], axis=1)
    rows = []
    profiles = []
    pairs = []
    for source, x in t.groupby("source"):
        for period, u in periods(x):
            core = period in ["all", "early", "later"]
            ident = dict(source=source, period=period)
            days = sorted(u.race_date.unique())
            w = weights(days) if core else None
            if core:
                for pool, m in dict(
                    new=u.new, full=u.eligible, mid=u.new & u.mid
                ).items():
                    profiles.extend(
                        dict(**ident, pool=pool, **r) for r in summarize(u[m])
                    )
            for k in flags:
                if not core and k not in [
                    "fast",
                    "shift",
                    "seven_common_fit",
                    "seven_fair_fit",
                    "first7",
                ]:
                    continue
                a = u[u["flag_" + k]]
                row = score(a, days, w)
                rows.append(dict(**ident, rule=k, **row))
            if core:
                for k, a in dict(
                    all=u[u.new], fast=u[u.flag_fast], fit=u[u.flag_seven_common_fit]
                ).items():
                    for name, b in dict(
                        front=a.front_like,
                        back=~a.front_like,
                        matched=a.aligned,
                        matched_slow=a.aligned & ~a.reserve,
                        matched_fresh=a.aligned & a.reserve,
                        other_fresh=~a.aligned & a.assessable & a.reserve,
                        front_quiet=a.front_like & a.clash.lt(0.30),
                        front_fight=a.front_like & a.clash.ge(0.30),
                        back_quiet=~a.front_like & a.clash.lt(0.30),
                        back_fight=~a.front_like & a.clash.ge(0.3),
                    ).items():
                        if b.any():
                            pairs.append(
                                dict(**ident, pool=k, group=name, **stat(a[b]))
                            )
    paths = []
    for name, r in dict(posthoc=rows, individual=profiles, interactions=pairs).items():
        path = OUT / (name + ".csv")
        pd.DataFrame(r).to_csv(path, index=False)
        paths.append(path)
    a = t[f.key + ["source"]].join(flags)
    a[flags.any(axis=1)].to_csv(OUT / "post_flags.csv", index=False)
    write(
        "followup.json",
        [
            Path(__file__),
            OUT / "assessed.json",
            OUT / "speciality.json",
            OUT / "post_flags.csv",
            *paths,
        ],
    )


if __name__ == "__main__":
    main()
