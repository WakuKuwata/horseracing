"""Matched scoring and decomposition of third-start place errors."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_sustain as model
from . import hurdle_replay_scores as s

OUT, c, n = model.OUT, model.c, model.n
KEYS = s.KEYS
MAJOR = ["all", *s.SCOPES, "2022-25", "latest_year", "2024-25", "through_h1"]


def periods(df):
    yield from s.periods(df)
    yield "2022-25", df[df.race_date.between("2022", "2026", inclusive="left")]
    yield "2018-21", df[df.race_date.lt("2022")]


def save(key, records):
    path = OUT / (key + ".csv")
    pd.DataFrame(records).to_csv(path, index=False)
    (s.DOCS / ("hurdle-sustain-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def diagnostic(z, card):
    q = z.join(
        card[
            [
                "op",
                "promoted",
                "idm",
                "jump_starts",
                "speed_recent",
                "speed_trend",
                "par_trend",
                "support",
                "both_fast",
            ]
        ]
    )
    q["rank_idm"] = q.groupby("race_id").idm.rank(method="min", ascending=False)
    q["loss"] = (q.new_place - q.place) ** 2 - (q.base_place - q.place) ** 2
    q["shift"] = q.new_place - q.base_place
    q["residual"] = 2 * (q.base_place - q.place) * q["shift"]
    q["squared"] = q["shift"] ** 2
    np.testing.assert_allclose(q.loss, q.residual + q.squared, atol=1e-12, rtol=0)
    maiden = q.op.eq(0)
    promo = q.promoted.eq(1)
    high = q.rank_idm.le(3)
    middle = q.rank_idm.between(4, 7)
    low = maiden & ~high
    up = q["shift"].gt(1e-12)
    latest = q.speed_recent.gt(0)
    double = q.speed_trend.gt(0) & q.par_trend.gt(0)
    both = q.both_fast.eq(1)
    complete = q.support.eq(2)
    masks = dict(
        maiden_top3=maiden & high,
        maiden_others=low,
        promotion=promo,
        rivals_maiden=~maiden & maiden.groupby(q.race_id).transform("any"),
        rivals_promotion=~promo & promo.groupby(q.race_id).transform("any"),
        middle_up=(maiden | promo) & middle & up,
        middle_maiden_up=maiden & middle & up,
        middle_promotion_up=promo & middle & up,
        low_up_fast_confirmed=low & up & latest & double,
        low_up_fast_unconfirmed=low & up & latest & ~double,
        low_up_fast_missing=low & up & latest & ~complete,
        low_up_fast_unconfirmed_complete=low & up & latest & ~double & complete,
        both_fast_mid=(maiden | promo) & middle & both,
        both_fast_high=(maiden | promo) & high & both,
        low_fast=low & latest,
        low_fast_double=low & latest & double,
        low_fast_other=low & latest & ~double,
    )
    for period, a in periods(q):
        if period not in MAJOR + ["2018-21"] and not period.isnumeric():
            continue
        for name, mask in masks.items():
            part = a[mask.loc[a.index]]
            yield dict(
                period=period,
                group=name,
                rows=len(part),
                races=part.race_id.nunique(),
                actual=part.place.sum(),
                base=part.base_place.sum(),
                new=part.new_place.sum(),
                brier=part.loss.mean(),
                contribution=part.loss.sum() / len(a),
                cross=part.residual.sum() / len(a),
                square=part.squared.sum() / len(a),
            )


def auxiliary(aux, card):
    a = aux.merge(
        card[n.K + ["speed_trend", "par_trend", "idm", "rank_idm", "both_fast"]],
        on=n.K,
        how="left",
        validate="one_to_one",
    )
    assert a.rank_idm.notna().all()
    for period, q in periods(a):
        if period not in MAJOR + ["2018-21"] and not period.isnumeric():
            continue
        for group, part in [
            ("all", q),
            ("lower", q[q.rank_idm.gt(3)]),
            ("both_fast", q[q.both_fast.eq(1)]),
            ("one_fast", q[q.both_fast.eq(0)]),
        ]:
            if len(part) == 0:
                continue
            b = (part.next_fast - part.prior) ** 2
            err = (part.next_fast - part.estimate) ** 2
            yield dict(
                period=period,
                group=group,
                rows=len(part),
                actual=part.next_fast.mean(),
                predicted=part.estimate.mean(),
                prior=part.prior.mean(),
                brier=err.mean(),
                prior_brier=b.mean(),
                delta=(err - b).mean(),
                higher=part.loc[part.estimate.ge(part.prior), "next_fast"].mean(),
                lower=part.loc[part.estimate.lt(part.prior), "next_fast"].mean(),
            )


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof["odds_invariant"]
    assert proof["plan"] == model.PLAN == c.read(OUT / "plan.json")
    assert proof["prior"] == c.file_sha(model.r.OUT / "report.json")
    assert all(
        c.file_sha(OUT / (key + ".parquet")) == sha
        for key, sha in proof["files"].items()
    )
    _, prices, frozen = s.load()
    fixed = pd.read_parquet(OUT / "fixed.parquet")
    card = model.panel().query("race_date>='2018'").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        card[n.K + n.EVENTS], fixed[n.K + n.EVENTS], check_dtype=False, check_exact=True
    )
    card["rank_idm"] = card.groupby("race_id").idm.rank(ascending=False, method="min")
    files = {
        "causes": save("causes", diagnostic(fixed, card)),
        "auxiliary": save(
            "auxiliary", auxiliary(pd.read_parquet(OUT / "continuation.parquet"), card)
        ),
    }
    data, groups = [], []
    for name in proof["files"]:
        if name == "continuation":
            continue
        z = pd.read_parquet(OUT / (name + ".parquet"))
        common = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
        pd.testing.assert_frame_equal(z[common], fixed[common], check_exact=True)
        x, y = s.rs.cohorts_for(z, prices, frozen, True)
        for period, a in periods(z):
            g = y[y.race_id.isin(a.race_id)]
            row = dict(model=name, period=period, **s.measures(a, g))
            if period in MAJOR:
                info = s.rs.score.summary(x.loc[a.index], g, ["corrected"])
                for k in KEYS:
                    if k == "market_pp":
                        stat = info["market"]["corrected"]
                        ci = np.array(stat["absolute_error_macro_paired_day_95"]) * 100
                        delta = stat["absolute_error_macro_delta"] * 100
                        baseline = stat["control"] * 100
                        for label in ["model_higher", "model_lower"]:
                            for key, vals in stat["groups"][label]["heads"].items():
                                groups.append(
                                    dict(
                                        model=name,
                                        period=period,
                                        group=label,
                                        metric=key,
                                        rows=g.market_group.eq(label).sum(),
                                        actual=vals["actual"],
                                        base=vals["control"],
                                        candidate=vals["candidate"],
                                        delta_pp=vals[
                                            "absolute_calibration_error_delta"
                                        ]
                                        * 100,
                                    )
                                )
                    else:
                        stat = info["proper"]["corrected"][k]
                        ci = stat["paired_day_95"]
                        delta = stat["candidate_minus_control"]
                        baseline = stat["control"]
                    np.testing.assert_allclose(delta, row[k], atol=1e-12, rtol=0)
                    row[k + "_base"] = baseline
                    row[k + "_new"] = baseline + delta
                    row[k + "_low"], row[k + "_high"] = ci
            data.append(row)
            if period == "2022-25":
                print(name, [round(row[k], 8) for k in KEYS], flush=True)
    d = pd.DataFrame(data)
    ref = d.query("model=='fixed'").set_index("period")
    previous = pd.read_csv(model.r.OUT / "controls.csv")
    prev = previous.query("model=='near_maiden_scaled_op'").set_index("period")
    np.testing.assert_allclose(
        ref.loc[prev.index, KEYS], prev[KEYS], rtol=0, atol=1e-12
    )
    for key in KEYS:
        d["vs_fixed_" + key] = d[key] - d.period.map(ref[key])
    d["better"] = d[KEYS].lt(-1e-12).all(axis=1)
    v = d.pivot(index="model", columns="period", values="better")[MAJOR]
    v["eligible"] = v[list(s.SCOPES)].all(axis=1)
    v = v.join(d[d.period.eq("2022-25")].set_index("model")[KEYS])
    files.update(
        {
            key: save(key, table)
            for key, table in dict(
                decisions=v.reset_index(), metrics=d, market=groups
            ).items()
        }
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                files=files,
                training=proof["report_sha"],
                code=c.file_sha(__file__),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
