"""Compare pre-race decisions with both predictions on the identical races."""

from pathlib import Path

import numpy as np
import pandas as pd
import prepare_trust as p
import score_cross as sc

OUT = p.OUT
ev = sc.ev


def decisions(z, r, score, plan):
    def first(flag):
        return (
            z[flag]
            .sort_values(["d_rank", "horse_number"])
            .drop_duplicates("race_id")
            .set_index("race_id")
            .horse_number.reindex(r.index)
        )

    model = r.model_horse_number
    market = r.market_horse_number
    answers = {}

    def add(key, m, q):
        assert not (m.notna() & q.notna()).any()
        answers[key] = pd.DataFrame(
            dict(
                side=np.select(
                    [m.notna(), q.notna()], ["model", "market"], default="skip"
                ),
                horse=m.fillna(q),
            ),
            index=r.index,
        )

    q = first(z.fav5)
    for name, flag in [("focus", z.changed), ("wide", z.prior233)]:
        m = first(flag).where(q.isna())
        add(name, m, q)
        add(
            name + "_log",
            m.where(score.full_log.gt(0.02)),
            q.where(score.full_log.lt(-0.02)),
        )
        add(
            name + "_hit",
            m.where(score.full_hit.gt(0.05)),
            q.where(score.full_hit.lt(-0.05)),
        )
    for key, threshold in [
        (k, 0.05 if k.endswith("hit") else 0.02) for k in score.columns
    ] + [("full_hit", 0), ("full_hit", 0.10)]:
        name = key if threshold not in (0, 0.10) else "hit" + str(int(threshold * 100))
        add(
            name,
            model.where(r.duel & score[key].gt(threshold)),
            market.where(r.duel & score[key].lt(-threshold)),
        )
    for name in ["model", "market"]:
        add(
            name + "_only",
            model.where(r.duel & (name == "model")),
            market.where(r.duel & (name == "market")),
        )
    rule = p.rules(r)
    f = [
        rule[k] if k else pd.Series(False, index=r.index)
        for k in plan["selection"]["picks"].values()
    ]
    eligible = r.duel & ~r.prior_race
    add(
        "new",
        model.where(eligible & f[0] & ~f[1]),
        market.where(eligible & f[1] & ~f[0]),
    )
    return answers


def accuracy(r, z, y, score):
    w = z[y.win].set_index("race_id").reindex(r.index)
    v = r.join(score)
    v["pm"] = w["mean"]
    v["pq"] = w.market
    v["delta"] = np.log(v.pm / v.pq)
    v["model_hit"] = w.avg_rank.eq(1).astype(int)
    v["market_hit"] = w.market_rank.eq(1).astype(int)
    for name, rank in [("model", "avg_rank"), ("market", "market_rank")]:
        pick = z[rank].eq(1) & z.race_id.isin(r.index[r.duel])
        v[name + "_pay"] = y.loc[pick, "paid"].set_axis(z.loc[pick, "race_id"])
    return v


def interval(t, values, days, weight):
    if weight is None or t.empty:
        return [None, None]
    byday = values.groupby(t.race_date).agg(["size", "sum"]).reindex(days, fill_value=0)
    n, total = (weight @ byday.to_numpy(dtype=float)).T
    return ev.ci(ev.ratios(total, n)) or [None, None]


def summarize(t, days=None, weight=None):
    if not len(t):
        return dict(n=0)
    d = t[t.duel]
    lo, hi = interval(t, t.delta, days, weight)
    return dict(
        n=len(t),
        nll_model=-np.log(t.pm).mean(),
        nll_market=-np.log(t.pq).mean(),
        log_adv=t.delta.mean(),
        log_lo=lo,
        log_hi=hi,
        duels=len(d),
        model_wins=d.model_hit.sum(),
        market_wins=d.market_hit.sum(),
        neither=len(d) - d.model_hit.sum() - d.market_hit.sum(),
        model_roi=d.model_pay.mean(),
        market_roi=d.market_pay.mean(),
        hit_adv=100 * (d.model_hit - d.market_hit).mean(),
    )


def compare_duel(t, days, w):
    if t.empty:
        return {}
    assert t.duel.all()
    m = t.side.eq("model")
    pref = t.model_hit.where(m, t.market_hit)
    rev = t.market_hit.where(m, t.model_hit)
    pay = t.model_pay.where(m, t.market_pay)
    out = dict(
        chosen_hits=pref.sum(),
        opposite_hits=rev.sum(),
        opposite_roi=t.market_pay.where(m, t.model_pay).mean(),
    )
    for name in ["model", "market"]:
        for k, delta in [
            ("points", pay - t[name + "_pay"]),
            ("hits", 100 * (pref - t[name + "_hit"])),
        ]:
            lo, hi = interval(t, delta, days, w)
            key = name + "_" + k
            out.update({key: delta.mean(), key + "_lo": lo, key + "_hi": hi})
    return out


def periods(v):
    yield "all", v
    yield "early", v[v.year <= 2023]
    yield "later", v[v.year >= 2024]
    yield "forward", v[v.year >= 2023]
    yield from v.groupby(v.year.astype(str))


def export_decisions(v, tickets):
    choices = v[
        [
            "source",
            "race_date",
            "decision",
            "surface",
            "distance",
            "class_name",
            "field_size",
            "model",
            "market_shape",
            "order",
            "model_lead",
            "market_lead",
            "shape_votes",
            "mean_cv3",
            "D_race",
            "wide_side",
            "wide_horse",
            "full_hit",
            "full_hit_side",
            "full_hit_horse",
            "duel",
            "year",
        ]
    ].copy()
    choices["hit_action"] = np.select(
        [choices.year.lt(2023), ~choices.duel],
        ["学習用期間", "首位比較対象外"],
        default=choices.full_hit_side,
    )
    for k in ["wide_side", "hit_action"]:
        choices[k] = choices[k].replace(
            {"model": "モデル優先", "market": "市場優先", "skip": "見送り"}
        )
    choices["model_lead"] *= 100
    choices["market_lead"] *= 100
    choices["mean_cv3"] *= 100
    choices["full_hit"] *= 100
    choices["decision"] = pd.to_datetime(
        (choices.decision * 60).round().astype(int), unit="s"
    ).dt.strftime("%H:%M:%S")
    choices["order"] = choices.order.map(
        {
            "same": "同順",
            "reverse": "逆順",
            "only_first": "モデル1位のみ残る",
            "only_second": "モデル2位のみ残る",
            "neither": "両方外れる",
            "tie": "同率",
        }
    )
    chosen = tickets[
        ["horse_id", "d_rank", "avg_rank", "market_rank", "d_ev", "low", "win", "paid"]
    ]
    choices = choices.join(chosen, on=["race_id", "wide_horse"], validate="m:1")
    assert choices.wide_horse.notna().equals(choices.paid.notna())
    choices["net"] = choices.paid.fillna(100) - 100
    return (
        choices.reset_index()
        .rename(
            columns=dict(
                race_id="レースID",
                source="出典",
                race_date="日付",
                decision="判断時刻",
                surface="馬場区分",
                distance="距離m",
                class_name="クラス",
                field_size="頭数",
                model="モデル構造",
                market_shape="市場構造",
                order="上位の関係",
                model_lead="モデル上位差pt",
                market_lead="市場上位差pt",
                shape_votes="構造一致数",
                mean_cv3="上位3頭平均CV%",
                D_race="D購入あり",
                wide_side="条件判定",
                wide_horse="条件案の馬番",
                full_hit="学習した的中率差pt",
                hit_action="学習判定",
                full_hit_horse="学習案の馬番",
                horse_id="条件案の馬ID",
                d_rank="D順位",
                avg_rank="モデル順位",
                market_rank="人気",
                d_ev="D期待回収倍率",
                low="判断時単勝",
                win="条件案的中",
                paid="条件案払戻",
                net="条件案収支",
            )
        )
        .drop(columns=["year", "duel", "full_hit_side"])
    )


def main():
    plan = p.h.s.prev.read(OUT / "plan.json")
    assert all(p.h.c.a.sha(Path(f)) == sha for f, sha in plan["hashes"].items())
    z, y, r, target = p.data()
    assert p.choose(z, y, r) == plan["selection"]
    score = pd.read_csv(
        OUT / "predictions.csv", index_col="race_id", dtype={"race_id": str}
    )
    assert score.index.equals(r.index)
    check, _ = p.forecast(r, target)
    np.testing.assert_allclose(check, score, atol=1e-12, equal_nan=True)
    choices = decisions(z, r, score, plan)
    v = accuracy(r, z, y, score)
    assert np.allclose(v.delta, target["log"])
    tickets = pd.concat([z, y], axis=1)
    tickets = tickets.set_index(["race_id", "horse_number"], drop=False)
    for name, decision in choices.items():
        v[name + "_side"] = decision.side
        v[name + "_horse"] = decision.horse
    bets, tests, segments, learned, perday = [], [], [], [], []
    for source, panel in v.groupby("source"):
        for period, t in periods(panel):
            if t.empty:
                continue
            days = sorted(t.race_date.unique())
            main_period = period in ("all", "early", "later", "forward")
            weight = ev.weights(len(days)) if main_period else None
            ident = dict(source=source, period=period)
            base = tickets[tickets.race_id.isin(t.index)]
            for key in ("D", "prior233", "prior372", "changed", "fav5"):
                b = base[base[key]]
                tests.append(
                    dict(
                        **ident, policy=key, side="both", **sc.metrics(b, days, weight)
                    )
                )
            if main_period:
                for col in [
                    "all",
                    "model",
                    "market_shape",
                    "order",
                    "surface",
                    "band",
                    "class_name",
                    "size_band",
                    "venue_code",
                    "market_lead",
                    "model_lead",
                    "mean_cv3",
                    "shape_votes",
                    "pair_agree",
                ]:
                    if col == "all":
                        g = [("all", t)]
                    elif col in (
                        "market_lead",
                        "model_lead",
                        "mean_cv3",
                        "shape_votes",
                        "pair_agree",
                    ):
                        cut = (
                            0.06
                            if col == "mean_cv3"
                            else 5
                            if col in ("shape_votes", "pair_agree")
                            else 0.05
                        )
                        g = t.groupby(np.where(t[col].le(cut), "low", "high"))
                    else:
                        g = t.groupby(col, observed=True)
                    for key, t0 in g:
                        segments.append(
                            dict(
                                **ident,
                                axis=col,
                                group=key,
                                **summarize(t0, days, weight),
                            )
                        )
                for key in score.columns:
                    for cut in [0.02] if key.endswith("log") else [0.05]:
                        use = t[t[key].notna()]
                        for side, grp in [
                            ("model", use[use[key] > cut]),
                            ("market", use[use[key] < -cut]),
                            ("skip", use[use[key].abs() <= cut]),
                        ]:
                            learned.append(
                                dict(
                                    **ident,
                                    score=key,
                                    side=side,
                                    **summarize(grp, days, weight),
                                )
                            )
            for key, decision in choices.items():
                use = t.join(decision)
                selected = use[use.side.ne("skip")]
                if (
                    key
                    in ("focus", "wide", "full_hit", "full_log", "wide_log", "wide_hit")
                    and main_period
                ):
                    for col in [
                        "surface",
                        "band",
                        "class_name",
                        "size_band",
                        "order",
                        "model",
                        "shape_votes",
                        "mean_cv3",
                    ]:
                        by = use[col]
                        if col == "shape_votes":
                            by = np.where(by.ge(6), "high", "low")
                        elif col == "mean_cv3":
                            by = np.where(by.gt(0.06), "high", "low")
                        for label, tmp in use.groupby(by, observed=True):
                            sub = tmp[tmp.side.ne("skip")]
                            u = tickets.loc[list(zip(sub.index, sub.horse))]
                            bets.append(
                                dict(
                                    **ident,
                                    policy=key,
                                    axis=col,
                                    group=label,
                                    total=len(tmp),
                                    n_model=sub.side.eq("model").sum(),
                                    n_market=sub.side.eq("market").sum(),
                                    **sc.metrics(u),
                                )
                            )
                for side, sub in [
                    ("both", selected),
                    ("model", selected[selected.side.eq("model")]),
                    ("market", selected[selected.side.eq("market")]),
                ]:
                    u = tickets.loc[list(zip(sub.index, sub.horse))]
                    assert len(u) == len(sub) and not u.D.any() and u.race_id.is_unique
                    result = sc.metrics(u, days, weight)
                    if len(u):
                        result.update(
                            outside372=(~u.prior372).sum(),
                            net_outside372=(u.loc[~u.prior372, "paid"] - 100).sum(),
                        )
                    test = dict(
                        **ident,
                        policy=key,
                        side=side,
                        total=len(t),
                        skipped=len(t) - len(selected),
                        **result,
                        **{
                            "acc_" + k: a
                            for k, a in summarize(sub, days, weight).items()
                        },
                    )
                    if key in [
                        *score.columns,
                        "hit0",
                        "hit10",
                        "model_only",
                        "market_only",
                        "new",
                    ]:
                        test.update(compare_duel(sub, days, weight))
                    tests.append(test)
                    if side == "both" and key in (
                        "focus",
                        "wide",
                        "full_hit",
                        "wide_log",
                        "wide_hit",
                    ):
                        combined = pd.concat([base[base.D], u])
                        assert not combined.index.duplicated().any()
                        tests.append(
                            dict(
                                **ident,
                                policy="D+" + key,
                                side=side,
                                **sc.metrics(combined, days, weight),
                            )
                        )
                        if period == "all":
                            f = (
                                u.groupby("race_date")
                                .agg(
                                    n=("win", "size"),
                                    wins=("win", "sum"),
                                    paid=("paid", "sum"),
                                )
                                .reindex(days, fill_value=0)
                            )
                            perday.append(
                                f.assign(
                                    net=f.paid - 100 * f.n, policy=key, source=source
                                ).reset_index()
                            )
    tests = pd.DataFrame(tests)
    counts = tests.query("period=='all' & source=='JRDB' & side=='both'").set_index(
        "policy"
    )
    for k, n, hits, net in [
        ("D", 151, 20, 18460),
        ("prior372", 372, 89, 9700),
        ("fav5", 139, 60, 1420),
        ("changed", 32, 8, 3340),
        ("model_only", 967, 177, -31830),
        ("market_only", 967, 265, -10980),
    ]:
        assert (counts.loc[k, "n"], counts.loc[k, "hits"]) == (n, hits)
        assert counts.loc[k, "net"] == net
    for name, frame in dict(
        scores=tests,
        context=bets,
        accuracy=segments,
        learned=learned,
        daily=pd.concat(perday),
        races=v.reset_index(),
        decisions=export_decisions(v, tickets),
        tickets=tickets.reset_index(drop=True),
    ).items():
        pd.DataFrame(frame).to_csv(
            OUT / (name + ".csv"),
            index=False,
            encoding="utf-8-sig",
            float_format="%.9f",
        )
    p.h.s.prev.write(
        OUT / "manifest.json",
        {
            str(f): p.h.c.a.sha(f)
            for f in [
                Path(__file__),
                Path(sc.__file__),
                Path(sc.ev.__file__),
                Path(sc.a.evaluate45.__file__),
                OUT / "plan.json",
                *OUT.glob("*.csv"),
            ]
        },
    )


if __name__ == "__main__":
    main()
