"""Matched comparisons, timing, class history and ticket diagnostics."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from one_history import OUT, check, s, save
from one_score import stats
from rider_score import ci
from scipy.optimize import linear_sum_assignment

rules = {
    "A": "r45.duel.moderate",
    "B": "r45.duel.turf",
    "C": "r45.relief.turf",
    "D": "r67.relief.long",
    "E": "r45.improve.turf",
}


def match(x):
    a = x[x.focus & x.source.eq("JRDB")]
    b = x[~x.skip & x.source.eq("JRDB") & x.history_ok & x.mid & x.d_rank.between(6, 7)]

    def diff(col, log=False):
        left = a[col].to_numpy()[:, None]
        right = b[col].to_numpy()[None, :]
        return np.abs(np.log(left / right) if log else left - right)

    cost = (
        diff("d_p") / 0.015
        + diff("low", True) / 0.25
        + diff("distance") / 200
        + diff("year") / 2
        + diff("age") / 2
        + 1e4 * (diff("track_code") + diff("d_rank"))
    )
    t = pd.DataFrame(cost, columns=b.race_id).T.groupby(level=0).min().T
    i, j = linear_sum_assignment(t)
    idx = [
        b.index[np.argmin(np.where(b.race_id.eq(t.columns[k]), cost[m], np.inf))]
        for m, k in zip(i, j)
    ]
    out = b.loc[idx]
    assert len(out) == 104 and out.race_id.is_unique
    assert np.array_equal(a[["d_rank", "track_code"]], out[["d_rank", "track_code"]])
    return pd.DataFrame(dict(subject=a.index, control=idx))


def masks(x, r):
    m = {name: r[k] for name, k in rules.items()}
    m["AB"] = m["A"] | m["B"]
    same = x.race_id.isin(x.loc[m["AB"], "race_id"])
    m["ABC"] = m["AB"] | (m["C"] & ~same)
    m["both"] = m["A"] & m["B"]
    m["extraB"] = m["B"] & ~m["A"]
    m["extraA"] = m["A"] & ~m["B"]
    m["extraC"] = m["C"] & ~same
    m["old104"] = x.focus
    m["old104first"] = pd.Series(
        x.index.isin(
            x[x.focus]
            .sort_values(["race_date", "race_id"])
            .drop_duplicates(["source", "horse_id"])
            .index
        ),
        index=x.index,
    )
    hits = match(x)
    m["matched"] = pd.Series(x.index.isin(hits.control), index=x.index)
    rank = ~x.excluded & x.history_ok & x.d_rank.between(6, 7)
    m["neither"] = pick(x, rank)
    m["pressure"] = pick(x, rank & x.pressure)
    m["price"] = m["neither"] & x.mid
    assert (m["pressure"] & x.mid).equals(x.focus)
    valid = ~x.skip & x.history_ok & x.d_rank.between(4, 5)
    basic = np.cbrt(x.base * x.stress * x.d_p)
    z = x.assign(basic_mix=basic)
    for name, flag in {"A": x.pressure, "B": x.pressure, "C": x.relief}.items():
        gate = (
            x.consensus_ev.between(0.8, 1, inclusive="left")
            if name == "A"
            else x.track_code.eq(1)
        )
        for alt in ["basic_mix", "stress", "d_p", "market", "full"]:
            m[name + "_" + alt] = pick(z, valid & flag, alt) & gate
        m[name + "_omit"] = pick(z, valid, "mix") & gate
    for lo, hi in [(0.7, 1), (0.9, 1), (0.8, 1.1), (1, 1.5)]:
        m[f"price{lo}_{hi}"] = pick(
            x, valid & x.pressure, "mix"
        ) & x.consensus_ev.between(lo, hi, inclusive="left")
    return m, hits


def slices(x):
    return dict(
        all=x.d_rank.gt(0),
        d6=x.d_rank.eq(6),
        d7=x.d_rank.eq(7),
        d4=x.d_rank.eq(4),
        d5=x.d_rank.eq(5),
        turf=x.track_code.eq(1),
        dirt=x.track_code.eq(2),
        short=x.distance.le(1400),
        long=x.distance.gt(1400),
        young=x.age.le(3),
        older=x.age.ge(4),
        maiden=x.broke,
        debut=x.debut_win.eq(1),
        unknown=x.win_day.isna(),
        small=x.broke & x.win_margin.lt(0.3),
        large=x.broke & x.win_margin.ge(0.3),
        win_front=x.broke & x.win_front.eq(1),
        win_other=x.broke & x.win_front.eq(0),
        win_kick=x.broke & x.win_kick.le(0.25),
        no_kick=x.broke & x.win_kick.gt(0.25),
        win_hard=x.broke & x.win_hard.eq(1),
        win_clean=x.broke & x.win_hard.eq(0),
        quick=x.broke & x.attempt.le(3),
        late=x.broke & x.attempt.gt(3),
        win_rivals=x.verified,
        win_no=x.broke & x.win_winners.eq(0) & x.win_observed.gt(0),
        win_few=x.broke & x.win_observed.eq(0),
        first=x.n_one.eq(0),
        few=x.n_one.between(1, 3),
        many=x.n_one.gt(3),
        direct=x.direct_up.eq(1),
        prior=x.n_one.gt(0),
        l_won=x.strong,
        l_failed=x.l_winners.eq(0) & x.l_observed.gt(0),
        no_result=x.l_observed.eq(0),
        any_win=x.solid,
        none=~x.solid,
        tough=x.l_top.ge(48),
        weak=x.l_top.lt(48),
        easier=x.weaker,
        stiffer=x.ease.le(0),
        relief=x.relief,
        bothhard=x.ease.le(0) & x.ease_mean.le(0),
        relative=x.ready,
        relative_down=x.relative_ease.le(0),
        hard=x.l_hard.eq(1),
        ordinary=x.l_hard.eq(0),
        prior_two=x.adv,
        duel=x.l_duel.eq(1),
        late_start=x.l_behind.eq(1),
        resist=x.l_resist.eq(1),
        kick=x.l_kick.le(0.25),
        hidden=x.l_credit.eq(1),
        not_hidden=x.clean,
        beaten=x.hidden,
        beats=x.l_beats.gt(0),
        close=x.l_gap.le(0.5),
        big=x.l_gap.gt(0.5),
        far=x.l_gap.gt(1),
        place=x.l_finish.le(3),
        lost=x.l_finish.ge(4),
        up=x.delta.gt(0),
        down=x.delta.le(0),
        both_up=x.rise_both,
        no_both=~x.rise_both,
        pressure=x.pressure,
        front=x.early.le(3),
        last_front=x.final_corner.le(3),
        late_back=x.late_start.eq(1),
        fight=x.duelled.eq(1),
        down_odds=x.low.gt(x.final),
        rest=x.low.le(x.final),
        not2025=x.year.ne(2025),
    )


def main():
    check(OUT / "result.json")
    x = pd.read_parquet(OUT / "settled.parquet")
    r = pd.read_parquet(OUT / "flags.parquet")
    m, hits = masks(x, r)
    metrics = []
    profile = []
    controls = []
    accuracy = []
    daily = []
    cols = "d_p market low stress base full delta age distance l_kick l_gap l_top ease ease_mean win_margin win_front win_winners l_winners n_one l_hard miss l_credit rise_both relief broke verified solid l_beats podium".split()
    for src in ["JRDB", "JRA"]:
        ok = x.source.eq(src)
        for name, mask in m.items():
            g = x[mask & ok]
            assert g.race_id.is_unique
            if name not in ["old104", "old104first", "neither", "pressure", "price"]:
                assert not g.skip.any()
            for per, v in periods(g, name in [*rules, "AB", "ABC", "old104"]):
                if len(v):
                    metrics.append(
                        dict(rule=name, source=src, period=per, **stats(v, True))
                    )
            if name not in [
                *rules,
                "AB",
                "ABC",
                "matched",
                "old104",
                "price",
                "pressure",
            ] or not len(g):
                continue
            for day, v in g.groupby("race_date"):
                daily.append(
                    dict(
                        rule=name,
                        source=src,
                        day=day,
                        n=len(v),
                        hits=v.win.sum(),
                        net=v.paid.sum() - 100 * len(v),
                    )
                )
            for label, flag in slices(g).items():
                v = g[flag]
                if len(v):
                    profile.append(
                        dict(
                            rule=name,
                            source=src,
                            category=label,
                            n=len(v),
                            hits=v.win.sum(),
                            top3=v.placed.sum(),
                            roi=v.paid.mean(),
                            net=v.paid.sum() - 100 * len(v),
                            **{c + "_avg": v[c].mean() for c in cols},
                        )
                    )
            if name in ["matched", "price", "pressure"]:
                continue
            for per, v in periods(g):
                if not len(v):
                    continue
                field = x[x.race_id.isin(v.race_id)]
                band = (
                    field.d_rank.between(6, 7)
                    if name in ["old104", "D"]
                    else field.d_rank.between(4, 5)
                )
                for score in [
                    "d_p",
                    "market",
                    "prior",
                    "stress",
                    "sim",
                    "base",
                    "full",
                    "mix",
                ]:
                    b = (
                        field[pick(field, band, score)]
                        .set_index("race_id")
                        .loc[v.race_id]
                    )
                    assert np.array_equal(b.decision, v.decision)
                    diff = v.paid - b.paid.to_numpy()
                    lo, hi = ci(v, diff)
                    controls.append(
                        dict(
                            rule=name,
                            source=src,
                            period=per,
                            ref=score,
                            n=len(v),
                            same=(v.horse_id == b.horse_id.to_numpy()).sum(),
                            hits=b.win.sum(),
                            roi=b.paid.mean(),
                            diff=diff.mean(),
                            lo=lo,
                            hi=hi,
                        )
                    )
        for group, mark in dict(
            all=ok,
            unused=ok & ~x.skip,
            unused47=ok & ~x.skip & x.d_rank.between(4, 7),
            old=ok & x.focus,
        ).items():
            for per, v in periods(x[mark]):
                if not len(v):
                    continue
                for col in [
                    *s.eh.read(OUT / "fit.json")["specs"],
                    "market",
                    "d_p",
                    "adaptive",
                ]:
                    loss = (v[col] - v.win.astype(float)) ** 2
                    gain = loss - (v.full - v.win.astype(float)) ** 2
                    lo, hi = ci(v, gain)
                    accuracy.append(
                        dict(
                            scope=group,
                            period=per,
                            source=src,
                            model=col,
                            n=len(v),
                            brier=loss.mean(),
                            gain=gain.mean(),
                            lo=lo,
                            hi=hi,
                            expected=v[col].sum(),
                            hits=v.win.sum(),
                            logloss=-np.log(v.loc[v.win, col]).mean(),
                        )
                    )
    files = []
    for k, rows in dict(
        scores=metrics,
        profile=profile,
        controls=controls,
        accuracy=accuracy,
        daily=daily,
        match=hits,
    ).items():
        dest = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(dest, index=False)
        files.append(dest)
    save("analysis", [Path(__file__), OUT / "result.json", *files])


if __name__ == "__main__":
    main()
