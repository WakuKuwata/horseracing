"""Evaluate changes to complete fields and attribute transfer errors."""

import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from . import hurdle_field as m
from . import hurdle_gate_scores as gs

OUT, n, c, inp, sc, prev = m.OUT, m.n, m.c, m.inp, gs.sc, gs.prev


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (sc.s.DOCS / ("hurdle-field-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def masks(z, before):
    within = m.active(z) & z.op.eq(0).to_numpy()
    two = z.jump_starts.eq(2).to_numpy()
    peers = within & ~two
    rank = (
        pd.Series(before[:, 0])
        .groupby(z.race_id)
        .rank(method="min", ascending=False)
        .to_numpy()
    )
    groups = dict(
        field=within,
        target=within & two,
        peers=peers,
        top=peers & (rank <= 3),
        middle=peers & (rank >= 4) & (rank <= 7),
        tail=peers & (rank >= 8),
    )
    for k in [0, 1, 3, 4]:
        groups["experience_" + str(k)] = (
            peers & z.jump_starts.clip(upper=4).eq(k).to_numpy()
        )
    return groups


def attribution(y, old, new, marks):
    losses = (new - y) ** 2 - (old - y) ** 2
    losses[:, 0] = np.log(old[:, 0] / new[:, 0]) * y[:, 0]
    losses /= [y[:, 0].sum(), len(y), len(y)]
    shifts = new - old
    market = np.zeros_like(losses)
    for group in sc.market_scores.GROUPS:
        sel = marks == group
        lower = (old[sel] - y[sel]).mean(0)
        upper = (new[sel] - y[sel]).mean(0)
        # Use the exact secant slope of abs, including a possible sign change.
        slope = np.divide(
            abs(upper) - abs(lower),
            upper - lower,
            out=np.zeros_like(upper),
            where=upper != lower,
        )
        market[sel] = 100 * shifts[sel] * slope / (6 * sel.sum())
    effect = np.column_stack([losses, market.sum(1)])
    scores = prev.score(np.stack([old, new]), y, marks)
    np.testing.assert_allclose(effect.sum(0), scores[1] - scores[0], rtol=0, atol=1e-11)
    return effect, market


def breakdown(z, groups, probs, marks, comparisons):
    for period, a in [*sc.periods(z), *prev.without_first_half(z)]:
        if period not in [*prev.PERIODS, "2024_except_2026H1", "2022_except_2026H1"]:
            continue
        ix = a.index.to_numpy()
        y = a[n.EVENTS].to_numpy(float)
        mark = marks[ix]
        selected = {k: mask[ix] for k, mask in groups.items()}
        for name in ["target", "peers", "middle"]:
            for side in sc.market_scores.GROUPS:
                selected[name + "_" + side] = selected[name] & (mark == side)
        for name in comparisons:
            if name == "diagnosis":
                old = probs["previous"][ix]
                new = np.where(selected["field"][:, None], probs["locked"][ix], old)
            else:
                old, new = probs["locked"][ix], probs[name][ix]
            effect, market = attribution(y, old, new, mark)
            for key, mask in selected.items():
                row = dict(
                    model=name,
                    period=period,
                    group=key,
                    rows=mask.sum(),
                    races=a.race_id[mask].nunique(),
                    market_pp=effect[mask, 3].sum(),
                )
                for i, k in enumerate(n.EVENTS):
                    hits = mask & (y[:, i] > 0)
                    down = new[:, i] < old[:, i] - 1e-12
                    row.update(
                        {
                            k: effect[mask, i].sum(),
                            "market_" + k: market[mask, i].sum(),
                            "hits_" + k: hits.sum(),
                            "hits_down_" + k: (hits & down).sum(),
                            "down_" + k: (mask & down).sum(),
                            "shift_" + k: (new[mask, i] - old[mask, i]).sum(),
                            "hit_contribution_" + k: effect[hits, i].sum(),
                        }
                    )
                yield row


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(m.__file__) and proof["joint"] == c.file_sha(
        m.joint.__file__
    )
    assert (
        proof["plan"] == m.PLAN == c.read(OUT / "plan.json") and proof["odds_invariant"]
    )
    assert proof["sha"] == c.file_sha(OUT / "predictions.npz")
    parent = c.sealed(c.read(m.gate.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == m.PLAN["parent"]
    root, prices, frozen = prev.load()
    assert root["report_sha"] == m.gate.sh.PLAN["parent"]
    z = sc.panel()
    ref = pd.read_parquet(sc.podium.OUT / "anchor.parquet")
    pd.testing.assert_frame_equal(
        ref[n.K + n.EVENTS + inp.BASE], z[n.K + n.EVENTS + inp.BASE]
    )
    with np.load(OUT / "predictions.npz") as data:
        probs = {
            "incumbent": z[inp.BASE].to_numpy(float),
            "locked": data["locked"],
            "previous": data["previous"],
        }
        probs.update({k: data[k] for k in sorted(data.files) if k not in probs})
    ref[sc.b.NEW] = probs["locked"]
    _, market = sc.s.rs.cohorts_for(ref, prices, frozen, True)
    marks = (
        z[n.K]
        .merge(
            market[n.K + ["market_group"]], on=n.K, how="left", validate="one_to_one"
        )
        .market_group.fillna("absent")
        .to_numpy()
    )
    d, focus, detail = gs.prior.evaluate(z, probs, marks)
    d = d.drop(columns=["matched"] + ["matched_" + k for k in prev.KEYS])
    old = pd.read_csv(m.gate.OUT / "metrics.csv")
    for key, target in [("locked", m.PLAN["lock"]), ("previous", m.PLAN["previous"])]:
        expected = old[old.model.eq(target)].set_index("period")
        np.testing.assert_allclose(
            d[d.model.eq(key)].set_index("period").loc[expected.index, prev.KEYS],
            expected[prev.KEYS],
            atol=1e-12,
            rtol=0,
        )
    decisions = sc.summary(d)
    names = list(probs)
    allpred = np.stack(list(probs.values()))
    groups = masks(z, probs["previous"])
    for k, sub in groups.items():
        assert sub.any()
        for period, a in sc.periods(z):
            if period not in prev.PERIODS:
                continue
            ix = a.index[sub[a.index]].to_numpy()
            if len(ix):
                focus.extend(
                    sc.prev.subset(
                        names,
                        period,
                        k,
                        allpred[:, ix],
                        z.loc[ix, n.EVENTS].to_numpy(float),
                        marks[ix],
                    )
                )
    files = {
        k: save(k, v)
        for k, v in dict(
            metrics=d,
            decisions=decisions,
            focus=focus,
            market=detail,
            classes=list(gs.by_class(z, probs, marks)),
        ).items()
    }
    print(
        decisions.groupby("method")[
            [
                "base_blocks",
                "locked_prob_blocks",
                "locked_blocks",
                "locked_all",
                "locked_main",
                "locked_2022-25",
                "locked_latest_year",
                "eligible",
            ]
        ]
        .sum()
        .to_string(),
        flush=True,
    )
    candidates = decisions.iloc[2:]
    check = candidates[
        candidates.locked_all
        | candidates.locked_main
        | candidates["locked_2022-25"]
        | candidates.locked_since_2022
        | candidates.eligible
    ].model.tolist()
    check = sorted(
        set(
            check
            + [
                "joint_all_core_shared_12_10",
                "joint_active_full_multi_48_25",
                "paired_active_full_multi_25",
                "common_core_100",
                "separate_full_100",
            ]
        )
    )
    diag = pd.DataFrame(breakdown(z, groups, probs, marks, ["diagnosis", *check]))
    source = (
        pd.read_csv(m.gate.OUT / "isolation.csv")
        .query("model=='maiden_gate'")
        .set_index("period")
    )
    attribution = diag.query("model=='diagnosis' and group=='field'").set_index(
        "period"
    )
    np.testing.assert_allclose(
        attribution[prev.KEYS],
        source.loc[attribution.index, ["delta_" + k for k in prev.KEYS]],
        rtol=0,
        atol=1e-11,
    )
    files["effects"] = save("effects", diag)
    files["sensitivity"] = save(
        "sensitivity",
        prev.sensitivity(
            check, probs, ref, prices, frozen, d.set_index(["model", "period"])
        ),
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(code=c.file_sha(__file__), files=files, report=proof["report_sha"]),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
