"""Compare sealed gate policies with the weak penalty, prior split and incumbent."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_gate as m
from . import hurdle_shrink_scores as prior

OUT, c, n, inp, sc, prev = m.OUT, m.c, m.n, m.inp, prior.sc, prior.prev


def save(key, data):
    path = OUT / (key + ".csv")
    pd.DataFrame(data).to_csv(path, index=False)
    (sc.s.DOCS / ("hurdle-gate-" + key + ".csv")).write_bytes(path.read_bytes())
    return c.file_sha(path)


def by_class(z, probs, marks):
    names = list(probs)
    p = np.stack(list(probs.values()))
    for period, a in [*sc.periods(z), *prev.without_first_half(z)]:
        for op, label in enumerate(["maiden", "open"]):
            sub = a[a.op.eq(op)]
            ix = sub.index.to_numpy()
            y = sub[n.EVENTS].to_numpy(float)
            losses = prev.score(p[:, ix], y, marks[ix])
            for j, name in enumerate(names[1:], 1):
                row = dict(
                    model=name,
                    period=period,
                    group=label,
                    races=sub.race_id.nunique(),
                    rows=len(sub),
                    two=sub.jump_starts.eq(2).sum(),
                    market_races=sub.race_id[marks[ix] != "absent"].nunique(),
                )
                for i, key in enumerate(prev.KEYS):
                    row[key] = losses[j, i] - losses[1, i]
                yield row


def choices(proof):
    for day, fold in proof["folds"].items():
        if "extra" not in fold:
            continue
        for k, config in fold["config"].items():
            for group, (key, alpha) in config.items():
                cls = "maiden" if group == "maiden" else "open"
                fits = fold["fits"][cls]
                common = m.beta(fits[m.FIX])
                local = m.beta(fits[key])
                yield dict(
                    day=day,
                    cutoff=fold["cutoff"],
                    last_oof=fold["last_oof"],
                    model=k,
                    group=group,
                    key=key,
                    alpha=alpha,
                    common=common,
                    local=local,
                    effective=common + alpha * (local - common),
                )


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(m.__file__) and proof["odds_invariant"]
    assert proof["plan"] == m.POLICY == c.read(OUT / "plan.json")
    assert (
        proof["sha"] == c.file_sha(OUT / "predictions.npz")
        and proof["history"] == c.file_sha(OUT / "history.parquet")
        and proof["evidence"] == c.file_sha(OUT / "evidence.csv")
    )
    parent = c.sealed(c.read(m.sh.OUT / "report.json"), "report_sha")
    assert parent["report_sha"] == m.POLICY["parent"]
    root, prices, frozen = prev.load()
    assert root["report_sha"] == parent["plan"]["parent"]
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
    d, focus, detail = prior.evaluate(z, probs, marks)
    d = d.drop(columns=["matched"] + ["matched_" + k for k in prev.KEYS])
    old = pd.read_csv(m.sh.OUT / "metrics.csv")
    for key, target in [
        ("locked", m.POLICY["lock"]),
        ("previous", m.POLICY["previous"]),
    ]:
        expected = old[old.model.eq(target)].set_index("period")
        np.testing.assert_allclose(
            d[d.model.eq(key)].set_index("period").loc[expected.index, prev.KEYS],
            expected[prev.KEYS],
            atol=1e-12,
            rtol=0,
        )
    decisions = sc.summary(d)
    # Flag coincident outputs to avoid counting identical policies as replication.
    seen = {}
    decisions["representative"] = [
        seen.setdefault(probs[key].tobytes(), key) for key in decisions.model
    ]
    files = {
        k: save(k, v)
        for k, v in dict(
            metrics=d,
            decisions=decisions,
            focus=focus,
            market=detail,
            choices=list(choices(proof)),
            classes=list(by_class(z, probs, marks)),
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
    check = (
        decisions.loc[~decisions.model.isin(["locked", "previous"]), "representative"]
        .unique()
        .tolist()
    )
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
