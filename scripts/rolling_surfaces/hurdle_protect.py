"""Refit hurdle IDM while keeping incumbent win probabilities through rank three."""

from unittest.mock import patch
import numpy as np
from . import hurdle_win as w

c = w.c
OUT = w.OUT.with_name("rolling-hurdle-protect-v1")
METHODS = ("protected", "win_only", "conditional", "retention_only")
PLAN = dict(
    main="protected: same 4-class semiannual IDM refit as shallow_idm. Carry over top2 and paid place, fix incumbent win for first jump, 3+ starts and all runners tied for third or better by field IDM. Reallocate only the remaining eligible current win mass within each race, capped by top2.",
    comparisons="win_only: retain all incumbent top2/place. conditional: restrict winner fitting to the new pool and use shallow top2/place. retention_only: shallow top2/place with every win held.",
    period="2024-01-01..2026-11-01. Refit each January/July over prior 3 years through D-8. No same-day quotes. Reuse prior sealed vintage upstream forecasts.",
    decision="Require lower winner NLL, top2 and place Brier and average absolute calibration error in the two fixed production market groups, pooled and by year vs v7 production. Compare main vs previous shallow_idm on identical races. Previously inspected dates. No activation.",
)


def eligible(rows):
    assert rows.idm.notna().all()
    rank = rows.groupby("race_id", sort=False).idm.rank(ascending=False, method="min")
    return rows.jump_starts.between(1, 2) & rank.gt(3)


def direct(rows, base):
    allowed = eligible(rows)
    count = allowed.groupby(rows.race_id).transform("sum")
    won = (allowed & rows.win).groupby(rows.race_id).transform("any")
    mask = allowed & count.ge(2) & won
    ids = rows.race_id[mask]
    sizes = ids.groupby(ids, sort=False).size().to_numpy()
    np.testing.assert_array_equal(ids, np.repeat(ids.unique(), sizes))
    head = w.hi.Head(base[mask, 0], sizes, 1, "winner")
    beta = head.fit(
        w.design(rows)[mask], rows.win[mask].to_numpy(float), w.early.v2.IDM_PENALTY
    )
    return dict(beta=beta.tolist(), races=len(sizes), runners=int(mask.sum()))


def update(rows, base, previous, theta):
    allowed = eligible(rows).to_numpy(bool)
    result = {}
    for name in METHODS:
        p = base.copy() if name == "win_only" else previous.copy()
        p[:, 0] = base[:, 0]
        weights = (
            base[:, 0] * np.exp(w.design(rows) @ theta)
            if name == "conditional"
            else previous[:, 0]
        )
        for idx in rows.groupby("race_id", sort=False).indices.values():
            ix = idx[allowed[idx]]
            if len(ix) >= 2 and name != "retention_only":
                p[ix, 0] = w.allocate(weights[ix], p[ix, 1], base[ix, 0].sum())
            assert w.early.v2._valid_forecast(p[idx])
        np.testing.assert_array_equal(p[~allowed, 0], base[~allowed, 0])
        old = rows.jump_starts.ge(3)
        np.testing.assert_array_equal(p[old], base[old])
        result[name] = p
    return result


def run():
    # Keep the previous vintage checks, six actual IDM refits and odds mutation tests.
    with patch.multiple(
        w, OUT=OUT, PLAN=PLAN, METHODS=METHODS, update=update, direct=direct
    ):
        w.run()
    doc = c.sealed(c.read(OUT / "report.json"), "report_sha")
    old = c.sealed(c.read(w.OUT / "report.json"), "report_sha")
    assert old["inputs"] == doc["inputs"] and doc["odds_invariant"]
    assert len(doc["folds"]) == 6
    for anchor, info in doc["folds"].items():
        np.testing.assert_array_equal(info["beta"], old["folds"][anchor]["beta"])
    paths = [w.__file__, w.hold.__file__, __file__]
    c.write(
        OUT / "binding.json",
        c.seal(
            dict(
                programs={str(p): c.file_sha(p) for p in paths},
                training=c.file_sha(OUT / "report.json"),
                prior=c.file_sha(w.OUT / "report.json"),
            ),
            "binding_sha",
        ),
    )


if __name__ == "__main__":
    run()
