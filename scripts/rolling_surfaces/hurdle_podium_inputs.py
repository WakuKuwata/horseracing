"""Freeze the promotion/intermediate-IDM intersection, including historical OOF offsets."""

from datetime import timedelta

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_promotion_audit as previous

m, b, c, n = previous.m, previous.b, previous.c, previous.n
t = b.t
OUT = m.OUT.with_name("rolling-hurdle-podium-v1")
REF = ["anchor_" + k for k in n.EVENTS]
BASE = m.inp.BASE
PROMO = ["margin_last", "speed_recent", "field_idm_gap", "step_idm", "middle"]
LATE = [
    "first_fade",
    "first_unknown",
    "kick_last",
    "front",
    "margin_last",
    "speed_recent",
]
STEP = ["step_idm", "best_step", "step_form", "step_proven", "field_idm_gap"]
CORE = ["second_gap", "kick_last", "speed_recent", "tied", "promoted", "middle"]
DESIGNS = {
    "promo_bias": ["promo", []],
    "promo_form": ["promo", PROMO],
    "late_promo": ["promo", LATE],
    "late_middle": ["mid", LATE + ["promoted"]],
    "opponents": ["promo", STEP],
    "joint": ["promo", PROMO + ["first_fade", "first_unknown", "best_step"]],
    "middle": ["mid", CORE[:-1]],
    "small": ["target", ["margin_last", "speed_recent", "step_idm"]],
    "pool": ["pool", CORE],
}
PLAN = dict(
    parent=c.file_sha(previous.__file__),
    source=c.file_sha(m.__file__),
    lock="intersection",
    replay="2015 upstream only; 2016+ refit ties_second on earlier fifth; reproduce intersection. Jan/July 2018-26 D-8 inclusive, trailing 3y, D-7 histories.",
    designs=DESIGNS,
    apply="Only newly promoted after two starts and ranked 4..7 by minimum rank; intercept redistribution to other starters. Small fields top2 equals paid place.",
    shift=[0.25, 0.5, 0.75, 1.0],
    methods=["proportional", "near"],
    hypotheses=[
        "Recover 25/50/75/100% or historical least-squares share of fifth-to-intersection second decrease as third only. Debit third mass from rivals.",
        "Promoted runners: train third on finish or place, top2 fixed.",
        "Late fade: model P(second) and P(third) separately using first race fade and recent finish, compare third-only.",
        "Learn P(paid third | second or paid third) from opponent changes to control transfer. Also evaluate third-only.",
        "Independently train top2 and place using race-constrained binary log loss and Brier. Also freeze top2 and use only place. Scale both shifts uniformly per race when needed.",
    ],
    gate="Against intersection: win exactly fixed; strictly improve place, market and improve top2 or hold exactly for place-only. Against reconstructed incumbent: all four better. Check 2018, 2019-21, 2022-23, 2024+ separately. Fixed win already fails in 2018 vs incumbent. Report recent year, 2022-25, through 2026H1, subgroup calibration. Reused dates. Research only.",
)


def active(z):
    two = z.jump_starts.eq(2).to_numpy()
    mid = two & z.middle.eq(1).to_numpy()
    promo = two & z.promoted.eq(1).to_numpy()
    return dict(target=mid & promo, mid=mid, promo=promo, pool=mid | promo)


def folds(z, first=2018):
    stamps = z.race_date.map(t.h.study.prior._anchor)
    for day in sorted(stamps.unique()):
        if day.year < first:
            continue
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        train = z[z.race_date.between(start, end)].reset_index(drop=True)
        test = z[stamps.eq(day)]
        assert train.race_date.max() <= end < test.race_date.min()
        yield str(day), start, end, train, test


def replay(train, test):
    sizes, _, _ = b.m.structure(train, "all")
    x, sel, spec = m.design(train, "ties")
    use = np.repeat(np.logical_or.reduceat(sel, sizes.cumsum() - sizes), sizes)
    fit = m.head(train[use]).fit(
        x[use], train.loc[use, ["win", "top2"]].to_numpy(float), "second"
    )

    def project(feed):
        lock = feed[m.inp.PRIOR].to_numpy(float)
        x, _, _ = m.design(feed, "ties", spec)
        solver = m.head(feed)
        sizes, _, _ = b.m.structure(feed, "all")
        delta = solver.project(x @ fit["beta"])[0] - solver.extra
        ties = lock.copy()
        ties[:, 1:] += m.restrict(delta, feed, sizes)[:, None]
        return previous.narrow(feed, lock, ties)["intersection"]

    p = project(test)
    np.testing.assert_array_equal(p, project(test.assign(**t.h.PROBE)))
    return p, dict(**fit, scaler=spec)


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    report = c.sealed(c.read(m.OUT / "report.json"), "report_sha")
    inputs = c.sealed(c.read(m.OUT / "inputs.json"), "input_sha")
    audit = c.sealed(c.read(m.OUT / "audit.json"), "audit_sha")
    scores = c.sealed(c.read(m.OUT / "scores.json"), "evaluation_sha")
    assert (
        audit["code"] == PLAN["parent"]
        and audit["evaluation"] == scores["evaluation_sha"]
    )
    assert (
        scores["report"] == report["report_sha"]
        and report["inputs"] == inputs["input_sha"]
    )
    assert (
        report["odds_invariant"]
        and report["code"] == PLAN["source"]
        and inputs["sha"] == c.file_sha(m.OUT / "panel.parquet")
    )
    assert audit["files"]["intersection"] == c.file_sha(m.OUT / "intersection.parquet")
    z = pd.read_parquet(m.OUT / "panel.parquet")
    z[REF] = z[m.inp.PRIOR].to_numpy()
    pars = {}
    for day, start, end, learn, test in folds(z, 2016):
        p, fit = replay(learn, test[m.FEED].reset_index(drop=True))
        z.loc[test.index, REF] = p
        pars[day] = dict(start=start, cutoff=end, fit=fit)
    saved = pd.read_parquet(m.OUT / "intersection.parquet")
    scope = z.race_date.ge("2018")
    pd.testing.assert_frame_equal(
        z.loc[scope, n.K + n.EVENTS + BASE].reset_index(drop=True),
        saved[n.K + n.EVENTS + BASE],
        check_exact=True,
    )
    np.testing.assert_array_equal(z.loc[scope, REF], saved[b.NEW])
    source = c.sealed(c.read(b.OUT / "inputs.json"), "input_sha")
    assert source["sha"] == c.file_sha(b.OUT / "panel.parquet")
    lag = pd.read_parquet(
        b.OUT / "panel.parquet",
        columns=n.K + ["kick_change", "best_shift", "change_best"],
    )
    pd.testing.assert_frame_equal(z[n.K], lag[n.K])
    first = z.kick_last - lag.kick_change
    z["first_fade"] = (-first).clip(lower=0)
    z["first_unknown"] = first.isna().astype(float)
    z["front"] = z.kick_last.eq(0).astype(float)
    z["best_step"] = lag.best_shift - 0.5 * lag.change_best
    z["drop"] = (z.lock_top2 - z.anchor_top2).clip(lower=0)
    z["tied"] = z.tied.astype(float)
    z.to_parquet(OUT / "panel.parquet", index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                sha=c.file_sha(OUT / "panel.parquet"),
                source=source["input_sha"],
                parent=audit["audit_sha"],
                plan=PLAN,
                folds=pars,
            ),
            "input_sha",
        ),
    )
    print("matched", len(saved), "eligible", int((scope & active(z)["target"]).sum()))


if __name__ == "__main__":
    run()
