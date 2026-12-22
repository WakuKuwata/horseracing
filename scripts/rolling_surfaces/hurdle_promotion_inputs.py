"""Re-fit the locked fifth proposal and reproduce its out-of-fold probabilities."""

from datetime import timedelta
from threadpoolctl import threadpool_limits
import pandas as pd
import numpy as np
from . import hurdle_second as b

OUT = b.OUT.with_name("rolling-hurdle-promotion-v1")
c, n, t = b.c, b.n, b.t
LOCK = "fixed_second_split_pair"
PRIOR = ["lock_" + k for k in n.EVENTS]
BASE = ["base_" + k for k in n.EVENTS]
WIN = ["margin_last", "speed_recent", "kick_last"]
STEP = ["step_idm", "step_proven", "field_idm_gap", "margin_step", "speed_step"]
DESIGNS = {
    "promo_bias": (["promo"], []),
    "promo": (["promo"], ["field_idm_gap", "middle", "step_form"]),
    "ties_bias": (["unique", "tied"], []),
    "ties": (
        ["unique", "tied"],
        ["second_gap", "kick_last", "speed_recent", "promoted"],
    ),
    "quality": (["promo"], WIN + STEP),
    "quality_short": (["promo"], ["margin_last", "step_idm", "margin_step"]),
    "joint": (
        ["promo", "unique_maiden_or_op", "tied_maiden_or_op"],
        ["margin_last", "speed_recent", "field_idm_gap", "step_idm", "margin_step"],
    ),
}
PLAN = dict(
    lock=LOCK,
    sha=c.file_sha(b.__file__),
    name="fixed win, third mass, 2nd-only residual",
    designs={key: list(parts) for key, parts in DESIGNS.items()},
    objectives=["second", "brier"],
    adaptive=["up", "by_tie", "either"],
    redistribution=["proportional", "near", "outside"],
    policy="Jan/Jul 2018-2026. Train trailing 3 years through D-8. History D-7. 2015 warm-up, refit lock from 2016. Earlier fold corrections only. No odds.",
    cases="1 promoted only; 2 separate unique/tied middle; 3 win strength x opponent step; 4 shrink prior 2nd correction toward incumbent on middle via prior top2 error; 5 separate selected runners from redistribution to others on all cases, plus pooled design. All fixed before scoring.",
    test="Evaluate incumbent and lock on identical cards. For incremental gate preserve win, improve top2, place and market in 2018, 2019-21, 2022-23, 2024+. Also inspect 2022-25, through 2026H1, latest year. Track both promoted and middle absolute top2 and Brier. Incumbent gate requires all four, 2018 fixed win already fails. Reused periods, no activation.",
)


def refit(train, feed):
    # Reuse only the three heads used by the selected combination.
    second, third = {}, {}
    for obj, key in [("second", "split"), *b.HEADS]:
        rank2 = obj == "second"
        design = b.design if rank2 else b.third.design
        x, sizes, mask, params = design(train, key)
        prior = train.loc[mask, ["fixed0", "fixed1", "fixed2"]].to_numpy(float)
        solver = b.head(prior, sizes) if rank2 else b.third.Third(prior, sizes)
        y = train.loc[mask, ["win", "top2"] if rank2 else ["top2", "place"]].to_numpy(
            float
        )
        fit = solver.fit(x, y, obj)
        dest = second if rank2 else third
        dest["fixed_" + obj + "_" + key] = dict(
            **fit, lock="fixed", method=key, objective=obj, scaler=params
        )
    # b.predict expects the secondary anchor's two place components too.
    for obj, key in b.HEADS:
        x, sizes, mask, params = b.third.design(train, key)
        p = train.loc[mask, ["agreement0", "agreement1", "agreement2"]].to_numpy(float)
        fit = b.third.Third(p, sizes).fit(
            x, train.loc[mask, ["top2", "place"]].to_numpy(float), obj
        )
        third["agreement_" + obj + "_" + key] = dict(
            **fit, lock="agreement", method=key, objective=obj, scaler=params
        )
    pred, _ = b.predict(feed, second, third)
    probe, _ = b.predict(feed.assign(**t.h.PROBE), second, third)
    np.testing.assert_array_equal(probe[LOCK], pred[LOCK])
    return pred[LOCK], dict(**second, **third)


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    proof = c.sealed(c.read(b.OUT / "report.json"), "report_sha")
    assert proof["odds_invariant"] and proof["code"] == PLAN["sha"]
    assert proof["inputs"] == c.file_sha(b.OUT / "inputs.json")
    spec = c.sealed(c.read(b.OUT / "inputs.json"), "input_sha")
    assert spec["code"] == c.file_sha(b.inp.__file__) and spec["sha"] == c.file_sha(
        b.OUT / "panel.parquet"
    )
    assert proof["files"][LOCK] == c.file_sha(b.OUT / (LOCK + ".parquet"))
    saved = pd.read_parquet(b.OUT / (LOCK + ".parquet"))
    z = pd.read_parquet(b.OUT / "panel.parquet")
    z[BASE] = t.hv.paid(z, z[n.H].to_numpy(float))
    z[PRIOR] = z[BASE].to_numpy()
    stamps = z.race_date.map(t.h.study.prior._anchor)
    fits = {}
    for day in sorted(stamps.unique()):
        if day.year < 2016:
            continue
        start = str(day.replace(year=day.year - 3))
        cutoff = str(day - timedelta(days=8))
        train = z[z.race_date.between(start, cutoff)].reset_index(drop=True)
        test = z[stamps.eq(day)]
        assert train.race_date.max() <= cutoff < test.race_date.min()
        pred, pars = refit(train, test[proof["features"]].reset_index(drop=True))
        z.loc[test.index, PRIOR] = pred
        fits[str(day)] = dict(start=start, cutoff=cutoff, params=pars)
    sel = z.race_date.ge("2018")
    pd.testing.assert_frame_equal(
        z.loc[sel, n.K + n.EVENTS + BASE].reset_index(drop=True),
        saved[n.K + n.EVENTS + BASE],
        check_exact=True,
    )
    np.testing.assert_array_equal(z.loc[sel, PRIOR], saved[b.NEW])
    z["tied"] = z.duplicated(["race_id", "idm"], keep=False)
    z["margin_step"] = z.margin_last * z.step_idm
    z["speed_step"] = z.speed_recent * z.step_idm
    z["base_second"] = z.base_top2 - z.base_win
    z["prior_second"] = z.lock_top2 - z.lock_win
    cols = list(
        dict.fromkeys(
            n.K
            + n.EVENTS
            + BASE
            + PRIOR
            + [
                "tied",
                "base_second",
                "prior_second",
                "jump_starts",
                "op",
                "promoted",
                "middle",
                "band",
                "idm",
            ]
            + sum([cols for _, cols in DESIGNS.values()], [])
        )
    )
    assert not any("odds" in k for k in cols)
    z[cols].to_parquet(OUT / "panel.parquet", index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                code=c.file_sha(__file__),
                plan=PLAN,
                source=proof["report_sha"],
                sha=c.file_sha(OUT / "panel.parquet"),
                fits=fits,
                exact=True,
            ),
            "input_sha",
        ),
    )
    print("locked forecasts matched", sel.sum(), len(fits))


if __name__ == "__main__":
    run()
