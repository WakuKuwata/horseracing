"""Time-ordered two-start features and frozen reference projections."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_sustain as prev
from . import hurdle_opposition_inputs as opp

c, n, t, m, r, tr = prev.c, prev.n, prev.t, prev.m, prev.r, prev.tr
OUT = prev.OUT.with_name("rolling-hurdle-third-v1")
LOCKS = ["fixed", "agreement"]
FAST = [
    "speed_recent",
    "par_recent",
    "margin_last",
    "kick_last",
    "faded",
    "fast_fade",
    "fast_unconfirmed",
    "fast_repeat",
    "discord",
    "support",
]
FIELD = [
    "change_idm",
    "change_best",
    "change_strength",
    "change_speed",
    "change_proven",
    "field_trend",
    "tough_gain",
    "speed_edge",
    "field_idm_gap",
]
ROUTE = [
    "switch",
    "move",
    "same_again",
    "distance_step",
    "trip_shift",
    "lengthen",
    "route_speed",
    "transfer",
    "changed_gain",
]
BANDS = [
    "top",
    "middle",
    "bands_top_speed",
    "bands_mid_speed",
    "bands_low_speed",
    "bands_top_gain",
    "bands_mid_gain",
    "bands_low_gain",
]
BASE = [
    "speed_recent",
    "speed_trend",
    "par_recent",
    "par_trend",
    "margin_last",
    "kick_last",
]
DESIGNS = {
    "baseline": BASE,
    "fast": FAST,
    "opponents": FIELD,
    "route": ROUTE,
    "bands": BANDS,
    "split": BASE,
    "full": FAST + FIELD + ROUTE + BANDS,
    "fast_only": FAST,
    "maiden": BASE,
    "risk": [
        "fast_fade",
        "fast_unconfirmed",
        "middle_fast",
        "middle_repeat",
        "op",
        "field_idm_gap",
        "transfer",
    ],
}
PLAN = dict(
    locks=LOCKS,
    designs=DESIGNS,
    prior=c.file_sha(prev.__file__),
    source=c.file_sha(opp.__file__),
    timelines="18 annual Jan/July anchors 2018..26. Prior 3y through D-8, horse history D-7. 2015 upstream only for early training, 2016-17 OOF replay, 2018+ require prior equality. 2016H1 no promotion adjustment.",
    target="Any exactly two past jump runs including nonfinishers. All runners scored. fast_only selects positive last field edge, maiden selects maiden. split fits three IDM bands with separate intercepts and slopes. No prices.",
    methods="Place Brier per race, or categorical third NLL. Fixed top2 plus constrained third mass. 7 or fewer unchanged. Zero-score non-targets share field intercept. Ridge .12 NLL and .012 Brier. Standardize using training only.",
    gate="All four errors below incumbent separately in 2018, 2019-21, 2022-23, 2024 onward. Require identical win/top2, lower place and market than lock. Inspect 2022-25, no 2026H2, annual and latest year. All dates reused, no activation.",
)


def extras(q, ledger):
    # Only the projections built from opponents and their earlier runs are lagged.
    take, valid, _ = t.i.memory(q, ledger, 3)
    assert (valid.sum(1) == 2).all()
    a = pd.DataFrame(index=q.index)
    for key, col in [
        ("idm", "r_idm"),
        ("best", "r_best"),
        ("strength", "r_form"),
        ("speed", "r_speed"),
        ("proven", "r_proven"),
    ]:
        v = take(col)
        a["change_" + key] = v[:, 0] - v[:, 1]
    course = take("course")
    distance = take("distance")
    a["switch"] = (course[:, 0] != course[:, 1]).astype(float)
    a["move"] = (q.course.to_numpy() != course[:, 0]).astype(float)
    a["same_again"] = ((a.move == 0) & (a.switch == 0)).astype(float)
    a["distance_step"] = distance[:, 0] - distance[:, 1]
    a["lengthen"] = q.trip_shift.clip(lower=0)
    a["transfer"] = q.speed_recent * (a.move + q.trip_shift.abs() / 500)
    a["changed_gain"] = q.speed_trend * (a.switch + a.distance_step.abs() / 500)
    a["tough_gain"] = a.change_idm * q.speed_trend
    return a


def features(z, pins):
    ledger = opp.strength(opp.sources(pins))
    keys = n.K + ["venue_code", "distance"]
    # Current venue and trip are JRDB pre-race card fields.
    manifest = c.sealed(c.read(opp.market.LONG / "manifest.json"), "manifest_sha")
    cards = []
    for year in range(2015, 2027):
        spec = manifest["years"][str(year)]["files"]["features"]
        path = opp.market.LONG / spec["path"]
        assert pins[str(path)] == spec["sha256"]
        cards.append(
            pd.read_parquet(path, columns=keys, filters=[("track_code", "=", 3)])
        )
    card = pd.concat(cards, ignore_index=True).set_index(n.K)
    q = z[z.jump_starts.eq(2)].join(card, on=n.K, validate="one_to_one")
    q["course"] = q.venue_code.astype(int)
    x = extras(q, ledger)
    for year in range(2018, 2027):
        day = q.loc[q.race_date.str.startswith(str(year)), "race_date"].min()
        cutoff = str(date.fromisoformat(day) - timedelta(days=7))
        check = extras(
            q[q.race_date.eq(day)].assign(**t.h.PROBE),
            ledger[ledger.race_date.le(cutoff)],
        )
        pd.testing.assert_frame_equal(check, x.loc[check.index], check_exact=True)
    z = z.join(x)
    rank = z.groupby("race_id").idm.rank(ascending=False, method="min")
    z["band"] = np.select([rank.le(3), rank.le(7)], [0, 1], default=2)
    for j, key in enumerate(["top", "mid", "low"]):
        sel = z.band.eq(j)
        z["bands_" + key + "_speed"] = z.speed_recent.where(sel, 0.0)
        z["bands_" + key + "_gain"] = z.joint.where(sel, 0.0)
    z["top"] = z.band.eq(0).astype(float)
    z["middle"] = z.band.eq(1).astype(float)
    fast = z.speed_recent.gt(0)
    z["faded"] = (-z.kick_last).clip(lower=0)
    z["fast_fade"] = z.faded.where(fast, 0.0)
    z["fast_unconfirmed"] = (fast & ~z.joint.gt(0)).astype(float)
    z["fast_repeat"] = z.both_fast
    z["middle_fast"] = z.middle * z.fast_unconfirmed
    z["middle_repeat"] = z.middle * z.both_fast
    return z


def rebuild(z, report):
    # Refit the two constituent rank models. The first year has no earlier panel.
    stamps = z.race_date.map(t.h.study.prior._anchor)
    earlier = z[z.race_date.lt("2016")].copy()
    paid = t.hv.paid(earlier, earlier[n.H].to_numpy(float))
    for lock in LOCKS:
        earlier[[lock + str(j) for j in range(3)]] = paid
    blocks = [earlier]
    history = []
    for day in sorted(stamps.unique()):
        if day.year < 2016:
            continue
        start = str(day.replace(year=day.year - 3))
        end = str(day - timedelta(days=8))
        learn = z[z.race_date.between(start, end)]
        test = z[stamps.eq(day)].reset_index(drop=True).copy()
        assert learn.race_date.max() <= end < test.race_date.min()
        fits = {}
        for pop in ["lower", "all"]:
            a = m.prev.eligible(learn, pop)
            fits[pop] = {
                key: tr.shared(learn[a & sel], prev.BASE)
                for key, sel in [
                    ("fixed", learn.op.eq(0)),
                    ("promoted", learn.promoted.eq(1)),
                ]
            }
        feed = test[r.COLS + ["joint"]]
        sizes, _, _ = m.structure(feed, "all")
        small = np.repeat(sizes < 8, sizes)
        raw = feed[n.H].to_numpy(float)
        base = t.hv.paid(test, raw)
        mix = {}
        for pop, w in [("lower", 0.75), ("all", 0.25)]:
            a = m.prev.eligible(feed, pop).to_numpy()
            maiden = a & feed.op.eq(0).to_numpy()
            promo = a & feed.promoted.eq(1).to_numpy()
            active = maiden | promo
            fst, op = [
                m.design(feed, mask, fits[pop][k]) @ fits[pop][k]["beta"]
                for mask, k in [(maiden, "fixed"), (promo, "promoted")]
            ]
            gate = (
                m.prev.eligible(feed, "lower") & prev.target(feed) & ~feed.joint.gt(0)
            ).to_numpy()
            for lock in LOCKS:
                signal = (
                    fst
                    if lock == "fixed"
                    else fst * np.where(gate & (fst[:, 0] > 0), 0.5, 1)[:, None]
                )
                p = n.balance(raw, signal + op, feed.race_id)
                p[small, 2] = p[small, 1]
                p = tr.allocate(
                    base, tr.compatible(base, p, sizes), sizes, active, "near"
                )
                if lock == "fixed":
                    mix["op"] = mix.get("op", 0) + w * p
                mix[lock] = mix.get(lock, 0) + w * r.balance(
                    base, p, active, sizes, "both"
                )
        op = feed.op.groupby(feed.race_id).transform("max").fillna(-1).to_numpy()
        group = feed.promoted.eq(1).groupby(feed.race_id).transform("any").to_numpy()
        factors = [0.0] * 3
        if history:
            past = pd.concat(history, ignore_index=True)
            factors = r.fit_scale(past[past.race_date.between(start, end)])
        if day.year >= 2018:
            np.testing.assert_allclose(
                factors, report["folds"][str(day)]["promo_scale"], atol=1e-12, rtol=0
            )
        adjusted = r.scale(
            base,
            mix["op"],
            sizes,
            op,
            {"promotion": factors, "maiden": [1] * 3},
            "promotion",
        )
        for lock in LOCKS:
            test[[lock + str(j) for j in range(3)]] = np.where(
                (op == 0)[:, None], mix[lock], adjusted
            )
        log = test[["race_id", "race_date", *n.EVENTS]].copy()
        log[["b0", "b1", "b2"]] = base
        log[["d0", "d1", "d2"]] = mix["op"] - base
        history.append(log.assign(large=~small)[group])
        blocks.append(test)
    frame = pd.concat(blocks, ignore_index=True)
    pd.testing.assert_frame_equal(frame[n.K], z[n.K], check_exact=True)
    for lock in LOCKS:
        path = prev.OUT / (lock + ".parquet")
        assert report["files"][lock] == c.file_sha(path)
        stored = pd.read_parquet(path)
        idx = frame.race_date.ge("2018")
        pd.testing.assert_frame_equal(
            frame.loc[idx, n.K + n.EVENTS].reset_index(drop=True),
            stored[n.K + n.EVENTS],
            check_dtype=False,
            check_exact=True,
        )
        cols = [lock + str(j) for j in range(3)]
        array = stored[["new_" + key for key in n.EVENTS]].to_numpy(float)
        np.testing.assert_allclose(frame.loc[idx, cols], array, rtol=0, atol=1e-12)
        frame.loc[idx, cols] = array
    return frame


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    report = c.sealed(c.read(prev.OUT / "report.json"), "report_sha")
    assert report["code"] == PLAN["prior"] and report["odds_invariant"]
    pins = {}
    z = rebuild(features(prev.panel(), pins), report)
    path = OUT / "panel.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                code=c.file_sha(__file__),
                sha=c.file_sha(path),
                pins=pins,
                prior=report["report_sha"],
            ),
            "input_sha",
        ),
    )
    print("Verified both locks", len(z))


if __name__ == "__main__":
    run()
