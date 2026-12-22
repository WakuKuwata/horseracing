"""Pre-race JRDB conditions and lagged jump improvement for third starts."""

from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_transition as t
from . import market

n, h, c = t.n, t.h, t.c
OUT = t.OUT.with_name("rolling-hurdle-persistence-v1")
FAMILIES = {
    "trip": ["longer", "shorter", "same_trip"],
    "venue": ["same_track", "back_to_first"],
    "rider": ["same_rider", "three_rides"],
    "spacing": ["rest_log", "rhythm"],
}
CONDITIONS = sum(FAMILIES.values(), [])
GROWTH = ["gain_rank", "gain_clock", "gain_late", "gain_completion"]
SIGNALS = ["up_rank", "up_clock", "up_late"]
CROSSES = {
    k: [a + "_x_" + b for a in SIGNALS for b in cols] for k, cols in FAMILIES.items()
}
ALL_CROSS = sum(CROSSES.values(), [])
DESIGNS = {
    "growth": GROWTH,
    "context": CONDITIONS,
    "add": GROWTH + CONDITIONS,
    **{key: GROWTH + FAMILIES[key] + cols for key, cols in CROSSES.items()},
    "interact": ALL_CROSS,
    "full": GROWTH + CONDITIONS + ALL_CROSS,
    "improved": GROWTH + CONDITIONS + ALL_CROSS,
}
PLAN = dict(
    populations=["lower", "all"],
    candidates=DESIGNS,
    controls=["legacy", "legacy_context"],
    change="Signed differences in finish percentile, seconds/km relative to field median, final-corner to finish gain and completion. Interact positive parts of first three with pre-race context.",
    conditions=FAMILIES,
    training="Each Jan/July 2018-26, trailing 3y through D-8. JRDB histories through D-7. Scheduled rider KYI, previous actual SED. Fixed earlier projections. Ridge .12, no intercept, four ranks as previous. improved uses only finish percentile improvers.",
    auxiliary="In two prior finishers with positive gain, predict retention of >= half the gain in third race. Compare logistic regression with and without interactions. DNF fails. Diagnostic only.",
    decision="Require lower winner NLL, top2 and paid-place Brier, macro market gap in each of 2018, 2019-21, 2022-23 and 2024-26. Compare with growth alone and additive model. Inspect targeted group and uncertainty. All dates reused. No activation.",
    prior=c.file_sha(t.__file__),
    learner=c.file_sha(n.__file__),
)


def data(pins):
    _, _, receipt = t.hv.load(h.OUT)
    (history,) = [Path(p) for p in receipt["pins"] if p.endswith("/history.parquet")]
    dataset = h.prior._read(history.with_name("manifest.json"), "manifest_sha", pins)
    path = market.LONG / "manifest.json"
    assert str(path) == dataset["original_long_manifest"]["path"]
    assert c.file_sha(path) == dataset["original_long_manifest"]["sha256"]
    manifest = h.prior._read(path, "manifest_sha", pins)
    cards = []
    for year in range(2015, 2027):
        spec = manifest["years"][str(year)]["files"]["features"]
        src = market.LONG / spec["path"]
        assert c.file_sha(src) == spec["sha256"]
        pins[str(src)] = spec["sha256"]
        cards.append(
            pd.read_parquet(
                src,
                columns=n.K + ["venue_code", "distance", "jockey_id"],
                filters=[("track_code", "=", 3)],
            )
        )
    jumps, _ = t.i.sources(receipt, pins)
    extra = pd.read_parquet(
        history,
        columns=n.K + ["venue_code", "jockey_id"],
        filters=[("track_code", "=", 3)],
    )
    a = jumps.merge(extra, on=n.K, how="left", validate="one_to_one")
    a["when"] = a.race_date.to_numpy("datetime64[D]").astype(int)
    a["course"] = a.venue_code.astype(int)
    a["rider"] = a.jockey_id.str.split(":").str[-1].astype(int)
    a["merit"] = 1 - (a.finish_order - 1) / (a.field_size - 1)
    a["done"] = a.finish_order.notna().astype(float)
    sec = a.seconds.where(a.seconds.between(140, 430))
    a["clock_edge"] = (
        (sec.groupby(a.race_id).transform("median") - sec) * 1000 / a.distance
    ).clip(-10, 10)
    a["closing"] = a.merit - a.late
    return pd.concat(cards, ignore_index=True), a


def project(q, history):
    take, valid, _ = t.i.memory(q, history, 3)
    assert (valid.sum(1) == 2).all()
    d = take("distance")
    course = take("course")
    rider = take("rider")
    when = take("when")
    now = q.race_date.to_numpy("datetime64[D]").astype(int)
    rest = now - when[:, 0]
    gap = when[:, 0] - when[:, 1]
    assert (rest >= 7).all() and (gap > 0).all()
    current = q.jockey_id.str.split(":").str[-1].astype(int).to_numpy()
    venue = q.venue_code.astype(int).to_numpy()
    diff = q.distance.to_numpy(float) - d[:, 0]
    x = pd.DataFrame(index=q.index)
    x["metres"] = diff
    x["days"] = rest
    x["longer"] = np.maximum(diff, 0)
    x["shorter"] = np.maximum(-diff, 0)
    x["same_trip"] = diff == 0
    x["same_track"] = course[:, 0] == venue
    x["back_to_first"] = (course[:, 0] != venue) & (course[:, 1] == venue)
    x["same_rider"] = current == rider[:, 0]
    x["three_rides"] = x.same_rider & (rider[:, 0] == rider[:, 1])
    x["rest_log"] = np.log(rest / 28)
    x["rhythm"] = np.abs(np.log(rest / gap))
    for key, col in zip(
        GROWTH, ["merit", "clock_edge", "closing", "done"], strict=True
    ):
        vals = take(col)
        x[key] = vals[:, 0] - vals[:, 1]
    x["first_merit"] = take("merit")[:, 1]
    x["second_merit"] = take("merit")[:, 0]
    x["grew"] = x.gain_rank.gt(0)
    for name, key in zip(SIGNALS, GROWTH[:3], strict=True):
        x[name] = x[key].clip(lower=0)
        for item in CONDITIONS:
            x[name + "_x_" + item] = x[name] * x[item]
    return x.astype(float)


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert PLAN == c.read(OUT / "plan.json")
    report = c.sealed(c.read(t.OUT / "report.json"), "report_sha")
    assert report["code"] == PLAN["prior"] and report["odds_invariant"] and n.L2 == 0.12
    pins = {}
    z = t.make_panel(pins)
    cards, history = data(pins)
    q = z.loc[z.jump_starts.eq(2), n.K].join(
        cards.set_index(n.K), on=n.K, validate="one_to_one"
    )
    assert not q.isna().any().any()
    np.testing.assert_array_equal(q.distance, z.loc[q.index, "distance"])
    x = project(q, history)
    target = z.loc[q.index].target
    for source, prior in [
        ("gain_clock", "relative_time"),
        ("gain_late", "late_progress"),
        ("gain_completion", "completion_transition"),
    ]:
        np.testing.assert_allclose(
            x.loc[target, source], z.loc[x.index[target], prior], atol=1e-12, rtol=0
        )
    for _, block in q.groupby(q.race_date.str[:4]):
        sample = block.head(12)
        cutoff = str(pd.Timestamp(sample.race_date.max()).date() - t.timedelta(days=7))
        actual = project(
            sample.assign(**h.PROBE), history.loc[history.race_date.le(cutoff)]
        )
        pd.testing.assert_frame_equal(x.loc[sample.index], actual, check_exact=True)
    # Current results only enter the auxiliary outcome, never its features.
    result = (
        history.set_index(n.K)
        .merit.reindex(pd.MultiIndex.from_frame(q[n.K]))
        .to_numpy(float)
    )
    # Percentiles are ratios with small integer denominators. Keep exact
    # halfway ties even when the floating point mean rounds upward.
    midpoint = ((x.first_merit + x.second_merit) / 2).to_numpy()
    x["retained"] = np.where(x.grew.eq(1), result >= midpoint - 1e-12, np.nan)
    z = z.join(x)
    path = OUT / "panel.parquet"
    z.to_parquet(path, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                pins=pins,
                sha=c.file_sha(path),
                code=c.file_sha(__file__),
                source=c.file_sha(t.OUT / "report.json"),
            ),
            "input_sha",
        ),
    )
    print(
        x.loc[
            target & q.race_date.ge("2018"),
            [
                "grew",
                "retained",
                "same_track",
                "same_trip",
                "same_rider",
                "three_rides",
            ],
        ].agg(["count", "sum"])
    )


if __name__ == "__main__":
    run()
