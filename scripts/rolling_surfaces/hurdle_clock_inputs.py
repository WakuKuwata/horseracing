"""History-only going, pace proxies, course transfer and repeatability."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_clock_source as src
from . import hurdle_independent as hi

prior, c, n, OUT = src.prior, src.c, src.n, src.OUT
t = prior.t
BASE = prior.SPEED
EXTRA = {
    "going": ["adj_last", "adj_average", "adj_change", "going_cost"],
    "pace": ["tempo_last", "tempo_mean", "front_fast", "back_slow", "dispersion"],
    "course": ["same_venue", "route_speed", "course_scaled", "trip_shift"],
    "repeat": ["worst", "spread", "both_fast", "repeat_speed", "support"],
}
DESIGNS = {
    "independent": BASE,
    **{k: BASE + v for k, v in EXTRA.items()},
    "full": BASE + sum(EXTRA.values(), []),
}
ARMS = [*DESIGNS, "shared", "win_only", "retention_only", "binary", "full_shared"]
PLAN = dict(
    populations=["lower", "all"],
    arms=ARMS,
    designs=DESIGNS,
    freeze="2018-26 Jan/July. Same previous JRDB production offsets. 3 years until D-8. Horse and venue histories through D-7. No same-day prices. All dates reused.",
    rule="Require all four deltas < 0 in 2018, 2019-21, 2022-23 and 2024-26. Compare against previous shared clock and recent 12 months. No switch.",
    estimators="Winner NLL and two separate Brier heads. Compare independent binary log losses, win-only and retention-only, previous shared 4-rank and shared full model. L2 .12; non-target design zero. Race-wide shrink to avoid crossing. For <=7 runners use top two for paid place.",
    pace="No splits in SED or SRB. Use past race median speed relative to course/going, corner position and clock spread as proxies.",
    prior=c.file_sha(prior.__file__),
    heads=c.file_sha(hi.__file__),
)


def historical_races(z):
    # Slow track cost = trailing median residual after adjusting venue and trip.
    a = z.groupby("race_id", sort=False).agg(
        day=("when", "first"),
        course=("course", "first"),
        distance=("distance", "first"),
        going=("going", "first"),
        pace=("per_km", "median"),
        spread=("per_km", "std"),
    )
    days = a.day.to_numpy()
    path = (a.course * 10000 + a.distance).to_numpy()
    going = a.going.to_numpy()
    sec = a.pace.to_numpy(float)
    par = np.full(len(a), np.nan)
    scale = np.full(len(a), np.nan)
    for j, day in enumerate(days):
        keep = (
            (path == path[j])
            & (days <= day - 7)
            & (days >= day - 1095)
            & np.isfinite(sec)
        )
        if keep.sum() >= 3:
            par[j] = np.median(sec[keep])
            scale[j] = max(0.5, np.median(np.abs(sec[keep] - par[j])))
    residual = sec - par
    cost = np.zeros(len(a))
    for j, day in enumerate(days):
        keep = (
            (days <= day - 7)
            & (days >= day - 1095)
            & (going == going[j])
            & np.isfinite(residual)
        )
        m = keep.sum()
        if m:
            cost[j] = np.median(residual[keep]) * m / (m + 12)
    return a.assign(par=par, cost=cost, scale=scale)


def project(q, history):
    z = history.copy()
    z["per_km"] = z.seconds.where(z.seconds.between(140, 430)) * 1000 / z.distance
    ref = historical_races(z)
    z = z.join(ref[["par", "cost", "scale", "pace", "spread"]], on="race_id")
    z["adjusted"] = (z.par + z.cost - z.per_km).clip(-10, 10)
    z["tempo"] = (z.par + z.cost - z.pace).clip(-6, 6)
    z["scaled"] = (z.adjusted / z.scale).clip(-5, 5)
    z["front"] = z.tempo.clip(lower=0) * z.early
    z["back"] = (-z.tempo).clip(lower=0) * (1 - z.early)
    take, valid, _ = t.i.memory(q, z, 3)
    assert (valid.sum(1) == 2).all()
    a = pd.DataFrame(index=q.index)
    adj = take("adjusted")[:, :2]
    a["adj_last"] = adj[:, 0]
    a["adj_average"] = t.i.mean(adj)
    a["adj_change"] = adj[:, 0] - adj[:, 1]
    a["going_cost"] = take("cost")[:, 0]
    a["tempo_last"] = take("tempo")[:, 0]
    for key, col in [
        ("tempo_mean", "tempo"),
        ("front_fast", "front"),
        ("back_slow", "back"),
        ("dispersion", "spread"),
        ("course_scaled", "scaled"),
    ]:
        a[key] = t.i.mean(take(col)[:, :2])
    same = q.course.to_numpy()[:, None] == take("course")[:, :2]
    delta = q.distance.to_numpy()[:, None] - take("distance")[:, :2]
    w = (0.25 + 0.75 * same) * np.exp(-abs(delta) / 500) * np.isfinite(adj)
    a["same_venue"] = same.sum(1)
    a["route_speed"] = np.nansum(w * adj, axis=1) / (0.5 + w.sum(axis=1))
    a["trip_shift"] = delta[:, 0]
    edge = take("clock_edge")[:, :2]
    a["support"] = np.isfinite(edge).sum(1)
    a["worst"] = np.minimum(edge[:, 0], edge[:, 1])
    a["spread"] = abs(edge[:, 0] - edge[:, 1])
    a["both_fast"] = (a.worst > 0).astype(float).where(a.support.eq(2))
    a["repeat_speed"] = t.i.mean(edge) / (1 + a.spread.fillna(2))
    assert not np.isinf(a.to_numpy(float)).any()
    return a


@threadpool_limits.wrap(limits=1)
def run():
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    proof = c.sealed(c.read(prior.OUT / "inputs.json"), "input_sha")
    assert proof["code"] == PLAN["prior"] and proof["sha"] == c.file_sha(
        prior.OUT / "panel.parquet"
    )
    z = pd.read_parquet(prior.OUT / "panel.parquet")
    signed = c.sealed(c.read(OUT / "source.json"), "source_sha")
    assert signed["code"] == c.file_sha(src.__file__) and signed["file"] == c.file_sha(
        OUT / "sectionals.parquet"
    )
    details = pd.read_parquet(OUT / "sectionals.parquet")
    assert (
        details[["first", "last", "flow", "laps"]]
        .apply(lambda col: col.str.strip().eq("").all())
        .all()
    )
    assert (
        details.going.isin(["10", "20", "30", "40"]).all()
        and details.groupby("race_id").going.nunique().eq(1).all()
    )
    pins = {}
    cards, history = prior.prev.inp.data(pins)
    hist = history.merge(details[n.K + ["going"]], on=n.K, validate="one_to_one")
    assert len(hist) == len(history) == len(details)
    q = z.loc[z.jump_starts.eq(2), n.K].join(
        cards.set_index(n.K)[["venue_code", "distance"]], on=n.K, validate="one_to_one"
    )
    q["course"] = q.venue_code.astype(int)
    x = project(q, hist)
    for year in range(2018, 2027):
        day = q.loc[q.race_date.str.startswith(str(year)), "race_date"].min()
        sample = q.loc[q.race_date.eq(day)]
        cutoff = str(pd.Timestamp(day).date() - t.timedelta(days=7))
        test = project(sample.assign(**t.h.PROBE), hist.loc[hist.race_date.le(cutoff)])
        pd.testing.assert_frame_equal(test, x.loc[test.index], atol=1e-12, rtol=0)
    print(x.loc[q.race_date.ge("2018")].count().to_dict(), flush=True)
    path = OUT / "panel.parquet"
    z.join(x).to_parquet(path, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                prior=proof["input_sha"],
                pins=pins,
                source=signed["source_sha"],
                sha=c.file_sha(path),
                code=c.file_sha(__file__),
            ),
            "input_sha",
        ),
    )


if __name__ == "__main__":
    run()
