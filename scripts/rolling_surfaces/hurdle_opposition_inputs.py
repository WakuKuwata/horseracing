"""JRDB opponent strength and timing, built as of the third jump entry."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_persistence as prev
from . import market

n, c, t = prev.n, prev.c, prev.t
OUT = prev.OUT.with_name("rolling-hurdle-opposition-v1")
PROMOTION = ["promoted", "step_idm", "step_proven", "step_form"]
BEATEN = [
    "beaten_next",
    "beaten_gain",
    "beaten_top3",
    "beaten_coverage",
    "beaten_recent",
]
FIELD = [
    "idm_shift",
    "best_shift",
    "form_shift",
    "field_trend",
    "proven_shift",
    "field_idm_gap",
]
SPEED = [
    "speed_recent",
    "speed_mean",
    "speed_trend",
    "speed_edge",
    "par_recent",
    "par_trend",
]
CORE = [
    "idm_shift",
    "form_shift",
    "beaten_next",
    "beaten_gain",
    "speed_recent",
    "speed_edge",
]
DESIGNS = {
    "promotion": PROMOTION,
    "beaten": BEATEN,
    "field": FIELD,
    "speed": SPEED,
    "core": CORE,
    "separate": CORE,
    "shared": CORE,
    "joint": PROMOTION + BEATEN + FIELD + SPEED,
    "joint_shared": PROMOTION + BEATEN + FIELD + SPEED,
    "field_speed": FIELD + SPEED,
}
PLAN = dict(
    populations=["lower", "all"],
    designs=DESIGNS,
    lag=7,
    l2=n.L2,
    cutoff="18 folds Jan/Jul 2018-26. Refit trailing 3y ending anchor minus 8d. Apply after previously sealed common offsets. No price in fitting.",
    target="Two prior jumps. Primary outside field top 3 IDM including ties. Secondary all with two prior jumps. Current vs previous card OP relative to A3.",
    evidence="Last two races; opponents excluding self. Strictly beaten finishers' next jump by D-7 only. D-7 previous 3 for rivals. Rank-free time relative to field and prior three-year course/trip par.",
    sharing="Pooled centered no intercept. Separate by class. Shared weights plus interaction with centered class and class offset, stronger shrinkage on interaction. Penalty .12.",
    decision="Require lower winner NLL, top2 & paid-place Brier and incumbent market group macro error separately in 2018, 2019-21, 2022-23 and 2024-26. Inspect latest year, target and class. Dates previously scored. No deployment.",
    prior=c.file_sha(prev.__file__),
    fit=c.file_sha(t.__file__),
)


def sources(pins):
    _, hist = prev.inp.data(pins)
    manifest = c.sealed(c.read(market.LONG / "manifest.json"), "manifest_sha")
    fields = []
    for year in range(2007, 2027):
        spec = manifest["years"][str(year)]["files"]["features"]
        path = market.LONG / spec["path"]
        assert c.file_sha(path) == spec["sha256"]
        pins[str(path)] = spec["sha256"]
        fields.append(
            pd.read_parquet(
                path,
                columns=n.K + ["joken_code", "idm"],
                filters=[("track_code", "=", 3)],
            )
        )
    ledger = hist.merge(
        pd.concat(fields, ignore_index=True), on=n.K, how="left", validate="one_to_one"
    )
    ledger["op"] = ledger.joken_code.map({"A3": 0.0, "OP": 1.0})
    assert ledger[["op", "idm"]].notna().all().all()
    return ledger.sort_values(["horse_id", "race_date"]).reset_index(drop=True)


def par_speed(a):
    # Per-race median, then trailing venue/trip median. Never condition on placing.
    sec = a.seconds.where(a.seconds.between(140, 430))
    pace = sec * 1000 / a.distance
    races = (
        a[["race_id", "when", "course", "distance"]].drop_duplicates("race_id").copy()
    )
    races["pace"] = races.race_id.map(pace.groupby(a.race_id).median())
    par = {}
    for _, g in races.groupby(["course", "distance"]):
        dates = g.when.to_numpy()
        for key, day in zip(g.race_id, dates, strict=True):
            sample = g.loc[(dates >= day - 1095) & (dates <= day - 7), "pace"].dropna()
            if len(sample) >= 3:
                par[key] = sample.median()
    return (a.race_id.map(par) - pace).clip(-10, 10)


def opponents(a, col, top=False):
    # Mean of all rivals or of the three highest-rated rivals, excluding self.
    groups = a.groupby("race_id", sort=False)[col]
    if top:
        rank = groups.rank(method="first", ascending=False)
        best = a[col].where(rank.le(3), 0).groupby(a.race_id).transform("sum")
        fourth = a[col].where(rank.eq(4), 0).groupby(a.race_id).transform("sum")
        return (best + (fourth - a[col]).where(rank.le(3), 0)) / 3
    return (groups.transform("sum") - a[col]) / (groups.transform("size") - 1)


def strength(a):
    a = a.copy()
    a["par"] = par_speed(a)
    a["top3"] = a.finish_order.le(3).astype(float)
    a["established"] = a.top3 * a.op
    a["rank_value"] = a.merit.fillna(0.0)
    take, valid, _ = t.i.memory(a, a, 3)
    counts = valid.sum(1)
    a["form"] = (np.nansum(take("rank_value"), axis=1) + 1) / (counts + 2)
    a["proven"] = np.nansum(take("established"), axis=1) / (counts + 2)
    speed = take("clock_edge")
    a["speed"] = np.nansum(speed, axis=1) / (np.isfinite(speed).sum(axis=1) + 2)
    for key in ("idm", "form", "proven", "speed"):
        a["r_" + key] = opponents(a, key)
    a["r_best"] = opponents(a, "idm", True)
    return a


def beaten(q, a, races):
    # Denominator includes every beaten finisher, including horses not seen again.
    ordered = a.sort_values(["horse_id", "race_date"]).copy()
    for key in ["when", "merit", "top3", "race_id"]:
        ordered["next_" + key] = ordered.groupby("horse_id")[key].shift(-1)
    links = pd.DataFrame(
        dict(
            row=np.repeat(q.index, 2),
            horse_id=np.repeat(q.horse_id.to_numpy(), 2),
            race_id=races[:, :2].reshape(-1),
            last_id=np.repeat(races[:, 0], 2),
            lag=np.tile([0, 1], len(q)),
            limit=np.repeat(q.when.to_numpy() - 7, 2),
        )
    )
    links = links.merge(
        a[["race_id", "horse_id", "finish_order"]],
        on=["race_id", "horse_id"],
        validate="many_to_one",
    )
    assert len(links) == 2 * len(q)
    joined = links.merge(
        ordered[
            [
                "race_id",
                "horse_id",
                "finish_order",
                "when",
                "merit",
                "next_when",
                "next_merit",
                "next_top3",
                "next_race_id",
            ]
        ],
        on="race_id",
        suffixes=("_self", ""),
    )
    wins = joined.loc[
        joined.horse_id.ne(joined.horse_id_self)
        & joined.finish_order.gt(joined.finish_order_self)
    ].copy()
    seen = wins.next_when.le(wins.limit) & wins.next_race_id.ne(wins.last_id)
    assert wins.loc[seen, "when"].lt(wins.loc[seen, "next_when"]).all()
    wins["observed"] = seen.astype(float)
    wins["score"] = wins.next_merit.fillna(0).where(seen)
    wins["gain"] = wins.score - wins.merit
    wins["podium"] = wins.next_top3.where(seen)
    wins["recent"] = wins.score.where(wins.lag.eq(0))
    groups = wins.groupby("row")
    out = pd.DataFrame(index=q.index)
    out["beat_count"] = groups.size().reindex(q.index, fill_value=0)
    out["observed_count"] = groups["observed"].sum().reindex(q.index, fill_value=0)
    for col, key in zip(
        BEATEN, ["score", "gain", "podium", "observed", "recent"], strict=True
    ):
        out[col] = groups[key].mean()
    return out


def project(target, ledger):
    a = strength(ledger)
    q = target.join(
        a.set_index(n.K)[
            ["op", "when", "r_idm", "r_best", "r_form", "r_proven", "r_speed"]
        ],
        on=n.K,
        validate="one_to_one",
    )
    assert not q.isna().any().any()
    take, valid, races = t.i.memory(q, a, 3)
    assert (valid.sum(1) == 2).all()
    out = beaten(q, a, races)
    out["op"] = q.op
    out["promoted"] = ((q.op == 1) & (take("op")[:, 0] == 0)).astype(float)
    for key in ["idm", "form", "proven", "best"]:
        recent = take("r_" + key)
        change = q["r_" + key] - recent[:, 0]
        if key != "best":
            out["step_" + key] = out.promoted * change
        out[key + "_shift"] = q["r_" + key] - recent[:, :2].mean(1)
    out["field_trend"] = take("r_form")[:, 0] - take("r_form")[:, 1]
    out["field_idm_gap"] = q.idm - q.r_idm
    speed = take("clock_edge")
    out["speed_recent"] = speed[:, 0]
    out["speed_mean"] = t.i.mean(speed[:, :2])
    out["speed_trend"] = speed[:, 0] - speed[:, 1]
    out["speed_edge"] = out.speed_mean - q.r_speed
    out["par_recent"] = take("par")[:, 0]
    out["par_trend"] = take("par")[:, 0] - take("par")[:, 1]
    assert not np.isinf(out.to_numpy(float)).any()
    return out


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    proof = c.sealed(c.read(prev.OUT / "inputs.json"), "input_sha")
    assert proof["sha"] == c.file_sha(prev.OUT / "panel.parquet")
    assert proof["code"] == c.file_sha(prev.inp.__file__)
    panel = pd.read_parquet(
        prev.OUT / "panel.parquet",
        columns=n.K
        + [
            "target",
            "jump_starts",
            "idm",
            "grew",
            "win",
            "top2",
            "top3",
            "place",
            "place_training_eligible",
            *n.H,
        ],
    )
    assert panel.target.equals(n.protect.eligible(panel))
    pins = {}
    ledger = sources(pins)
    q = panel.loc[panel.jump_starts.eq(2), n.K + ["idm"]]
    x = project(q, ledger)
    for year in [2015, 2018, 2022, 2026]:
        day = q.loc[q.race_date.str.startswith(str(year)), "race_date"].min()
        sample = q.loc[q.race_date.eq(day)]
        hist = ledger.loc[ledger.race_date.le(day)].copy()
        # Erase all target-day and later outcomes and times. Keep pre-race fields.
        mask = hist.race_date.gt(str(pd.Timestamp(day).date() - t.timedelta(days=7)))
        hist.loc[mask, ["finish_order", "merit", "seconds", "clock_edge"]] = np.nan
        probe = project(sample.assign(**t.h.PROBE), hist)
        pd.testing.assert_frame_equal(x.loc[sample.index], probe, atol=1e-12, rtol=0)
    panel = panel.join(x)
    path = OUT / "panel.parquet"
    panel.to_parquet(path, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                pins=pins,
                old=proof["sha"],
                sha=c.file_sha(path),
                code=c.file_sha(__file__),
            ),
            "input_sha",
        ),
    )
    print(x.loc[q.race_date.ge("2018")].count().to_dict())


if __name__ == "__main__":
    run()
