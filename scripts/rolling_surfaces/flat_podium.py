"""Roll a joint podium likelihood over archived, time-ordered flat forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import hurdle_field_joint as joint
from . import retention_inputs as ri

c, K, EVENTS = ri.c, ri.K, ri.EVENTS
AR = ri.ROOT.parent
OUT = AR / "rolling-flat-podium-v1"
F = ri.g.p.forecast.dirt.t.HISTORY
BASE = ["base_" + k for k in EVENTS]
CORE = BASE + "logwin gap top3rank idm_vs_field relative_idm_gap age field_size".split()
FORM = (
    CORE
    + (
        " distance frame carried_weight idm previous_finish_order previous_days_ago"
        " form_early_pos_frac_mean3 form_finish_gain_frac_mean3 form_time_gap_km_mean3"
        " form_last3f_frac_mean3 form_last_same_surface cyb_finish_index form_last_distance_gap"
        " last5_clock_trend last5_finish_trend workout_relative_index course_surface_count"
        " course_surface_top3 sire_surface_distance_top3_advantage damsire_surface_distance_win_advantage"
    ).split()
)
PLAN = dict(
    control="turf all_3 from 2022, dirt history_simple from 2024 (prior new podium for 2021-23 warmup)",
    folds="Jan/July 2024 to 2026. Prior 3 years where available, through day -8. Test through Nov 1 2026.",
    features=dict(core=CORE, form=FORM),
    basis=["shared", "multi"],
    penalty=[0.12, 0.48],
    blend=[10, 25, 50],
    policy="Keep fields below eight unchanged. No same-day prices in training or prediction.",
    decision="All three proper scores plus fixed 10am 1.5x groups mean absolute calibration error strictly lower vs control in 2024, 2025, 2026 YTD, 2025+, latest 12 months and overall. Reused dates.",
)


def sources():
    turf = c.read(AR / "turf-three-year-2023-v1/history.json")["inputs"]
    inp = c.sealed(c.read(ri.OUT / "inputs.json"), "input_sha")
    ref = c.sealed(c.read(ri.OUT / "report.json"), "report_sha")
    return {
        **turf,
        str(F): inp["sources"][str(F)],
        str(ri.OUT / "inputs.parquet"): inp["sha"],
        str(ri.OUT / "predictions.parquet"): ref["predictions"],
    }


def panel(surface):
    def load(path, cols):
        return pd.read_parquet(path, columns=K + EVENTS + cols).rename(
            columns=dict(zip(cols, BASE, strict=True))
        )

    if surface == "turf":
        blocks = []
        for path in c.read(AR / "turf-three-year-2023-v1/history.json")["inputs"]:
            prefix = "all_3" if path.endswith("2022.parquet") else "candidate_corrected"
            block = load(
                path, [f"{prefix}_{k}_probability" for k in ("win", "top2", "top3")]
            )
            small = block.groupby("race_id").win.transform("size").lt(8)
            block.loc[small, "base_place"] = block.loc[small, "base_top2"]
            blocks.append(block)
    else:
        old = load(ri.OUT / "inputs.parquet", ri.BASE)
        blocks = [
            old[old.race_date.lt("2024")],
            load(
                ri.OUT / "predictions.parquet", ["history_simple_" + k for k in EVENTS]
            ),
        ]
    panel = pd.concat(blocks, ignore_index=True)
    cols = [k for k in FORM if k not in BASE + ["logwin", "gap", "top3rank"]]
    features = pd.read_parquet(F, columns=K + ["track_code"] + cols)
    z = (
        panel.merge(features, on=K, validate="one_to_one")
        .sort_values(K)
        .reset_index(drop=True)
    )
    assert (
        len(z) == len(panel) and z.track_code.eq({"dirt": 2, "turf": 1}[surface]).all()
    )
    by = z.groupby("race_id")
    assert z.field_size.eq(by.win.transform("size")).all()
    assert by.race_date.nunique().eq(1).all()
    np.testing.assert_allclose(
        by[BASE].sum(), by[EVENTS].sum().to_numpy(float), atol=1e-10, rtol=0
    )
    z["logwin"] = np.log(z.base_win)
    z["gap"] = z.base_win - by.base_win.transform("max")
    z["top3rank"] = by.base_win.rank(ascending=False, method="min").le(3).astype(float)
    return z


def forecast(z, offset, fit):
    card = joint.Podium(z.race_id)
    u = offset + joint.n.matrix(z, fit["spec"]) @ fit["beta"]
    _, prob = card.marginal(u)
    return prob.cumsum(axis=1)


def run(surface):
    z = panel(surface)
    active = z[z.field_size.ge(8)].reset_index(drop=True)
    offset = np.empty((len(active), 3))
    for _, g in active.groupby(active.groupby("race_id").ngroup() // 300):
        card = joint.Podium(g.race_id)
        offset[g.index] = card.anchor(g[BASE].to_numpy(float))
    folds = {}
    blocks = []
    for day in pd.date_range("2024-01-01", "2026-07-01", freq="6MS"):
        start = (day - pd.DateOffset(years=3)).date().isoformat()
        stop = (day - pd.Timedelta(days=8)).date().isoformat()
        end = (day + pd.DateOffset(months=6)).date().isoformat()
        key = day.date().isoformat()
        train = active[active.race_date.between(start, stop)]
        val = active[active.race_date.between(key, end, inclusive="left")]
        test = z.loc[
            z.race_date.between(key, end, inclusive="left"), K + EVENTS + BASE
        ].copy()
        sel = test.groupby("race_id").win.transform("size").ge(8)
        np.testing.assert_array_equal(test.loc[sel, K], val[K])
        fold = dict(
            first=train.race_date.min(),
            last=train.race_date.max(),
            train_races=train.race_id.nunique(),
            races=test.race_id.nunique(),
            active=val.race_id.nunique(),
            fits={},
        )
        assert (
            start <= fold["first"] <= fold["last"] <= stop < key <= test.race_date.min()
        )
        card = joint.Podium(train.race_id)
        y = train[EVENTS].to_numpy(float)
        feed = val[K + FORM]
        for features, cols in PLAN["features"].items():
            spec = joint.h.spec(train, cols)
            x = joint.n.matrix(train, spec)
            for basis in PLAN["basis"]:
                for penalty in PLAN["penalty"]:
                    tag = f"{features}_{basis}_{round(penalty * 100)}"
                    fit = card.fit(
                        x,
                        offset[train.index],
                        y,
                        joint.pool.BASIS[basis][:, :3],
                        penalty,
                    )
                    fit["spec"] = spec
                    fold["fits"][tag] = fit
                    raw = offset[val.index]
                    probs = forecast(feed, raw, fit)
                    for value in (1.1, 999.9):
                        probe = feed.assign(
                            odds10_win=value, win_odds=value, place_odds=value
                        )
                        np.testing.assert_array_equal(probs, forecast(probe, raw, fit))
                    names = [tag + "_" + h for h in EVENTS]
                    test[names] = test[BASE].to_numpy(float)
                    test.loc[sel, names] = probs
        print(surface, key, fold["train_races"], fold["races"], flush=True)
        folds[key] = fold
        blocks.append(test)
    out = pd.concat(blocks, ignore_index=True)
    assert out.race_date.max() == "2026-11-01" and len(out) == len(
        z[z.race_date.ge("2024")]
    )
    path = OUT / (surface + ".parquet")
    out.to_parquet(path, index=False)
    c.write(
        OUT / (surface + ".json"),
        c.seal(
            dict(
                folds=folds,
                predictions=c.file_sha(path),
                odds_invariant=True,
                plan=c.file_sha(OUT / "plan.json"),
            ),
            "fit_sha",
        ),
    )


def main():
    OUT.mkdir(exist_ok=True)
    receipt = c.seal(
        dict(
            plan=PLAN,
            code={
                str(p): c.file_sha(p) for p in (Path(__file__), Path(joint.__file__))
            },
            sources=sources(),
        ),
        "plan_sha",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert receipt == c.read(path)
    else:
        c.write(path, receipt)
    for p, sha in receipt["sources"].items():
        assert c.file_sha(p) == sha, p
    with threadpool_limits(limits=1):
        for surface in ("turf", "dirt"):
            run(surface)


if __name__ == "__main__":
    main()
