"""Decompose place Brier and distinguish opponent updates from pre-existing miscalibration."""

import pandas as pd
import numpy as np
from . import variant_scores as vs
from .dirt_diagnosis import OUT, PLAN, c, v, BLOCKS, PAIRS


def data():
    receipt = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert receipt["effects"] == c.file_sha(OUT / "effects.parquet") and receipt[
        "plan"
    ] == c.file_sha(PLAN)
    x = pd.read_parquet(OUT / "effects.parquet")
    price = vs.score.OUT / "market/market.parquet"
    old = c.sealed(c.read(v.OUT / "evaluation.json"), "evaluation_sha")
    assert old["prices"] == c.file_sha(price)
    prices = pd.read_parquet(price)
    _, y = vs.score.observations(x, prices, "base")
    fixed = pd.read_parquet(vs.score.OUT / "dirt/fixed-groups.parquet")
    pd.testing.assert_frame_equal(
        y[vs.KEYS + ["market_group"]].reset_index(drop=True),
        fixed.reset_index(drop=True),
        check_dtype=False,
    )
    x = x.merge(fixed, on=vs.KEYS, how="left", validate="one_to_one")
    x["year"] = x.race_date.str[:4]
    x["half"] = x.year + np.where(x.race_date.str[5:7].lt("07"), "H1", "H2")
    x["dp"] = x.new_place - x.base_place
    x["dw"] = x.new_win - x.base_win
    x["pr"] = x.groupby("race_id").base_place.rank(ascending=False, method="first")
    x["wr"] = x.groupby("race_id").base_win.rank(ascending=False, method="first")
    x["diff"] = (x.new_place - x.place) ** 2 - (x.base_place - x.place) ** 2
    return x, prices


def slices(x):
    yield "all", x
    yield from x.groupby("year")
    yield from x.groupby("half")


def place_groups(x):
    top = x.pr.le(3)
    filters = dict(
        all=x.pr.gt(0),
        top3=top,
        others=~top,
        top3_up=top & x.dp.gt(1e-10),
        top3_down=top & x.dp.lt(-1e-10),
        top3_same=top & x.dp.abs().le(1e-10),
        top3_short=top & x.distance.le(1400),
        top3_other=top & x.distance.gt(1400),
        top3_large=top & x.field.ge(14),
        top3_fast=top & x.dirt_clock.gt(2),
        gap=x.market_group.isin(["model_higher", "model_lower"]),
        near=x.market_group.eq("near"),
        missing=x.market_group.isna(),
    )
    for period, q in slices(x):
        for k, mask in filters.items():
            sub = q.loc[mask.loc[q.index]]
            squared = (sub.dp**2).mean()
            cross = (2 * sub.dp * (sub.base_place - sub.place)).mean()
            np.testing.assert_allclose(squared + cross, sub["diff"].mean(), atol=1e-14)
            yield dict(
                period=period,
                segment=k,
                runners=len(sub),
                races=sub.race_id.nunique(),
                base=sub.base_place.mean(),
                new=sub.new_place.mean(),
                observed=sub.place.mean(),
                delta=sub["diff"].mean(),
                squared=squared,
                cross=cross,
                contribution=sub["diff"].sum() / len(q),
                pre_incident_delta=(
                    (sub.new_v12_place - sub.place) ** 2
                    - (sub.base_v12_place - sub.place) ** 2
                ).mean(),
            )


def win_groups(x):
    up = x.dw.ge(0.01)
    high = x.market_group.eq("model_higher")
    near = x.market_group.eq("near")
    initial = x.new_win.sub(x.bypass_win).ge(0.01)
    second = x.previous_finish_order.eq(2)
    filters = dict(
        all=x.wr.gt(0),
        high=high,
        up=up,
        up_high=up & high,
        up_near=up & near,
        vs_bypass=initial,
        vs_bypass_high=initial & high,
        up_second=up & second,
        up_high_second=up & high & second,
        up_near_second=up & near & second,
        up_high_other=up & high & ~second,
        up_high_perfect=up & high & x.form_surface_top3_mean3.eq(1),
        up_near_perfect=up & near & x.form_surface_top3_mean3.eq(1),
        high_top2=high & x.wr.le(2),
        high_top2_not_up=high & x.wr.le(2) & ~up,
        up_high_05=x.dw.ge(0.005) & high,
        up_high_15=x.dw.ge(0.015) & high,
        up_old=up & x.age.ge(4),
        up_old_near=up & x.age.ge(4) & near,
        up_old_high=up & x.age.ge(4) & high,
        up_young=up & x.age.lt(4),
        vs_bypass_old=initial & x.age.ge(4),
    )
    for threshold in (50, 75, 125, 150):
        filters[f"old_{threshold}bp"] = x.dw.ge(threshold / 10000) & x.age.ge(4)
    rng = np.random.default_rng(4923)
    for period, q in slices(x):
        for k, mask in filters.items():
            s = q.loc[mask.loc[q.index]]
            if not len(s):
                continue
            byday = (
                s.assign(residual=s.new_win - s.win)
                .groupby("race_date")
                .residual.agg(["size", "sum"])
                .to_numpy()
            )
            boot = byday[rng.integers(len(byday), size=(4000, len(byday)))].sum(axis=1)
            low, high_ci = np.percentile(boot[:, 1] / boot[:, 0], [2.5, 97.5])
            yield dict(
                period=period,
                segment=k,
                runners=len(s),
                races=s.race_id.nunique(),
                days=len(byday),
                wins=int(s.win.sum()),
                observed=s.win.mean(),
                pace=s.pace_win.mean(),
                bypass=s.bypass_win.mean(),
                base=s.base_win.mean(),
                new=s.new_win.mean(),
                error_low=low,
                error_high=high_ci,
                top2=int(s.wr.le(2).sum()),
                stronger=int(s.rivals.gt(0).sum()),
                second=int(s.previous_finish_order.eq(2).sum()),
                rival_average=s.rivals.mean(),
                gain_sum=s.dw.sum(),
                **{key: s["restore_" + key + "_win"].mean() for key in BLOCKS | PAIRS},
            )


def matched(x):
    """Standardize controls to the treated distribution within observed cells."""
    rows = x[x.age.ge(4)].copy()
    rows["risk"] = np.floor(rows.base_win * 20).astype(int)
    rows["up"] = rows.dw.ge(0.01)
    strata = ["half", "wr", "risk"]
    cells = (
        rows.groupby(strata + ["up"])
        .agg(
            n=("win", "size"),
            real=("win", "mean"),
            old=("base_win", "mean"),
            new=("new_win", "mean"),
        )
        .unstack("up")
        .dropna()
    )
    for period, z in [("all", cells), *cells.groupby(level="half")]:
        for flag in [True, False]:
            yield dict(
                period=period,
                up=flag,
                n=int(z["n", flag].sum()),
                cells=len(z),
                **{
                    k: np.average(z[k, flag], weights=z["n", True])
                    for k in ["real", "old", "new"]
                },
            )


def effects(x, prices):
    for k in ["new", "bypass", *["restore_" + key for key in BLOCKS | PAIRS]]:
        a = x.copy()
        for head in vs.HEADS:
            a["new_" + head] = x[k + "_" + head]
        _, y = vs.score.observations(a, prices, "base")
        for period, q in slices(a):
            marked = y.loc[y.race_id.isin(q.race_id)]
            vals = vs.losses(q, "base_", "new_") + [vs.group_loss(marked)]
            yield dict(
                period=period,
                arm=k,
                races=q.race_id.nunique(),
                runners=len(q),
                market_races=marked.race_id.nunique(),
                **dict(zip(vs.METRICS, vals, strict=True)),
            )


def run():
    x, prices = data()
    datasets = {
        "matched": pd.DataFrame(matched(x)),
        "place": pd.DataFrame(place_groups(x)),
        "win": pd.DataFrame(win_groups(x)),
        "effects": pd.DataFrame(effects(x, prices)),
    }
    previous = (
        pd.read_csv(v.OUT / "metrics.csv")
        .query("model=='opp3'")
        .pivot(index="period", columns="metric", values="delta")
    )
    a = (
        datasets["effects"]
        .query("arm=='new'")
        .set_index("period")
        .rename(index={"all": "fixed"})
    )
    np.testing.assert_allclose(
        a[vs.METRICS], previous.loc[a.index, vs.METRICS], rtol=0, atol=1e-12
    )
    files = {}
    # Post-hoc check of the one block reversal improving all four annual losses.
    arms = datasets["effects"]
    maxima = (
        arms.loc[arms.period.isin(["all", "2025", "2026"])]
        .groupby("arm")[vs.METRICS]
        .max()
    )
    picks = maxima.index[maxima.lt(0).all(axis=1)].tolist()
    assert picks == ["restore_course"]
    probe = x.copy()
    for head in vs.HEADS:
        probe["new_" + head] = x[picks[0] + "_" + head]
    stats, results, _ = vs.score.compare(probe, prices, "base", "fixed")
    _, marked = vs.score.observations(probe, prices, "base")
    datasets["course_metrics"] = pd.DataFrame(results)
    vs.confirm(datasets["course_metrics"], probe, marked)
    datasets["course_windows"] = pd.DataFrame(vs.sliced(probe, marked))
    for key, df in datasets.items():
        path = OUT / (key + ".csv")
        df.to_csv(path, index=False)
        files[key] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                files=files,
                report=c.file_sha(OUT / "report.json"),
                prior_scores=c.file_sha(v.OUT / "evaluation.json"),
                code=c.file_sha(__file__),
                posthoc=True,
                selected_after_scoring=picks,
                course=stats,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
