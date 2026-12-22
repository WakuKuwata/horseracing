"""Post hoc, no fitting: trace the H2 2025 change in place Brier to fields and starters."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dirt_joint import OUT as SRC, K, c, cols
from . import flat_podium as podium, dirt_joint_score as scoring

OUT = SRC.parent / "rolling-dirt-end5-v1/diag"
DOC = c.ROOT / "docs/research"
TARGET = "2025H2"
FEATURES = """finish_order joken_code venue_code distance frame age previous_finish_order
previous_days_ago form_last_same_surface course_surface_count idm early_pressure
form_early_pos_frac_mean3 early_fast_share workout_relative_index form_last_distance_gap""".split()


def inputs():
    base = c.sealed(c.read(SRC / "diagnosis.json"), "diag_sha")
    assert (
        base["diag_sha"]
        == "5b531643f08d9a838f38a0178bac76c0c64ae2533ae1c07495c92db121c3e8bf"
    )
    scores = DOC / "dirt-joint-controls.csv"
    assert c.file_sha(scores) == base["scores"]
    for kind, tag, expected in [
        ("predictions", "pred_sha", base["primary"]),
        ("ablation/predictions", "control_sha", base["controls"][1]),
    ]:
        path = SRC / (kind + ".parquet")
        proof = c.sealed(c.read(path.with_suffix(".json")), tag)
        assert (
            proof[tag] == expected
            and proof["sha"] == c.file_sha(path)
            and proof["odds_invariant"]
        )
    z = pd.read_parquet(
        SRC / "predictions.parquet",
        columns=K + ["field_size", "place"] + cols("v33") + cols("v33_joint5"),
    )
    zero = pd.read_parquet(
        SRC / "ablation/predictions.parquet", columns=K + cols("zero")
    )
    assert z[K].equals(zero[K]) and z.race_date.is_monotonic_increasing
    z[cols("zero")] = zero[cols("zero")].to_numpy(float)
    old = z[cols("v33")].to_numpy(float)
    new = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
        zero[cols("zero")].to_numpy(float) - old
    )
    z[cols("end5")] = new
    # The common factor is (new_place - y) + (old_place - y). Multiplying
    # by each exact mass shift splits the cross terms symmetrically.
    d = np.diff(new - old, axis=1, prepend=0.0)
    z[["exact1", "exact2", "exact3"]] = (
        d * (new[:, 2] + old[:, 2] - 2 * z.place.to_numpy(float))[:, None]
    )
    data = c.sealed(c.read(podium.ri.OUT / "inputs.json"), "input_sha")
    assert c.file_sha(podium.F) == data["sources"][str(podium.F)]
    tags = pd.read_parquet(
        podium.F,
        columns=K + FEATURES,
        filters=[
            ("track_code", "=", 2),
            ("race_date", ">=", "2024-01-01"),
            ("race_date", "<=", "2026-11-01"),
        ],
    )
    rows = z.merge(tags, on=K, validate="one_to_one")
    assert len(rows) == 62636 and rows[K].equals(z[K])
    y = rows.place.to_numpy(float)
    np.testing.assert_array_equal(
        y, rows.finish_order.fillna(99).le(np.where(rows.field_size.ge(8), 3, 2))
    )
    rows["period"] = rows.race_date.str[:4] + np.where(
        rows.race_date.str[5:7].lt("07"), "H1", "H2"
    )
    rows["delta"] = rows.end5_place - rows.v33_place
    loss = {
        k: (rows[k + "_place"] - y) ** 2 for k in ["end5", "v33", "zero", "v33_joint5"]
    }
    rows["diff"] = loss["end5"] - loss["v33"]
    rows["without_mix"] = loss["zero"] - loss["v33"]
    rows["mix"] = loss["end5"] - loss["zero"]
    rows["vs_joint"] = loss["end5"] - loss["v33_joint5"]
    rows["curvature"] = rows.delta**2
    rows["alignment"] = 2 * rows.delta * (rows.v33_place - y)
    np.testing.assert_allclose(
        rows.curvature + rows.alignment, rows["diff"], atol=1e-15, rtol=0
    )
    np.testing.assert_allclose(
        rows[["exact1", "exact2", "exact3"]].sum(axis=1),
        rows["diff"],
        atol=1e-15,
        rtol=0,
    )
    folded = rows.groupby("period")["diff"].mean()
    scores = pd.read_csv(scores)
    x = scores[
        scores.period.isin(folded.index)
        & scores.arm.eq("end5")
        & scores.reference.eq("v33")
    ].set_index("period")
    np.testing.assert_allclose(
        folded, x.loc[folded.index, "place_brier_delta"], atol=1e-14, rtol=0
    )
    prices, _, price_sha = scoring.score.prior.tables()
    assert price_sha == base["prices"]
    # Only final fixed predictions are used for post-hoc market grouping.
    rows["win"] = rows.finish_order.eq(1).fillna(False)
    rows["top2"] = rows.finish_order.le(2).fillna(False)
    rows[cols("cap")] = rows[cols("end5")].to_numpy(float)
    rows = scoring.old.market(rows, "v33", prices)
    assert rows[rows.group.ne(2)].race_id.nunique() == 2683
    return rows, dict(
        diag=base["diag_sha"], features=data["sources"][str(podium.F)], prices=price_sha
    )


def cut(col, bins):
    return pd.cut(col, [-np.inf, *bins, np.inf]).astype("string").fillna("missing")


def levels(z):
    direction = pd.Series(
        np.select([z.delta.gt(0), z.delta.lt(0)], ["up", "down"], default="same"),
        index=z.index,
    )
    rank = z.groupby("race_id").v33_place.rank(method="min", ascending=False)
    place_rank = cut(rank, [1, 3, 6, 10])
    idm_rank = cut(
        z.groupby("race_id").idm.rank(method="min", ascending=False), [1, 3, 6, 10]
    )
    shift = cut(z.delta.abs() * 100, [0, 0.25, 0.5, 1, 2])
    actual = z.finish_order.fillna(99).clip(upper=4).astype("string")
    actual = actual.replace("4", "other")
    short = z.distance.le(1400)
    outer = z.frame.ge(7)
    good = z.previous_finish_order.between(1, 5).fillna(False)
    high = z.v33_place.gt(0.30)
    medium = z.delta.abs().between(0.005, 0.02, inclusive="right")
    strong = good & high
    vals = dict(
        market=z.group.map({2: "unknown", 1: "higher", -1: "lower", 0: "near"}),
        market_full=z.group.ne(2),
        short_outer=short & outer,
        strong=strong,
        medium=medium,
        high=high,
        high_medium=high & medium,
        strong_direction=strong.astype("string") + "/" + direction,
        strong_outer_short=strong.astype("string")
        + "/"
        + outer.astype("string")
        + "/"
        + short.astype("string"),
        high_direction=high.astype("string") + "/" + direction,
        total=pd.Series("all", index=z.index),
        month=z.race_date.str[5:7],
        venue=z.venue_code,
        age=z.age.clip(upper=6),
        joken=z.joken_code,
        frame=z.frame,
        distance=cut(z.distance, [1400, 1800]),
        field_size=cut(z.field_size, [7, 10, 13]),
        prior_rank=cut(z.previous_finish_order, [1, 3, 5, 9]),
        rest=cut(z.previous_days_ago, [14, 35, 90]),
        prior_surface=z.form_last_same_surface,
        course_starts=cut(z.course_surface_count, [1, 3]),
        pressure=cut(z.early_pressure, [0.4, 0.5, 0.6]),
        fast_share=cut(z.early_fast_share, [0.2, 0.4]),
        early=cut(z.form_early_pos_frac_mean3, [0.25, 0.5, 0.75]),
        workout=cut(z.workout_relative_index, [-5, 0, 5]),
        distance_gap=cut(z.form_last_distance_gap, [0, 200, 400]),
        idm_rank=idm_rank,
        win_rate=cut(z.v33_win, [0.05, 0.10, 0.20]),
        place_rate=cut(z.v33_place, [0.1, 0.2, 0.3, 0.5, 0.7]),
        place_rank=place_rank,
        actual=actual,
        direction=direction,
        direction_actual=direction + "/" + actual,
        abs_shift_pp=shift,
        direction_shift=direction + "/" + shift,
        direction_rank=direction + "/" + place_rank,
    )
    return {k: v.astype("string").fillna("missing") for k, v in vals.items()}


def decomposition(z):
    data = []
    periods = {}
    for period, group in z.groupby("period"):
        n = group.race_date.nunique()
        start = np.flatnonzero(~group.race_date.duplicated())
        weights = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=4000
        )
        periods[period] = (
            group.index,
            start,
            weights,
            weights @ np.diff(np.r_[start, len(group)]),
        )
    for dim, level in levels(z).items():
        x = (
            z.groupby([z.period, level.rename("level")])
            .agg(
                n=("place", "size"),
                races=("race_id", "nunique"),
                days=("race_date", "nunique"),
                actual=("place", "mean"),
                base=("v33_place", "mean"),
                new=("end5_place", "mean"),
                local=("diff", "mean"),
                exact1=("exact1", "sum"),
                exact2=("exact2", "sum"),
                exact3=("exact3", "sum"),
                total=("diff", "sum"),
                before_mix=("without_mix", "sum"),
                last_mix=("mix", "sum"),
                change_vs_joint=("vs_joint", "sum"),
                alignment=("alignment", "sum"),
                curvature=("curvature", "sum"),
            )
            .reset_index()
        )
        x["dimension"] = dim
        denom = x.groupby("period").n.transform("sum")
        for key in [
            "total",
            "exact1",
            "exact2",
            "exact3",
            "before_mix",
            "last_mix",
            "change_vs_joint",
            "alignment",
            "curvature",
        ]:
            x[key] = x[key] / denom
        np.testing.assert_allclose(
            x.groupby("period").total.sum(),
            z.groupby("period")["diff"].mean(),
            atol=1e-14,
            rtol=0,
        )
        for period, (idx, start, w, denom) in periods.items():
            mask = x.period.eq(period)
            mapping = x.loc[mask, "level"]
            index = pd.Index(mapping).get_indexer(level.loc[idx])
            assert (index >= 0).all()
            by_day = np.add.reduceat(
                np.eye(len(mapping))[index] * z.loc[idx, "diff"].to_numpy()[:, None],
                start,
                axis=0,
            )
            x.loc[mask, ["lo", "hi"]] = np.quantile(
                (w @ by_day) / denom[:, None], [0.025, 0.975], axis=0
            ).T
        data.append(x)
    return pd.concat(data, ignore_index=True)


def sensitivity(z):
    ret = []
    for period, part in z.groupby("period"):
        for dim in ["race_date", "race_id"]:
            a = (
                part.groupby(dim)["diff"]
                .agg(["size", "sum"])
                .sort_values("sum", ascending=False)
            )
            n = len(a)
            rng = np.random.default_rng(45821)
            w = rng.multinomial(n, np.full(n, 1 / n), size=4000)
            num, den = (w @ a.sort_index()[["sum", "size"]].to_numpy()).T
            lo, hi = np.quantile(num / den, [0.025, 0.975])
            for k in (0, 1, 3, 5, 10, 20):
                if 2 * k >= n:
                    continue
                filtered = a.iloc[k : n - k]
                ret.append(
                    dict(
                        period=period,
                        unit=dim,
                        units=n,
                        worse=int((a["sum"] > 0).sum()),
                        removed=k,
                        worst_first=a.iloc[k:]["sum"].sum() / a.iloc[k:]["size"].sum(),
                        symmetric=filtered["sum"].sum() / filtered["size"].sum(),
                        best_first=a.iloc[: n - k]["sum"].sum()
                        / a.iloc[: n - k]["size"].sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
    return pd.DataFrame(ret)


def composition(z):
    """Hold mix fixed on full grid, then compare within-cell losses."""
    strata = pd.DataFrame(
        {
            "good": z.previous_finish_order.between(1, 5).fillna(False),
            "high": z.v33_place.gt(0.3),
            "short": z.distance.le(1400),
            "outer": z.frame.ge(7),
        }
    )
    names = list(strata)
    col = z.join(strata).groupby(["period", *names])["diff"].agg(["size", "mean"])
    base = col.loc[TARGET]
    target_pct = base["size"] / base["size"].sum()
    table = []
    for half in sorted(z.period.unique()):
        prior = col.loc[half]
        assert prior.index.equals(base.index) and len(prior) == 16
        raw = prior["size"] @ prior["mean"] / prior["size"].sum()
        standardized = target_pct @ prior["mean"]
        gap = target_pct @ base["mean"] - raw
        same = target_pct @ (base["mean"] - prior["mean"])
        assert abs(gap - (standardized - raw) - same) < 1e-15
        table.append(
            dict(
                period=half,
                prior=raw,
                standardized_to_2025H2=standardized,
                total_delta=gap,
                composition_effect=standardized - raw,
                within_effect=same,
            )
        )
    return pd.DataFrame(table)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    z, proof = inputs()
    outputs = {
        "composition": composition(z),
        "groups": decomposition(z),
        "sensitivity": sensitivity(z),
    }
    target = z[z.period.eq(TARGET)]
    for name in ["race_date", "race_id"]:
        t = (
            target.groupby(name)["diff"]
            .agg(["size", "mean", "sum"])
            .sort_values("sum", ascending=False)
        )
        t["contribution"] = t["sum"] / len(target)
        outputs[name] = t.reset_index()
    hashes = {}
    for key, value in outputs.items():
        p = DOC / f"dirt-end5-diag-{key}.csv"
        value.to_csv(p, index=False)
        hashes[key] = c.file_sha(p)
    c.write(
        OUT / "report.json",
        c.seal(
            dict(sources=proof, files=hashes, code=c.file_sha(Path(__file__))),
            "diag_sha",
        ),
    )
    print(outputs["groups"].query('dimension=="total"').to_string(index=False))


if __name__ == "__main__":
    run()
