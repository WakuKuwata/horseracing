"""Post-hoc attribution for the frozen 30% second-place specialist. No model fitting."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_top2_score as original

fit, c, K = original.fit, original.c, original.K
DOC = c.ROOT / "docs/research/dirt-second-diagnosis.csv"
OUT = fit.OUT.parent / "rolling-dirt-second-diagnosis-v1"


def load():
    path = fit.OUT
    hist = c.sealed(c.read(path / "history.json"), "history_sha")
    params = c.sealed(c.read(path / "fits.json"), "fit_sha")
    scores = c.sealed(c.read(path / "scores.json"), "score_sha")
    assert hist["sha"] == c.file_sha(path / "history.parquet")
    assert params["source"] == hist["history_sha"] and params["odds_invariant"]
    assert params["sha"] == c.file_sha(path / "predictions.parquet")
    assert scores["source"] == params["fit_sha"]
    p = pd.read_parquet(
        path / "predictions.parquet", filters=[("race_date", ">=", "2024")]
    )
    h = pd.read_parquet(path / "history.parquet", filters=[("race_date", ">=", "2024")])
    pd.testing.assert_frame_equal(
        p[h.columns.intersection(p)], h[h.columns.intersection(p)]
    )
    np.testing.assert_array_equal(p.v32_win, p.second_win)
    np.testing.assert_array_equal(p.v32_place, p.second_place)
    for col in fit.EXTRA:
        p[col] = h[col]
    p["p0"] = p.v32_top2 - p.v32_win
    p["p1"] = p.second_top2 - p.second_win
    p["y"] = (p.top2 & ~p.win).astype(float)
    p["shift"] = p.p1 - p.p0
    p["err"] = p.p1 - p.y
    p["toperr"] = p.second_top2 - p.top2.astype(float)
    p["brier2"] = p["shift"] * (2 * p.err - p["shift"])
    p["briert"] = p["shift"] * (2 * p.toperr - p["shift"])
    p["period"] = p.race_date.str[:4] + np.where(
        p.race_date.str[5:7] < "07", "H1", "H2"
    )
    assert (p["shift"].eq(0) == p.field_size.lt(8)).all()
    np.testing.assert_allclose(
        p.groupby("race_id")[["p0", "p1", "y"]].sum(), 1, atol=1e-10, rtol=0
    )
    prices, _, sha = original.prior.tables()
    assert sha == scores["market"]
    z = original.market(p, "v32", prices)
    assert (
        z.race_id.nunique() == 4417
        and z.loc[z.group.ne(2), "race_id"].nunique() == 2683
    )
    return z, scores["score_sha"]


def features(z):
    def intervals(name, x, bounds, labels):
        return (
            name,
            pd.cut(x, [-np.inf, *bounds, np.inf], labels=labels)
            .astype("string")
            .fillna("unknown"),
        )

    rank = z.v32_win.groupby(z.race_id).rank(method="min", ascending=False)
    keys = dict(
        [
            ("total", pd.Series("all", index=z.index)),
            intervals(
                "distance", z.distance, [1400, 1800], ["<=1400", "1401-1800", ">1800"]
            ),
            intervals(
                "field", z.field_size, [7, 11, 14], ["<8", "8-11", "12-14", "15+"]
            ),
            intervals("age", z.age, [3, 5], ["2-3", "4-5", "6+"]),
            intervals(
                "v32_win",
                z.v32_win,
                [0.05, 0.10, 0.20],
                ["<=5%", "5-10%", "10-20%", ">20%"],
            ),
            intervals("v32_rank", rank, [1, 3, 6], ["1", "2-3", "4-6", "7+"]),
            intervals(
                "v32_second",
                z.p0,
                [0.05, 0.10, 0.15],
                ["<=5%", "5-10%", "10-15%", ">15%"],
            ),
            intervals(
                "idm_vs_field",
                z.idm_vs_field,
                [-5, 0, 5],
                ["<=-5", "-5..0", "0..5", ">5"],
            ),
            intervals(
                "last_rank",
                z.previous_finish_order,
                [1, 2, 5, 9],
                ["1", "2", "3-5", "6-9", "10+"],
            ),
            intervals(
                "interval", z.previous_days_ago, [28, 84], ["<=28", "29-84", "85+"]
            ),
            intervals(
                "early",
                z.form_early_pos_frac_mean3,
                [0.25, 0.5],
                ["<=.25", ".25..5", ">.5"],
            ),
            intervals(
                "finish_gain",
                z.form_finish_gain_frac_mean3,
                [-0.10, 0.10],
                ["<=-.1", "-.1..1", ">.1"],
            ),
            intervals(
                "time_gap", z.form_time_gap_km_mean3, [0.5, 1], ["<=.5", ".5..1", ">1"]
            ),
            intervals(
                "last3f",
                z.form_last3f_frac_mean3,
                [0.33, 0.67],
                ["<=.33", ".33..67", ">.67"],
            ),
            intervals("near_misses", z.form_near_misses, [0, 1], ["0", "1", "2+"]),
            intervals(
                "support", z.form_all_top2_support, [0, 1], ["none", "low", "high"]
            ),
            intervals("prior_top2_shift", z.v32_top2 - z.v30_top2, [0], ["<=0", ">0"]),
            intervals(
                "horse_number",
                z.horse_number / z.field_size,
                [1 / 3, 2 / 3],
                ["inside", "middle", "outside"],
            ),
        ]
    )
    # Validate useful joint segments without market information.
    keys["second_and_idm"] = keys["v32_second"] + "__" + keys["idm_vs_field"]
    keys["win20"] = pd.Series(np.where(z.v32_win > 0.2, ">20%", "<=20%"), index=z.index)
    return keys


def explain(z):
    """Decompose a field-balanced change via the secant of each runner's logit."""
    params = c.read(fit.OUT / "fits.json")["folds"]
    frames = []
    for period, g in z[z.field_size.ge(8)].groupby("period"):
        when = period[:4] + ("-01-01" if period.endswith("1") else "-07-01")
        model = params[when]["model"]
        x, offset, room = fit.second_design(g)
        raw = fit.up.matrix(x, model) * model["weights"]
        change = g["shift"].to_numpy()
        # Recover the offset shift after field balancing from the saved 30% mixture.
        p0 = g.p0.to_numpy()
        delta = fit.up.odds((p0 + change / 0.30) / room) - offset
        w = change / delta
        assert w.min() > 0
        factors = pd.DataFrame(raw, index=g.index, columns=["intercept"] + list(x))
        sums = factors.mul(w, axis=0).groupby(g.race_id).transform("sum")
        den = pd.Series(w, index=g.index).groupby(g.race_id).transform("sum")
        parts = (factors - sums.div(den, axis=0)).mul(w, axis=0)
        np.testing.assert_allclose(parts.sum(axis=1), change, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            parts.groupby(g.race_id).sum(), 0, atol=1e-12, rtol=0
        )
        frames.append(parts)
    return pd.concat(frames).reindex(z.index, fill_value=0)


def cuts(z):
    for tag, scope in [
        ("early", z.period < "2025H2"),
        ("late", z.period >= "2025H2"),
        *[(k, z.period.eq(k)) for k in sorted(z.period.unique())],
    ]:
        for name, mask in [
            ("all", z.group.notna()),
            ("higher", z.group.eq(1)),
            ("lower", z.group.eq(-1)),
        ]:
            total = int((scope & mask).sum())
            for direction, sign in [
                ("all", z.group.notna()),
                ("up", z["shift"] > 0),
                ("down", z["shift"] < 0),
            ]:
                yield tag, name, direction, total, scope & mask & sign


def summary(z, parts):
    keys = features(z)
    stats = []
    attr = []
    for period, market, direction, total, mask in cuts(z):
        q = z[mask]
        common = dict(period=period, market=market, direction=direction)
        attr.append(
            dict(
                **common,
                n=len(q),
                shift_pp=q["shift"].mean() * 100,
                **(parts[mask].mean() * 100).to_dict(),
            )
        )
        for key, by in keys.items():
            table = q.groupby(by).agg(
                n=("p1", "size"),
                races=("race_id", "nunique"),
                hits=("y", "sum"),
                actual=("y", "mean"),
                v32=("p0", "mean"),
                specialist=("p1", "mean"),
                excess=("err", "mean"),
                top2_excess=("toperr", "mean"),
                shift=("shift", "mean"),
                mass=("shift", "sum"),
                second_brier_delta=("brier2", "mean"),
                top2_brier_delta=("briert", "mean"),
            )
            table["market_shift_pp"] = table.mass / total * 100
            stats.append(
                table.rename_axis("band").reset_index().assign(feature=key, **common)
            )
    return pd.concat(stats, ignore_index=True), pd.DataFrame(attr)


def intervals(z):
    # Cluster by date. Estimates are descriptive, unadjusted for the subgroup search.
    keys = features(z)
    rows = []
    for scope in ("early", "late"):
        dates = z.race_date[(z.period < "2025H2") == (scope == "early")].unique()
        draws = np.random.default_rng(45821).multinomial(
            len(dates), np.full(len(dates), 1 / len(dates)), size=4000
        )
        for m, mask in [("all", z.group.notna()), ("higher", z.group.eq(1))]:
            for name, band in [
                ("total", "all"),
                ("v32_second", "10-15%"),
                ("second_and_idm", "10-15%__0..5"),
                ("v32_second", ">15%"),
                ("v32_win", "10-20%"),
                ("v32_win", ">20%"),
                ("idm_vs_field", "0..5"),
                ("time_gap", "<=.5"),
                ("field", "15+"),
                ("v32_rank", "2-3"),
            ]:
                data = z[mask & keys[name].eq(band) & z["shift"].gt(0)]
                g = (
                    data.groupby("race_date")
                    .agg(
                        n=("p1", "size"),
                        err=("err", "sum"),
                        second=("brier2", "sum"),
                        top2=("briert", "sum"),
                    )
                    .reindex(dates, fill_value=0)
                )
                a = draws @ g.to_numpy(float)
                vals = a[:, 1:] / a[:, 0, None]
                for j, col in enumerate(g.columns[1:]):
                    lo, hi = np.quantile(vals[:, j], [0.025, 0.975])
                    rows.append(
                        dict(
                            period=scope,
                            market=m,
                            feature=name,
                            band=band,
                            metric=col,
                            n=g.n.sum(),
                            value=g[col].sum() / g.n.sum(),
                            lo=lo,
                            hi=hi,
                        )
                    )
    return pd.DataFrame(rows)


def drift(z):
    """Apply each prior (18 months older) fit to the later half's identical field."""
    folds = c.read(fit.OUT / "fits.json")["folds"]
    early, late = np.split(np.array(sorted(z.period.unique())), 2)
    old = []
    for p, q in zip(early, late, strict=True):
        key = p[:4] + ("-01-01" if p.endswith("1") else "-07-01")
        feed = z[z.period.eq(q)][K + fit.EXTRA + fit.V32 + fit.V30]
        pred = fit.predict_second(feed, folds[key]["model"])
        old.append(pd.Series(pred[:, 1] - feed.v32_top2.to_numpy(), index=feed.index))
    baseline = pd.concat(old)
    rows = []
    for direction, sel in [("higher", z.group.eq(1)), ("lower", z.group.eq(-1))]:
        for i in range(4):
            x = z.loc[sel & (z.period.isin(early) if i == 3 else z.period.eq(early[i]))]
            y = z.loc[sel & (z.period.isin(late) if i == 3 else z.period.eq(late[i]))]
            a = 100 * x["shift"].mean()
            b = 100 * baseline.loc[y.index].mean()
            d = 100 * y["shift"].mean()
            rows.append(
                dict(
                    market=direction,
                    period="late" if i == 3 else late[i],
                    original_early_pp=a,
                    early_fit_late_inputs_pp=b,
                    original_late_pp=d,
                    input_shift_pp=b - a,
                    refit_shift_pp=d - b,
                )
            )
    return pd.DataFrame(rows)


def main():
    z, sha = load()
    stats, attr = summary(z, explain(z))
    checks = intervals(z)
    OUT.mkdir(exist_ok=True)
    by = stats[
        (stats.feature == "total")
        & (stats.direction == "all")
        & stats.period.str.contains("H")
    ].pivot(index="period", columns="market", values="market_shift_pp")
    delta = pd.read_csv(original.DOC)
    x = delta.query("arm=='second' and cohort=='v32'").set_index("period")
    np.testing.assert_allclose(
        (by.higher - by.lower) / 6,
        x.loc[by.index, "market_pp_delta"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(by["all"], 0, rtol=0, atol=1e-12)
    files = {}
    for frame, path in [
        (stats, DOC),
        (drift(z), DOC.with_name("dirt-second-drift.csv")),
        (attr, DOC.with_name("dirt-second-attribution.csv")),
        (checks, DOC.with_name("dirt-second-intervals.csv")),
    ]:
        frame.to_csv(path, index=False, float_format="%.11g")
        files[path.name] = c.file_sha(path)
    c.write(
        OUT / "diagnosis.json",
        c.seal(
            dict(scores=sha, code=c.file_sha(Path(__file__)), files=files),
            "diagnosis_sha",
        ),
    )
    print(files)


if __name__ == "__main__":
    main()
