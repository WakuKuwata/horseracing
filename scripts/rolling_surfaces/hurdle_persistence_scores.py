"""Compare sealed forecasts on the same fields and market cohorts as the previous study."""

import numpy as np
import pandas as pd
from . import hurdle_persistence as p
from .hurdle_transition_scores import rs, SCOPES, market

OUT, t, c, n = p.OUT, p.t, p.c, p.n


def persistence(aux):
    tables = []
    for pop, frame in aux.groupby("population"):
        for scope, (start, stop) in dict(SCOPES, pooled=("2018", "2027")).items():
            a = frame.loc[frame.race_date.between(start, stop, inclusive="left")]
            groups = {
                "all": np.ones(len(a), bool),
                "shorter": a.metres.lt(0),
                "longer": a.metres.gt(0),
                "same_trip": a.metres.eq(0),
                "same_track": a.same_track.eq(1),
                "different_track": a.same_track.eq(0),
                "same_rider": a.same_rider.eq(1),
                "three_rides": a.three_rides.eq(1),
                "different_rider": a.same_rider.eq(0),
                "up_to_21": a.days.le(21),
                "22_to_42": a.days.between(22, 42),
                "43_to_84": a.days.between(43, 84),
                "over_84": a.days.gt(84),
            }
            for key, mask in groups.items():
                b = a.loc[mask]
                stats = {k: ((b[k] - b.retained) ** 2).mean() for k in p.AUX}
                tables.append(
                    dict(
                        population=pop,
                        scope=scope,
                        condition=key,
                        starters=len(b),
                        retained=int(b.retained.sum()),
                        rate=b.retained.mean(),
                        **stats,
                        interaction_delta=stats["full"] - stats["add"],
                        full_minus_base=stats["full"] - stats["base"],
                    )
                )
    return pd.DataFrame(tables)


def targeted(rows, profile, pop):
    active = p.eligible(profile, pop)
    for label, mask in {
        "two": active,
        "grew": active & profile.grew.eq(1),
        "others": ~active,
    }.items():
        subset = rows.loc[mask]
        for key in n.EVENTS:
            base = subset["base_" + key].to_numpy(float)
            pred = subset["new_" + key].to_numpy(float)
            fact = subset[key].to_numpy(float)
            yield dict(
                segment=label,
                metric=key,
                rows=len(subset),
                races=subset.race_id.nunique(),
                actual=fact.sum(),
                expected=base.sum(),
                new=pred.sum(),
                bias_delta_pp=100
                * (abs((pred - fact).mean()) - abs((base - fact).mean())),
                brier_delta=((pred - fact) ** 2 - (base - fact) ** 2).mean(),
                nll_contribution=np.log(base[fact == 1] / pred[fact == 1]).sum()
                / rows.race_id.nunique()
                if key == "win"
                else None,
            )


def run():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert report["odds_invariant"] and report["code"] == c.file_sha(p.__file__)
    assert report["inputs"] == c.file_sha(OUT / "inputs.json")
    source = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert source["plan"] == p.inp.PLAN == c.read(OUT / "plan.json")
    assert source["sha"] == c.file_sha(OUT / "panel.parquet")
    assert all(
        c.file_sha(OUT / (k + ".parquet")) == v for k, v in report["files"].items()
    )
    assert report["aux"] == c.file_sha(OUT / "retention.parquet")
    aux = persistence(pd.read_parquet(OUT / "retention.parquet"))
    panel = pd.read_parquet(OUT / "panel.parquet")
    old = c.sealed(c.read(t.OUT / "evaluation.json"), "evaluation_sha")
    assert old["archive_prices"] == c.file_sha(t.OUT / "archive-market.json")
    archive = c.sealed(c.read(t.OUT / "archive-market.json"), "price_sha")
    assert archive["sha"] == c.file_sha(t.OUT / "archive-market.parquet")
    assert old["recent_prices"] == c.file_sha(market.OUT / "market.parquet")
    prices = pd.concat(
        [
            pd.read_parquet(t.OUT / "archive-market.parquet"),
            pd.read_parquet(market.OUT / "market.parquet"),
        ],
        ignore_index=True,
    )
    forecasts = {
        name: pd.read_parquet(OUT / (name + ".parquet")) for name in report["files"]
    }
    data, segments, summary = [], [], {}
    for scope, (start, stop) in SCOPES.items():
        target = panel.loc[
            panel.race_date.between(start, stop, inclusive="left")
        ].reset_index(drop=True)
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        summary[scope] = {}
        for name, z in forecasts.items():
            pop, method = name.split("_", 1)
            rows = z.loc[
                z.race_date.between(start, stop, inclusive="left")
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(rows[n.K], target[n.K], check_exact=True)
            details, records = rs.measure(name, rows, prices, frozen, True)
            summary[scope][name] = details
            data.append(
                pd.DataFrame(records).assign(scope=scope, population=pop, method=method)
            )
            groups = pd.DataFrame(targeted(rows, target, pop))
            np.testing.assert_allclose(
                groups.query(
                    "metric=='win' and segment!='grew'"
                ).nll_contribution.sum(),
                details["all"]["proper"]["corrected"]["win"]["candidate_minus_control"],
                atol=1e-12,
                rtol=0,
            )
            segments.append(groups.assign(scope=scope, model=name))
    scores = pd.concat(data, ignore_index=True)
    keys = ["scope", "population", "period", "metric"]
    for method in ("growth", "add"):
        control = scores.loc[scores.method.eq(method), keys + ["new"]].rename(
            columns={"new": method}
        )
        scores = scores.merge(control, on=keys, validate="many_to_one")
        scores["vs_" + method] = scores.new - scores[method]
    prior = pd.read_csv(t.OUT / "metrics.csv")
    assert old["files"]["metrics"] == c.file_sha(t.OUT / "metrics.csv")
    keys = ["scope", "period", "metric"]
    pd.testing.assert_frame_equal(
        scores.query("model=='lower_legacy'")
        .set_index(keys)
        .sort_index()[["base", "new"]],
        prior.query("model=='combined'").set_index(keys).sort_index()[["base", "new"]],
        rtol=0,
        atol=1e-12,
    )
    decisions = []
    for name, group in scores.loc[scores.period.eq("all")].groupby("model"):
        assert len(group) == 16 and group.delta.notna().all()
        passing = group.groupby("scope").delta.max().lt(0)
        main = group.loc[group.scope.eq("main")]
        decisions.append(
            dict(
                model=name,
                **passing.to_dict(),
                **main.set_index("metric").delta.to_dict(),
                all_improved=int(group.delta.lt(0).sum()),
                beats_add_main=main.vs_add.lt(0).all(),
                eligible=passing.all(),
            )
        )
    files = {}
    for name, table in dict(
        metrics=scores,
        decisions=pd.DataFrame(decisions),
        segments=pd.concat(segments, ignore_index=True),
        retention=aux,
    ).items():
        path = OUT / (name + ".csv")
        table.to_csv(path, index=False)
        files[name] = c.file_sha(path)
        dest = c.ROOT / "docs/research" / ("hurdle-persistence-" + name + ".csv")
        dest.write_bytes(path.read_bytes())
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                metrics=summary,
                files=files,
                archive_prices=archive["sha"],
                recent_prices=old["recent_prices"],
                training=c.file_sha(OUT / "report.json"),
                code=c.file_sha(__file__),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    run()
