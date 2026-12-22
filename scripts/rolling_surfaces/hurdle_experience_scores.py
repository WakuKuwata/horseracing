"""Score sealed specialist forecasts on identical fields and incumbent market groups."""

import numpy as np
import pandas as pd
from . import hurdle_experience as exp
from . import hurdle_novice_scores as prev

OUT, c, n, rs = exp.OUT, exp.c, exp.n, prev.rs


def decisions(metrics, groups, windows):
    rows = []
    for name, lines in metrics.groupby("model", sort=False):
        scores = lines.loc[lines.period.eq("all")].pivot(
            index="scope", columns="metric", values="delta"
        )
        main = lines.loc[lines.scope.eq("main")]
        by_year = main.loc[main.period.str.fullmatch(r"\d{4}")]
        assert (
            len(by_year) == 12 and scores.shape == (2, 4) and scores.notna().all().all()
        )
        target = groups.loc[
            (groups.model == name) & (groups.period == "all") & (groups.metric == "win")
        ].set_index(["scope", "segment"])
        primary = (
            scores.loc["main"].lt(0).all()
            and by_year.delta.lt(0).all()
            and target.loc[("main", "target"), "abs_bias_change_pp"] < 0
        )
        early = (
            scores.loc["early"].lt(0).all()
            and target.loc[("early", "target"), "abs_bias_change_pp"] <= 0
        )
        rows.append(
            dict(
                model=name,
                **scores.loc["main"].to_dict(),
                win_one=target.loc[("main", "one"), "candidate"],
                win_two=target.loc[("main", "two"), "candidate"],
                year_failures=int(by_year.delta.ge(0).sum()),
                latest=main.loc[main.period.eq("latest_year")].delta.lt(0).all(),
                windows=int(windows.loc[windows.model.eq(name)].all_four.sum()),
                primary=primary,
                early=early,
                eligible=primary and early,
                **{"early_" + k: v for k, v in scores.loc["early"].items()},
                early_bias_pp=target.loc[("early", "target"), "abs_bias_change_pp"],
            )
        )
    return pd.DataFrame(rows)


def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["plan"] == exp.PLAN == c.read(OUT / "plan.json")
    assert proof["odds_invariant"] and proof["code"] == c.file_sha(exp.__file__)
    assert proof["profile"] == c.file_sha(OUT / "profile.parquet")
    assert set(exp.ARMS) == set(proof["files"])
    assert all(
        sha == c.file_sha(OUT / (name + ".parquet"))
        for name, sha in proof["files"].items()
    )
    profile = pd.read_parquet(OUT / "profile.parquet")
    sources = {
        "main": c.sealed(c.read(n.OUT / "evaluation.json"), "evaluation_sha"),
        "early": c.sealed(c.read(n.OUT / "early/report.json"), "report_sha"),
    }
    path = rs.score.OUT / "market/market.parquet"
    assert sources["main"]["prices"] == sources["early"]["prices"] == c.file_sha(path)
    prices = pd.read_parquet(path)
    data, sub, spans, detail = [], [], [], {}
    for scope, source in sources.items():
        group = exp.h.OUT / (scope + "-groups.parquet")
        assert source["cohort"] == c.file_sha(group)
        cohorts = pd.read_parquet(group)
        mask = profile.race_date.ge("2024").eq(scope == "main")
        ref = profile.loc[mask].reset_index(drop=True)
        detail[scope] = {}
        for name in exp.ARMS:
            z = (
                pd.read_parquet(OUT / (name + ".parquet"))
                .loc[mask]
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(z[n.K], ref[n.K], check_exact=True)
            detail[scope][name], records = rs.measure(name, z, prices, cohorts, True)
            data.append(pd.DataFrame(records).assign(scope=scope))
            if scope == "main":
                _, marked = rs.cohorts_for(z, prices, cohorts, True)
                spans.append(pd.DataFrame(rs.vs.sliced(z, marked)).assign(model=name))
            summary = pd.DataFrame(
                prev.segments(z.join(ref[["jump_starts", "target"]]))
            ).assign(scope=scope, model=name)
            for period, block in summary.loc[
                summary.metric.eq("win") & summary.segment.isin(["target", "rest"])
            ].groupby("period"):
                expected = detail[scope][name][period]["proper"]["corrected"]["win"][
                    "candidate_minus_control"
                ]
                np.testing.assert_allclose(
                    block.nll_contribution.sum(), expected, atol=1e-12, rtol=0
                )
            sub.append(summary)
    metrics, groups, windows = [
        pd.concat(items, ignore_index=True) for items in (data, sub, spans)
    ]
    keys = ["scope", "period", "metric"]
    prior = metrics.loc[metrics.model.eq("pooled_growth_full"), keys + ["new"]].rename(
        columns={"new": "previous_growth"}
    )
    metrics = metrics.merge(prior, on=keys, validate="many_to_one")
    metrics["delta_vs_growth"] = metrics.new - metrics.previous_growth
    summary = decisions(metrics, groups, windows)
    files = {}
    for name, df in dict(
        metrics=metrics, groups=groups, windows=windows, decisions=summary
    ).items():
        path = OUT / (name + ".csv")
        df.to_csv(path, index=False)
        files[name] = c.file_sha(path)
        if name != "windows":
            if name == "groups":
                df = df.loc[
                    df.segment.isin(["one", "two", "target", "rest"])
                    & df.period.eq("all")
                ]
            df.to_csv(
                c.ROOT / "docs/research" / ("hurdle-experience-" + name + ".csv"),
                index=False,
            )
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                scores=detail,
                files=files,
                code=c.file_sha(__file__),
                training=c.file_sha(OUT / "report.json"),
                prices=sources["main"]["prices"],
                cohorts={k: v["cohort"] for k, v in sources.items()},
                deployment_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(summary[["model", "primary", "early", "eligible"]].to_string(index=False))


if __name__ == "__main__":
    run()
