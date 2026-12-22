"""Use market prices only after sealing the complete prediction panel."""

import pandas as pd
import numpy as np
from . import hurdle_novice as n
from . import hurdle_three_scores as hs

OUT, c, K, rs = n.OUT, n.c, n.K, hs.scorer


def segments(z):
    upper = z.jump_starts.between(1, 2) & ~z.target
    same = upper.groupby(z.race_id).transform("any")
    for period, part in rs.slices(z):
        for label, sel in dict(
            target=z.target,
            with_higher=z.target & same,
            without_higher=z.target & ~same,
            one=z.target & z.jump_starts.eq(1),
            two=z.target & z.jump_starts.eq(2),
            rest=~z.target,
            high=upper,
            first=z.jump_starts.eq(0),
            veteran=z.jump_starts.ge(3),
        ).items():
            frame = part.loc[sel.loc[part.index]]
            for k in n.EVENTS:
                b = frame["base_" + k].to_numpy(float)
                a = frame["new_" + k].to_numpy(float)
                y = frame[k].to_numpy(float)
                yield dict(
                    period=period,
                    segment=label,
                    metric=k,
                    runners=len(frame),
                    races=frame.race_id.nunique(),
                    actual=y.sum(),
                    current=b.sum(),
                    candidate=a.sum(),
                    bias_pp=(a - y).mean() * 100,
                    abs_bias_change_pp=(abs((a - y).mean()) - abs((b - y).mean()))
                    * 100,
                    brier_delta=((a - y) ** 2 - (b - y) ** 2).mean(),
                    nll_contribution=np.log(b[y == 1] / a[y == 1]).sum()
                    / part.race_id.nunique()
                    if k == "win"
                    else None,
                )


def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert (
        proof["inputs"] == c.file_sha(OUT / "inputs.json") and inputs["plan"] == n.PLAN
    )
    assert proof["odds_invariant"] and inputs["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    assert all(
        proof["files"][name] == c.file_sha(OUT / (name + ".parquet"))
        for name in n.MODELS
    )
    panel = pd.read_parquet(OUT / "panel.parquet")
    profile = panel.loc[panel.race_date.ge("2024")].reset_index(drop=True)
    source = c.sealed(c.read(hs.s.OUT / "evaluation.json"), "evaluation_sha")
    path = rs.score.OUT / "market/market.parquet"
    groups = rs.score.OUT / "hurdle/main-groups.parquet"
    assert source["prices"] == c.file_sha(path) and source["cohort"] == c.file_sha(
        groups
    )
    prices, cohorts = pd.read_parquet(path), pd.read_parquet(groups)
    data, spans, sub, detail = [], [], [], {}
    for name in n.MODELS:
        z = pd.read_parquet(OUT / (name + ".parquet"))
        pd.testing.assert_frame_equal(
            z[K], profile[K], check_dtype=False, check_exact=True
        )
        detail[name], stats = rs.measure(name, z, prices, cohorts, True)
        _, marked = rs.cohorts_for(z, prices, cohorts, True)
        spans.append(pd.DataFrame(rs.vs.sliced(z, marked)).assign(model=name))
        data.extend(stats)
        frame = z.join(profile[["jump_starts", "target"]])
        summary = pd.DataFrame(segments(frame)).assign(model=name)
        for period, block in summary.loc[
            summary.metric.eq("win") & summary.segment.isin(["target", "rest"])
        ].groupby("period"):
            expected = detail[name][period]["proper"]["corrected"]["win"][
                "candidate_minus_control"
            ]
            np.testing.assert_allclose(
                block.nll_contribution.sum(), expected, atol=1e-12, rtol=0
            )
        sub.append(summary)
    metrics = pd.DataFrame(data)
    targets = pd.concat(sub, ignore_index=True)
    spans = pd.concat(spans, ignore_index=True)
    results = []
    for name in n.MODELS:
        line = metrics.loc[metrics.model.eq(name)]
        main = line.loc[line.period.eq("all")].set_index("metric").delta.to_dict()
        lower = targets.loc[
            targets.model.eq(name)
            & targets.segment.eq("target")
            & targets.metric.eq("win")
            & targets.period.eq("all")
        ].iloc[0]
        results.append(
            dict(
                model=name,
                **main,
                expected=lower.candidate,
                window_count=int(spans.loc[spans.model.eq(name)].all_four.sum()),
                eligible=bool(
                    max(main.values()) < 0
                    and line.loc[line.period.str.fullmatch(r"\d{4}")].delta.lt(0).all()
                    and lower.abs_bias_change_pp < 0
                ),
            )
        )
    summary = pd.DataFrame(results)
    print(summary.to_string(index=False))
    files = {}
    for name, df in {
        "metrics": metrics,
        "groups": targets,
        "windows": spans,
        "decisions": summary,
    }.items():
        path = OUT / (name + ".csv")
        df.to_csv(path, index=False)
        files[name] = c.file_sha(path)
        if name in ("metrics", "groups"):
            (c.ROOT / "docs/research" / ("hurdle-novice-" + name + ".csv")).write_bytes(
                path.read_bytes()
            )
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                scores=detail,
                files=files,
                code=c.file_sha(__file__),
                training=c.file_sha(OUT / "report.json"),
                prices=source["prices"],
                cohort=source["cohort"],
                deployment_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    run()
