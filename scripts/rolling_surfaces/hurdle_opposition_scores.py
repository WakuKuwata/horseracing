"""Post-forecast comparison on fixed market groups, fields, and class segments."""

import numpy as np
import pandas as pd
from . import hurdle_opposition as model
from . import hurdle_persistence_scores as prior

OUT, c, n, t, rs = model.OUT, model.c, model.n, model.t, prior.rs


def cohorts(rows, card, pop):
    active = model.prev.eligible(card, pop)
    for label, mask in dict(
        two=active,
        maiden=active & card.op.eq(0),
        open=active & card.op.eq(1),
        promoted=active & card.promoted.eq(1),
        others=~active,
    ).items():
        part = rows.loc[mask]
        for k in n.EVENTS:
            a, b, y = (
                part[prefix + k].to_numpy(float) for prefix in ("base_", "new_", "")
            )
            yield dict(
                segment=label,
                metric=k,
                rows=len(y),
                races=part.race_id.nunique(),
                actual=y.sum(),
                base=a.sum(),
                new=b.sum(),
                bias_delta_pp=100 * (abs((b - y).mean()) - abs((a - y).mean())),
                brier_delta=((y - b) ** 2 - (y - a) ** 2).mean(),
                nll=np.log(a[y == 1] / b[y == 1]).sum() / rows.race_id.nunique()
                if k == "win"
                else None,
            )


def run():
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert report["code"] == c.file_sha(model.__file__) and report["odds_invariant"]
    assert report["inputs"] == c.file_sha(OUT / "inputs.json")
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["plan"] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert proof["sha"] == c.file_sha(OUT / "panel.parquet")
    assert all(
        v == c.file_sha(OUT / (k + ".parquet")) for k, v in report["files"].items()
    )
    panel = pd.read_parquet(OUT / "panel.parquet")
    previous = c.sealed(c.read(model.prev.OUT / "evaluation.json"), "evaluation_sha")
    paths = [t.OUT / "archive-market.parquet", prior.market.OUT / "market.parquet"]
    assert [c.file_sha(path) for path in paths] == [
        previous["archive_prices"],
        previous["recent_prices"],
    ]
    prices = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    metrics, groups, details, counts = [], [], {}, []
    frames = {k: pd.read_parquet(OUT / (k + ".parquet")) for k in report["files"]}
    for scope, (start, end) in prior.SCOPES.items():
        details[scope] = {}
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        card = panel.loc[
            panel.race_date.between(start, end, inclusive="left")
        ].reset_index(drop=True)
        for pop in model.inp.PLAN["populations"]:
            selected = card.loc[model.prev.eligible(card, pop)]
            counts.append(
                dict(
                    scope=scope,
                    population=pop,
                    races=card.race_id.nunique(),
                    rows=len(card),
                    market=frozen.race_id.nunique(),
                    target=len(selected),
                    open=int(selected.op.sum()),
                    promoted=int(selected.promoted.sum()),
                    beaten=int(selected.beat_count.sum()),
                    observed=int(selected.observed_count.sum()),
                    supported=selected.beaten_next.count(),
                    timed=selected.speed_trend.count(),
                    par=selected.par_trend.count(),
                )
            )
        for name, frame in frames.items():
            pop, method = name.split("_", 1)
            rows = frame.loc[
                frame.race_date.between(start, end, inclusive="left")
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(rows[n.K], card[n.K], check_exact=True)
            info, records = rs.measure(name, rows, prices, frozen, True)
            details[scope][name] = info
            metrics.append(
                pd.DataFrame(records).assign(population=pop, scope=scope, method=method)
            )
            cuts = pd.DataFrame(cohorts(rows, card, pop))
            np.testing.assert_allclose(
                cuts.loc[cuts.segment.isin(["two", "others"]), "nll"].sum(),
                info["all"]["proper"]["corrected"]["win"]["candidate_minus_control"],
                atol=1e-12,
                rtol=0,
            )
            groups.append(cuts.assign(scope=scope, model=name))
    data = pd.concat(metrics, ignore_index=True)
    keys = ["scope", "population", "metric", "period"]
    for method in ["core", "separate", "joint"]:
        ref = data.loc[data.method.eq(method), keys + ["new"]].rename(
            columns={"new": method}
        )
        data = data.merge(ref, on=keys, validate="many_to_one")
        data["vs_" + method] = data.new - data[method]
    decisions = []
    for name, part in data.groupby("model"):
        summary = part.loc[part.period.eq("all")]
        assert len(summary) == 16 and summary.delta.notna().all()
        passing = summary.groupby("scope").delta.max().lt(0)
        last = part.loc[part.period.eq("latest_year")]
        assert len(last) == 4
        decisions.append(
            dict(
                model=name,
                **passing.to_dict(),
                improved=int(summary.delta.lt(0).sum()),
                **summary.loc[summary.scope.eq("main")]
                .set_index("metric")
                .delta.to_dict(),
                latest=last.delta.lt(0).all(),
                eligible=passing.all(),
            )
        )
    files = {}
    for key, table in dict(
        metrics=data,
        segments=pd.concat(groups, ignore_index=True),
        decisions=pd.DataFrame(decisions),
        counts=pd.DataFrame(counts),
    ).items():
        path = OUT / (key + ".csv")
        table.to_csv(path, index=False)
        files[key] = c.file_sha(path)
        (c.ROOT / "docs/research" / ("hurdle-opposition-" + key + ".csv")).write_bytes(
            path.read_bytes()
        )
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                files=files,
                code=c.file_sha(__file__),
                training=c.file_sha(OUT / "report.json"),
                prices=[c.file_sha(path) for path in paths],
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    run()
