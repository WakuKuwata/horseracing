"""Evaluate separately trained heads after sealing all time-only projections."""

import numpy as np
import pandas as pd

from . import hurdle_clock as model
from . import hurdle_opposition_scores as previous

OUT, n, c, t, rs = model.OUT, model.n, model.c, model.t, previous.rs
prior = previous.prior


def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(model.__file__) and proof["odds_invariant"]
    assert proof["inputs"] == c.file_sha(OUT / "inputs.json")
    inputs = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert inputs["plan"] == model.inp.PLAN == c.read(OUT / "plan.json")
    assert inputs["sha"] == c.file_sha(OUT / "panel.parquet")
    assert all(
        c.file_sha(OUT / (name + ".parquet")) == v for name, v in proof["files"].items()
    )
    old = c.sealed(c.read(previous.OUT / "evaluation.json"), "evaluation_sha")
    paths = [t.OUT / "archive-market.parquet", prior.market.OUT / "market.parquet"]
    assert [c.file_sha(path) for path in paths] == old["prices"]
    prices = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    panel = pd.read_parquet(OUT / "panel.parquet")
    data, segments, market, details, counts = [], [], [], {}, []
    frames = {key: pd.read_parquet(OUT / (key + ".parquet")) for key in proof["files"]}
    for scope, (start, end) in prior.SCOPES.items():
        card = panel.loc[
            panel.race_date.between(start, end, inclusive="left")
        ].reset_index(drop=True)
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        details[scope] = {}
        for pop in model.inp.PLAN["populations"]:
            selected = card.loc[model.prev.eligible(card, pop)]
            counts.append(
                dict(
                    scope=scope,
                    population=pop,
                    races=card.race_id.nunique(),
                    runners=len(card),
                    market_races=frozen.race_id.nunique(),
                    target=len(selected),
                    both=int(selected.support.eq(2).sum()),
                    par_pair=selected.adj_change.count(),
                    pace=selected.tempo_mean.count(),
                    course=selected.route_speed.count(),
                )
            )
        for name, frame in frames.items():
            pop, method = name.split("_", 1)
            z = frame.loc[
                frame.race_date.between(start, end, inclusive="left")
            ].reset_index(drop=True)
            pd.testing.assert_frame_equal(z[n.K], card[n.K], check_exact=True)
            results, records = rs.measure(name, z, prices, frozen, True)
            details[scope][name] = results
            data.append(
                pd.DataFrame(records).assign(population=pop, method=method, scope=scope)
            )
            cuts = pd.DataFrame(previous.cohorts(z, card, pop))
            segments.append(cuts.assign(model=name, scope=scope))
            np.testing.assert_allclose(
                cuts.query("segment in ['two','others']").nll.sum(),
                results["all"]["proper"]["corrected"]["win"]["candidate_minus_control"],
                atol=1e-12,
                rtol=0,
            )
            for label in ("model_higher", "model_lower"):
                group = results["all"]["market"]["corrected"]["groups"][label]
                for head, v in group["heads"].items():
                    market.append(
                        dict(
                            model=name,
                            scope=scope,
                            group=label,
                            metric=head,
                            actual=v["actual"],
                            base=v["control"],
                            new=v["candidate"],
                            delta_pp=v["absolute_calibration_error_delta"] * 100,
                        )
                    )
    scores = pd.concat(data, ignore_index=True)
    keys = ["population", "scope", "period", "metric"]
    for ref in ("independent", "shared"):
        b = scores.loc[scores.method.eq(ref), keys + ["new"]].rename(
            columns={"new": ref}
        )
        scores = scores.merge(b, on=keys, validate="many_to_one")
        scores["vs_" + ref] = scores.new - scores[ref]
    assert old["files"]["metrics"] == c.file_sha(previous.OUT / "metrics.csv")
    old_scores = pd.read_csv(previous.OUT / "metrics.csv")

    def check(frame):
        return frame.set_index(keys).sort_index()[["base", "new", "delta"]]

    pd.testing.assert_frame_equal(
        check(scores.query('method=="shared"')),
        check(old_scores.query('method=="speed"')),
        atol=1e-12,
        rtol=0,
    )
    decisions = []
    for name, part in scores.groupby("model"):
        pooled = part.loc[part.period.eq("all")]
        assert len(pooled) == 16 and pooled.delta.notna().all()
        passing = pooled.groupby("scope").delta.max().lt(0)
        latest = part.loc[part.period.eq("latest_year")]
        assert len(latest) == 4
        primary = pooled.loc[pooled.scope.eq("main")]
        decisions.append(
            dict(
                model=name,
                **passing.to_dict(),
                **primary.set_index("metric").delta.to_dict(),
                improved=int(pooled.delta.lt(0).sum()),
                latest=latest.delta.lt(0).all(),
                eligible=passing.all(),
            )
        )
    files = {}
    for key, df in dict(
        metrics=scores,
        decisions=pd.DataFrame(decisions),
        counts=pd.DataFrame(counts),
        market=pd.DataFrame(market),
        segments=pd.concat(segments, ignore_index=True),
    ).items():
        path = OUT / (key + ".csv")
        df.to_csv(path, index=False)
        (c.ROOT / "docs/research" / ("hurdle-clock-" + key + ".csv")).write_bytes(
            path.read_bytes()
        )
        files[key] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                files=files,
                scores=details,
                prices=old["prices"],
                code=c.file_sha(__file__),
                training=c.file_sha(OUT / "report.json"),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    run()
