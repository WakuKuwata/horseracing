"""Compare experience-specific IDM rules on fixed v7 disagreement cohorts."""

import numpy as np
import pandas as pd
from .hurdle_three import OUT, s, h, c, METHODS, LABELS, group
from . import recheck_scores as scorer


def segments(rows, profile, table):
    data = rows.merge(profile, on=h.KEYS, validate="one_to_one")
    assert len(data) == len(rows) == 3777
    data["band"] = np.array(LABELS)[group(data.jump_starts.to_numpy(float))]
    data["rank"] = data.groupby("race_id").idm.rank(ascending=False, method="min").le(3)
    for period, z in scorer.slices(data):
        if period not in ("all", "2024", "2025", "2026", "latest_year"):
            continue
        for event in scorer.EVENTS:
            truth = z[event].to_numpy(float)
            b = z["base_" + event].to_numpy(float)
            p = z["new_" + event].to_numpy(float)
            if event == "win":
                delta = np.where(truth, np.log(b / p), 0.0)
                count = truth.sum()
            else:
                delta = (p - truth) ** 2 - (b - truth) ** 2
                count = len(z)
            np.testing.assert_allclose(
                delta.sum() / count,
                table.loc[
                    table.period.eq("main" if period == "all" else period)
                    & table.metric.eq(event),
                    "delta",
                ].item(),
                atol=1e-12,
                rtol=0,
            )
            t = z.assign(
                delta=delta,
                brier=(p - truth) ** 2 - (b - truth) ** 2,
                truth=truth,
                b=b,
                p=p,
            )
            for band, q in t.groupby("band"):
                for key, m in [("all", q), *q.groupby("rank")]:
                    yield dict(
                        period=period,
                        metric=event,
                        starts=band,
                        idm_top3=key,
                        runners=len(m),
                        observed=m.truth.mean(),
                        base=m.b.mean(),
                        new=m.p.mean(),
                        brier_delta=m.brier.mean(),
                        contribution=m.delta.sum() / count,
                    )


def evaluate():
    fit = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert fit["odds_invariant"] and fit["current_and_legacy_verified"]
    ref = c.sealed(c.read(s.OUT / "evaluation.json"), "evaluation_sha")
    price = scorer.score.OUT / "market/market.parquet"
    groupfile = scorer.score.OUT / "hurdle/main-groups.parquet"
    assert c.file_sha(price) == ref["prices"] and c.file_sha(groupfile) == ref["cohort"]
    prices, groups = pd.read_parquet(price), pd.read_parquet(groupfile)
    roster = h.OUT / "cards.parquet"
    source = c.sealed(c.read(h.OUT / "inputs.json"), "input_sha")
    assert (
        source["files"][roster.name] == c.file_sha(roster)
        and source["input_sha"] == fit["inputs"]
    )
    profile = pd.read_parquet(roster, columns=h.KEYS + ["idm", "jump_starts"])
    metrics, windows, stages, cuts, details = [], [], [], [], {}
    for method in METHODS:
        name = method + "_idm"
        details[name] = {}
        for stage in s.STAGES:
            key = name + "_" + stage
            path = OUT / (key + ".parquet")
            assert c.file_sha(path) == fit["files"][key]
            z = pd.read_parquet(path)
            stats, records = scorer.measure(name, z, prices, groups, stage == "v7")
            table = (
                pd.DataFrame(records)
                .rename(columns=dict(first="from_day", last="to_day"))
                .assign(scope="main", stage=stage)
            )
            table["period"] = table.period.replace({"all": "main"})
            _, marked = scorer.cohorts_for(z, prices, groups, stage == "v7")
            scorer.vs.confirm(table, z, marked)
            spans = pd.DataFrame(scorer.vs.sliced(z, marked)).assign(
                model=name, stage=stage
            )
            cuts.append(
                pd.DataFrame(segments(z, profile, table)).assign(
                    model=name, stage=stage
                )
            )
            metrics.append(table)
            windows.append(spans)
            main = table.loc[table.period.eq("main")].set_index("metric").delta
            line = dict(
                model=name,
                stage=stage,
                **main.to_dict(),
                all_improved=bool(main.lt(0).all()),
                every_year=bool(
                    table.loc[table.period.str.fullmatch(r"\d{4}"), "delta"].lt(0).all()
                ),
                improved_windows=int(spans.all_four.sum()),
            )
            stages.append(line)
            stats["main"] = stats.pop("all")
            details[name][stage] = dict(scores=stats, summary=line)
    files = {}
    for name, df in [
        ("metrics", pd.concat(metrics)),
        ("windows", pd.concat(windows)),
        ("stages", pd.DataFrame(stages)),
        ("segments", pd.concat(cuts)),
    ]:
        path = OUT / (name + ".csv")
        df.to_csv(path, index=False)
        files[name] = c.file_sha(path)
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                training=c.file_sha(OUT / "report.json"),
                prices=ref["prices"],
                cohort=ref["cohort"],
                files=files,
                scores=details,
                script_sha=c.file_sha(__file__),
                scorer_sha=c.file_sha(scorer.__file__),
                deployment_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    evaluate()
