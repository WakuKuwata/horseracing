"""Post-forecast assessment only. The two market cohorts never enter the models."""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from . import dirt_holdout as fit, flat_podium_score as scoring, recheck_scores as prior

c, OUT, K, EVENTS = fit.c, fit.OUT, fit.K, fit.EVENTS
DOC = c.ROOT / "docs/research/dirt-holdout.csv"
FLAGS = ("all", "2022", "2023")


def dates(d):
    yrs = d.str[:4]
    h1 = d.str[5:7].lt("07")
    yield "all", d.ge("2022")
    for y in ("2022", "2023"):
        yield y, yrs.eq(y)
        yield y + "H1", yrs.eq(y) & h1
        yield y + "H2", yrs.eq(y) & ~h1


def inputs(scope):
    proof = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert proof["plan"] == c.file_sha(OUT / "plan.json")
    path = OUT / (scope + ".parquet")
    assert c.file_sha(path) == proof[scope]["sha"]
    z = pd.read_parquet(path)
    assert z.race_date.is_monotonic_increasing and not z.duplicated(K).any()
    return z


def assess(z, scope, cohort, prices):
    pred = {k: z[fit.cols(k)].to_numpy(float) for k in fit.ARMS}
    rows = z[K + EVENTS].copy()
    rows[["base_" + k for k in EVENTS]] = pred[cohort]
    rows[["new_" + k for k in EVENTS]] = pred[fit.CANDIDATE]
    _, groups = prior.score.observations(rows, prices, "base")
    panel = rows.merge(
        groups[K + ["market_group"]], on=K, how="left", validate="one_to_one"
    )
    assert panel[K].equals(z[K])
    panel["group"] = panel.market_group.map(
        {"model_higher": 1, "model_lower": -1, "near": 0}
    ).fillna(2)
    daily = {k: scoring.daily(panel, p) for k, p in pred.items()}
    unique = z.race_date.drop_duplicates()
    records = []
    for name, sel in dates(unique):
        ix = sel.to_numpy()
        mask = z.race_date.isin(unique[sel])
        n = int(ix.sum())
        q = panel[mask]
        weights = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=scoring.DRAWS
        )
        counts = np.vstack([np.ones(n), weights])
        metrics = {k: scoring.metrics(counts @ vals[ix]) for k, vals in daily.items()}
        meta = dict(
            scope=scope,
            cohort=cohort,
            period=name,
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            higher=q.group.eq(1).sum(),
            lower=q.group.eq(-1).sum(),
            trigger=(
                mask
                & z.field_size.ge(8)
                & z.v30_win.gt(0.2)
                & (z.raw_win.gt(z.v30_win) | z.raw_top2.gt(z.v30_top2))
            ).sum(),
        )
        for ref, arm in combinations(fit.ARMS, 2):
            base, new = metrics[ref], metrics[arm]
            d = new - base
            lo, hi = np.quantile(d[1:], [0.025, 0.975], axis=0)
            record = dict(**meta, ref=ref, arm=arm)
            for k, values in zip(
                scoring.METRICS,
                zip(base[0], new[0], d[0], lo, hi, strict=True),
                strict=True,
            ):
                for label, val in zip(
                    ["base", "new", "delta", "lo", "hi"], values, strict=True
                ):
                    record[k + "_" + label] = val
            records.append(record)
    return records


def decision(df):
    main = df[
        (df.arm == fit.CANDIDATE)
        & df.period.isin(FLAGS)
        & (df.scope == "full")
        & (df.cohort == "v30")
    ]
    versus = main[main.ref == fit.CURRENT]
    prev = main[main.ref == "v30"]
    cols = [k + "_delta" for k in scoring.METRICS]
    assert len(prev) == len(versus) == 3 and versus.place_brier_delta.eq(0).all()
    return bool(
        (prev[cols] < 0).all().all() and (versus[cols[:2] + cols[3:]] < 0).all().all()
    )


def main():
    frames = {scope: inputs(scope) for scope in ("full", "short")}
    pd.testing.assert_frame_equal(
        frames["full"][K + EVENTS], frames["short"][K + EVENTS]
    )
    prices, _, sha = prior.tables()
    records = []
    for scope, z in frames.items():
        for cohort in ("v30", fit.CURRENT):
            records.extend(assess(z, scope, cohort, prices))
    df = pd.DataFrame(records)
    df.to_csv(DOC, index=False)
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                approved=decision(df),
                fits=c.file_sha(OUT / "fits.json"),
                prices=sha,
                code=c.file_sha(Path(__file__)),
                scores=c.file_sha(DOC),
            ),
            "score_sha",
        ),
    )
    view = df[df.period.isin(FLAGS) & df.arm.eq(fit.CANDIDATE) & df.cohort.eq("v30")]
    print(
        view[
            ["scope", "period", "ref", "market_races"]
            + [k for k in df if k.endswith("_delta")]
        ].to_string(index=False)
    )
    print("approval", decision(df))


if __name__ == "__main__":
    main()
