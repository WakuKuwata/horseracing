"""Post-hoc diagnostic: refit the lower-IDM group by class, holding all else fixed."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_persistence_scores as score

p, c, n, t = score.p, score.c, score.n, score.t
OUT = p.OUT
METHODS = ["growth", "context", "add", "rider", "spacing", "trip", "full"]


def apply(feed, fits):
    use = p.eligible(feed, "lower")
    base = feed[n.H].to_numpy(float)
    result = {}
    for method in METHODS:
        delta = np.zeros((len(feed), 4))
        for level in (0, 1):
            mask = use & feed.open_race.eq(level)
            fit = fits[str(level)][method]
            delta[mask] = n.matrix(feed.loc[mask], fit)[:, 1:] @ np.asarray(fit["beta"])
        result[method] = n.balance(base, delta, feed.race_id)
    return result


@threadpool_limits.wrap(limits=1)
def run():
    proof = c.sealed(c.read(OUT / "evaluation.json"), "evaluation_sha")
    assert proof["training"] == c.file_sha(OUT / "report.json")
    assert c.sealed(c.read(OUT / "inputs.json"), "input_sha")["sha"] == c.file_sha(
        OUT / "panel.parquet"
    )
    z = pd.read_parquet(OUT / "panel.parquet")
    cards = pd.concat(
        [t.hv.load(folder)[0][n.K + ["open_race"]] for folder in (t.hv.OUT, t.h.OUT)],
        ignore_index=True,
    )
    z = z.merge(cards, on=n.K, how="left", validate="one_to_one")
    assert z.open_race.isin([0, 1]).all()
    mark = z.race_date.map(t.h.study.prior._anchor)
    cols = list(
        dict.fromkeys(
            [
                "race_id",
                "idm",
                "jump_starts",
                "open_race",
                *n.H,
                *sum([p.DESIGNS[k] for k in METHODS], []),
            ]
        )
    )
    folds, output = {}, {k: [] for k in METHODS}
    for day in t.hv.DATES:
        if day.year < 2018:
            continue
        stamp = str(day)
        train = z.loc[
            p.eligible(z, "lower")
            & z.race_date.between(
                str(day.replace(year=day.year - 3)), str(day - t.timedelta(days=8))
            )
        ]
        test = z.loc[mark.eq(day)].reset_index(drop=True)
        fits = folds[stamp] = {}
        for level in (0, 1):
            sub = train.loc[train.open_race.eq(level)]
            assert (
                sub.race_date.max() < stamp <= test.race_date.min()
                and sub.race_date.map(t.h.study.prior._anchor).nunique() == 6
            )
            fits[str(level)] = {
                name: t.fit_two(sub, p.DESIGNS[name]) for name in METHODS
            }
        probe = apply(test[cols].assign(**t.h.PROBE), fits)
        for method, a in apply(test[cols], fits).items():
            np.testing.assert_array_equal(a, probe[method])
            b = test[n.K + n.EVENTS].copy()
            for prefix, v in [("base", test[n.H].to_numpy(float)), ("new", a)]:
                b[[prefix + "_" + k for k in n.EVENTS]] = t.hv.paid(test, v)
            output[method].append(b)
    frames = {k: pd.concat(v, ignore_index=True) for k, v in output.items()}
    files = {}
    for k, b in frames.items():
        path = OUT / ("class_" + k + ".parquet")
        b.to_parquet(path, index=False)
        files[k] = c.file_sha(path)
    c.write(
        OUT / "class-fits.json",
        c.seal(
            dict(
                posthoc=True,
                files=files,
                folds=folds,
                code=c.file_sha(__file__),
                inputs=proof["training"],
            ),
            "fits_sha",
        ),
    )
    assert proof["archive_prices"] == c.file_sha(t.OUT / "archive-market.parquet")
    assert proof["recent_prices"] == c.file_sha(score.market.OUT / "market.parquet")
    prices = pd.concat(
        [
            pd.read_parquet(t.OUT / "archive-market.parquet"),
            pd.read_parquet(score.market.OUT / "market.parquet"),
        ],
        ignore_index=True,
    )
    raw = pd.read_parquet(OUT / "retention.parquet")
    card = raw.loc[raw.population.eq("lower")].merge(
        cards, on=n.K, validate="one_to_one"
    )
    card["population"] = card.open_race.map({1: "open", 0: "maiden"})
    context = score.persistence(card).drop(
        columns=["base", "add", "full", "interaction_delta", "full_minus_base"]
    )
    context.to_csv(
        c.ROOT / "docs/research/hurdle-persistence-class-rates.csv", index=False
    )
    metrics = []
    for scope, (start, end) in score.SCOPES.items():
        frozen = pd.read_parquet(t.OUT / (scope + "-groups.parquet"))
        for method, frame in frames.items():
            rows = frame.loc[
                frame.race_date.between(start, end, inclusive="left")
            ].reset_index(drop=True)
            _, records = score.rs.measure(method, rows, prices, frozen, True)
            metrics.append(pd.DataFrame(records).assign(scope=scope))
    final = pd.concat(metrics, ignore_index=True)
    key = ["scope", "period", "metric", "model"]
    reference = (
        pd.read_csv(OUT / "metrics.csv")
        .query('population=="lower"')
        .rename(columns={"new": "joint"})
    )
    reference["model"] = reference.method
    final = final.merge(
        reference[key + ["joint"]], on=key, validate="one_to_one", how="left"
    )
    assert final.joint.notna().all()
    final["vs_joint"] = final.new - final.joint
    final.to_csv(
        c.ROOT / "docs/research/hurdle-persistence-class-metrics.csv", index=False
    )
    print(
        final.query("period=='all'")
        .pivot(index=["scope", "model"], columns="metric", values="delta")
        .round(7)
    )


if __name__ == "__main__":
    run()
