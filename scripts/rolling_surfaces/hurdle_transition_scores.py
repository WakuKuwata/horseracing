"""Join historical 10am SED quotes only after sealing all hurdle forecasts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

from . import hurdle_transition as t
from . import market
from .hurdle_novice_scores import segments, rs

OUT, c, n = t.OUT, t.c, t.n
SCOPES = {
    "holdout": ("2018", "2019"),
    "archive": ("2019", "2022"),
    "early": ("2022", "2024"),
    "main": ("2024", "2027"),
}


def old_prices(frame):
    fields = frame.loc[frame.race_date.lt("2022"), n.K + ["win"]].copy()
    fields["uniform"] = 1 / fields.groupby("race_id").win.transform("size")
    with TemporaryDirectory() as tmp:
        tape = Path(tmp).resolve() / "field.parquet"
        fields.to_parquet(tape, index=False)
        source = dict(
            surface="obstacle",
            winner_column="uniform",
            path=str(tape),
            file_sha=c.file_sha(tape),
            until_exclusive="2022-01-01",
        )
        source["from"] = "2018-01-01"
        raw, receipt = market.purchase._calendar([source])
    prices = (
        raw[n.K + ["price"]]
        .rename(columns={"price": "odds10_win"})
        .sort_values(n.K)
        .reset_index(drop=True)
    )
    assert not prices.duplicated(n.K).any() and prices.odds10_win.ge(1).all()
    path = OUT / "archive-market.parquet"
    prices.to_parquet(path, index=False)
    c.write(
        OUT / "archive-market.json",
        c.seal(
            dict(
                receipt=receipt,
                sha=c.file_sha(path),
                source=c.file_sha(market.purchase.__file__),
            ),
            "price_sha",
        ),
    )
    return prices


def compare(data):
    metrics = pd.concat(data, ignore_index=True)
    keys = ["scope", "period", "metric"]
    ref = metrics.loc[metrics.model.eq("only_one"), keys + ["new"]].rename(
        columns={"new": "only_one"}
    )
    metrics = metrics.merge(ref, on=keys, validate="many_to_one")
    metrics["delta_vs_one"] = metrics.new - metrics.only_one
    table = metrics.loc[metrics.period.eq("all")]
    assert len(table) == len(t.ARMS) * len(SCOPES) * 4 and table.delta.notna().all()
    results = []
    for name, part in table.groupby("model", sort=False):
        passing = part.groupby("scope").delta.max().lt(0)
        increment = (
            bool(part.delta_vs_one.lt(0).all()) if name.startswith("one_") else None
        )
        results.append(
            dict(
                model=name,
                **passing.to_dict(),
                improves_on_one=increment,
                eligible=bool(passing.all()) and increment is not False,
            )
        )
    return metrics, pd.DataFrame(results)


def run():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["code"] == c.file_sha(t.__file__) and proof["odds_invariant"]
    assert proof["plan"] == t.PLAN == c.read(OUT / "plan.json")
    assert proof["profile"] == c.file_sha(OUT / "profile.parquet")
    assert set(proof["files"]) == set(t.ARMS)
    assert all(
        sha == c.file_sha(OUT / (key + ".parquet"))
        for key, sha in proof["files"].items()
    )
    profile = pd.read_parquet(OUT / "profile.parquet")
    forecasts = {name: pd.read_parquet(OUT / (name + ".parquet")) for name in t.ARMS}
    ref = forecasts["only_one"]
    shared = n.K + n.EVENTS + ["base_" + k for k in n.EVENTS]
    pd.testing.assert_frame_equal(ref[n.K], profile[n.K], check_exact=True)
    for frame in forecasts.values():
        pd.testing.assert_frame_equal(frame[shared], ref[shared], check_exact=True)
    path = market.OUT / "market.parquet"
    old = c.sealed(c.read(t.prev.OUT / "evaluation.json"), "evaluation_sha")
    assert old["prices"] == c.file_sha(path)
    prices = pd.concat([old_prices(ref), pd.read_parquet(path)], ignore_index=True)
    metrics, groups, details, counts = [], [], {}, []
    for scope, (first, end) in SCOPES.items():
        mask = profile.race_date.between(first, end, inclusive="left")
        card = profile.loc[mask].reset_index(drop=True)
        _, marked = rs.score.observations(
            ref.loc[mask].reset_index(drop=True), prices, "base"
        )
        frozen = marked[n.K + ["market_group"]]
        if scope in ("main", "early"):
            prior = t.h.OUT / (scope + "-groups.parquet")
            assert c.file_sha(prior) == old["cohorts"][scope]
            pd.testing.assert_frame_equal(
                frozen,
                pd.read_parquet(prior)[frozen.columns].reset_index(drop=True),
                check_exact=True,
                check_dtype=False,
            )
        frozen.to_parquet(OUT / (scope + "-groups.parquet"), index=False)
        two = card.loc[card.target & card.jump_starts.eq(2)]
        counts.append(
            dict(
                scope=scope,
                races=card.race_id.nunique(),
                rows=len(card),
                one=int((card.target & card.jump_starts.eq(1)).sum()),
                two=len(two),
                paired=int(two.podium_residual.notna().sum()),
                market_races=frozen.race_id.nunique(),
                market_rows=len(frozen),
                **{k: int(v) for k, v in frozen.market_group.value_counts().items()},
            )
        )
        details[scope] = {}
        for name, frame in forecasts.items():
            rows = frame.loc[mask].reset_index(drop=True)
            info, stats = rs.measure(name, rows, prices, frozen, True)
            details[scope][name] = info
            metrics.append(pd.DataFrame(stats).assign(scope=scope))
            split = pd.DataFrame(
                segments(rows.join(card[["jump_starts", "target"]]))
            ).assign(model=name, scope=scope)
            groups.append(
                split.loc[split.segment.isin(["one", "two", "target", "rest"])]
            )
    metrics, decisions = compare(metrics)
    original = pd.read_csv(c.ROOT / "docs/research/hurdle-experience-attribution.csv")
    key = ["scope", "period", "model", "metric"]

    def baseline(z):
        return (
            z.loc[z.model.eq("only_one") & z.scope.isin(["main", "early"])]
            .set_index(key)
            .sort_index()[["base", "new", "delta"]]
        )

    pd.testing.assert_frame_equal(
        baseline(metrics), baseline(original), rtol=0, atol=1e-12
    )
    files = {}
    for name, df in dict(
        metrics=metrics,
        groups=pd.concat(groups, ignore_index=True),
        counts=pd.DataFrame(counts),
        decisions=decisions,
    ).items():
        path = OUT / (name + ".csv")
        df.to_csv(path, index=False)
        files[name] = c.file_sha(path)
        if name == "groups":
            df = df.loc[df.period.eq("all")]
        df.to_csv(
            c.ROOT / "docs/research" / ("hurdle-transition-" + name + ".csv"),
            index=False,
        )
    c.write(
        OUT / "evaluation.json",
        c.seal(
            dict(
                files=files,
                results=details,
                code=c.file_sha(__file__),
                predictions=c.file_sha(OUT / "report.json"),
                archive_prices=c.file_sha(OUT / "archive-market.json"),
                recent_prices=old["prices"],
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )
    print(decisions.to_string(index=False))


if __name__ == "__main__":
    run()
