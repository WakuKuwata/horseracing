"""Post-hoc market join and paired day scoring for the predeclared limited refits."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from . import score
from .check import losses, group_loss

c = score.c
ROOT = score.OUT.with_name("rolling-variants-v1")
HEADS = list(score.EVENTS)
METRICS = HEADS + ["market_pp"]
KEYS = score.KEYS
MODELS = {
    "dirt": ["opp3", "noincident3", "opp3_annual", "noincident3_annual"],
    "hurdle": ["exp3", "clock5", "clock7", "clock10"],
}


def sliced(rows, prices):
    for start in pd.date_range(
        rows.race_date.min()[:7] + "-01", "2025-11-01", freq="MS"
    ):
        end = start + pd.DateOffset(years=1)
        x = rows.loc[
            rows.race_date.between(str(start.date()), str(end.date()), inclusive="left")
        ]
        y = prices.loc[prices.race_id.isin(x.race_id)]
        vals = losses(x, "base_", "new_") + [group_loss(y)]
        yield dict(
            start=str(start.date()),
            until_exclusive=str(end.date()),
            races=x.race_id.nunique(),
            market_races=y.race_id.nunique(),
            **dict(zip(METRICS, vals, strict=True)),
            all_four=bool(max(vals) < 0),
        )


def confirm(data, rows, marked):
    for period, group in data.groupby("period"):
        z = rows.loc[
            rows.race_date.between(group.from_day.iloc[0], group.to_day.iloc[0])
        ]
        y = marked.loc[marked.race_id.isin(z.race_id)]
        assert (
            z.race_id.nunique() == group.races.iloc[0]
            and y.race_id.nunique() == group.market_races.iloc[0]
        )
        expected = losses(z, "base_", "new_") + [group_loss(y)]
        np.testing.assert_allclose(
            group.set_index("metric").loc[METRICS, "delta"],
            expected,
            atol=1e-12,
            rtol=0,
        )


def run(surface):
    folder = ROOT / surface
    plan = Path(__file__).with_name("variants.json")
    assert plan.read_bytes() == (ROOT / plan.name).read_bytes()
    paths = {name: folder / (name + ".parquet") for name in MODELS[surface]}
    sealed = {name: c.file_sha(path) for name, path in paths.items()}
    training = c.sealed(c.read(folder / "report.json"), "report_sha")
    for name, path in paths.items():
        key = path.name if surface == "dirt" else name
        assert sealed[name] == training["files"][key]
    source = score.OUT / surface
    latest = c.sealed(c.read(source / "scores.json"), "scores_sha")
    baseline = source / "predictions.parquet"
    assert c.file_sha(baseline) == latest["predictions"]
    ref = pd.read_parquet(baseline)
    market = score.OUT / "market/market.parquet"
    assert c.file_sha(market) == latest["prices"]
    prices = pd.read_parquet(market)
    comparisons = []
    ranges = []
    details = {}
    for name, path in paths.items():
        rows = pd.read_parquet(path)
        assert c.file_sha(path) == sealed[name]
        fixed = surface == "dirt" and not name.endswith("_annual")
        scope = "fixed" if fixed else "main"
        observed = ref.loc[ref.race_date.ge("2025-01-01")] if fixed else ref
        prior = "live" if fixed else "base"
        pd.testing.assert_frame_equal(
            rows[KEYS + HEADS].reset_index(drop=True),
            observed[KEYS + HEADS].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        np.testing.assert_allclose(
            rows["base_" + pd.Index(HEADS)],
            observed[prior + "_" + pd.Index(HEADS)],
            rtol=0,
            atol=1e-12,
        )
        stats, result, groups = score.compare(rows, prices, "base", scope)
        pd.testing.assert_frame_equal(
            groups.reset_index(drop=True),
            pd.read_parquet(source / (scope + "-groups.parquet")).reset_index(
                drop=True
            ),
            check_dtype=False,
        )
        data = pd.DataFrame(result).assign(model=name)
        _, marked = score.observations(rows, prices, "base")
        confirm(data, rows, marked)
        rolling = pd.DataFrame(sliced(rows, marked)).assign(model=name)
        ranges.append(rolling)
        comparisons.append(data)
        delta = data.pivot(index="period", columns="metric", values="delta")[METRICS]
        print(
            name,
            delta.loc[[scope, "latest_year"]].to_string(),
            "rolling",
            rolling.all_four.sum(),
            len(rolling),
            flush=True,
        )
        details[name] = dict(
            scores=stats,
            pooled_improved=bool(delta.loc[scope].lt(0).all()),
            every_year_improved=bool(
                delta.loc[delta.index.str.fullmatch("[0-9]{4}")].lt(0).all().all()
            ),
            rolling_improved=int(rolling.all_four.sum()),
            windows=len(rolling),
        )
    pd.concat(comparisons, ignore_index=True).to_csv(
        folder / "metrics.csv", index=False
    )
    pd.concat(ranges, ignore_index=True).to_csv(folder / "windows.csv", index=False)
    c.write(
        folder / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                inputs=sealed,
                training=c.file_sha(folder / "report.json"),
                protocol=c.file_sha(plan),
                prices=latest["prices"],
                baseline=latest["predictions"],
                scorer=c.file_sha(score.t.archive.SCORER),
                code=c.file_sha(__file__),
                results=c.file_sha(folder / "metrics.csv"),
                rolling=c.file_sha(folder / "windows.csv"),
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    for arg in sys.argv[1:] or MODELS:
        run(arg)
