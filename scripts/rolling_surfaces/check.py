"""Reproduce the fixed-current comparison with per-race execution and audit the stored forecasts."""

from unittest.mock import patch
from threadpoolctl import threadpool_limits
from . import dirt as d
from .score import EVENTS, OUT, KEYS, observations
import pandas as pd
import numpy as np

c = d.c


def losses(z, base, trial):
    out = []
    for k in EVENTS:
        left = z[base + k].to_numpy(float)
        right = z[trial + k].to_numpy(float)
        y = z[k].to_numpy(float)
        out.append(
            float(
                np.log(left[y == 1] / right[y == 1]).mean()
                if k == "win"
                else np.mean((right - y) ** 2 - (left - y) ** 2)
            )
        )
    return out


def group_loss(y):
    groups = y.loc[y.market_group.ne("near")].groupby("market_group")
    matrix = groups.mean(numeric_only=True)
    assert len(matrix) == 2
    metrics = []
    for arm in ["control", "candidate"]:
        diffs = [
            (matrix[k] - matrix[f"{arm}_corrected_{k}"]).abs().mean() for k in EVENTS
        ]
        metrics.append(np.mean(diffs) * 100)
    return float(metrics[1] - metrics[0])


def inspect(surface):
    folder = OUT / surface
    data = pd.read_parquet(folder / "predictions.parquet")
    score = c.sealed(c.read(folder / "scores.json"), "scores_sha")
    assert score["predictions"] == c.file_sha(folder / "predictions.parquet")
    if surface == "dirt":
        data = data.loc[data.race_date.ge("2025-01-01")]
        ref = "live"
    else:
        ref = "base"
    _, priced = observations(data, pd.read_parquet(OUT / "market/market.parquet"), ref)
    spans = []
    for stamp in pd.date_range(
        data.race_date.min()[:7] + "-01", "2025-11-01", freq="MS"
    ):
        start = str(stamp.date())
        stop = str((stamp + pd.DateOffset(years=1)).date())
        x = data.loc[data.race_date.between(start, stop, inclusive="left")]
        y = priced.loc[priced.race_id.isin(x.race_id)]
        deltas = losses(x, ref + "_", "new_") + [group_loss(y)]
        spans.append(
            dict(
                first=start,
                until_exclusive=stop,
                races=x.race_id.nunique(),
                market=y.race_id.nunique(),
                **dict(zip([*EVENTS, "market_pp"], deltas)),
                all_four_lower=max(deltas) < 0,
            )
        )
    frame = pd.DataFrame(spans)
    print(surface, len(frame), frame.all_four_lower.sum(), flush=True)
    frame.to_csv(folder / "rolling_year.csv", index=False)
    if surface == "dirt":
        rows = []
        for period, z in [("all", data), *data.groupby(data.race_date.str[:4])]:
            for stage in ["v8", "v9", "v12", "final"]:
                L = "live_" if stage == "final" else "live_" + stage + "_"
                R = "new_" if stage == "final" else stage + "_"
                rows.append(
                    dict(
                        period=period, stage=stage, **dict(zip(EVENTS, losses(z, L, R)))
                    )
                )
        pd.DataFrame(rows).to_csv(folder / "stages.csv", index=False)


@threadpool_limits.wrap(limits=1)
@patch.object(d.g.dirt.parents, "_panel", d.stock._panel)
def verify():
    records = c.read(d.out / "replay.json")
    cards, _, base, opponent, formal = d.load()
    raw = d.witness("raw")
    table = pd.read_parquet(d.out / "predictions.parquet")
    upper = d.f.graph.upper
    errors = {}
    for year in (2025, 2026):
        p = d.dated(year, base, raw, cards, {})
        for half in (1, 7):
            anchor = f"{year}-{half:02}-01"
            ids = (p.rows.race_date.str[5:7].lt("07") == (half == 1)).to_numpy()
            rows = p.rows.loc[ids].reset_index(drop=True)
            rows[upper.lower.columns("v7", "shared")] = p.p[ids]
            card = upper._input_card(rows, cards)
            ratings = d.g.product.research._project(card, opponent)
            expected = table.loc[table.race_id.isin(rows.race_id)].reset_index(
                drop=True
            )
            pd.testing.assert_frame_equal(rows[KEYS], expected[KEYS], check_dtype=False)
            depth = rows.groupby("race_id").place.transform("sum").to_numpy()
            for label, weights in [
                ("live", d.deployed()),
                (
                    "new",
                    d.stock._from_weights(records["folds"][anchor]["coefficients"]),
                ),
            ]:
                params = dict(
                    v8=weights.draw,
                    v9=weights.pace,
                    v12=weights.opponent,
                    v13=next(iter(weights.incident.values())),
                )
                results, held = upper._apply(
                    params, card, rows, ratings, formal, "shared"
                )
                assert not held
                values = results["v13"].copy()
                values[depth == 2, 2] = values[depth == 2, 1]
                target = expected[[label + "_" + k for k in EVENTS]].to_numpy()
                error = float(np.max(np.abs(values - target)))
                print(anchor, label, error, flush=True)
                assert error < 1e-10
                errors[anchor + "_" + label] = dict(
                    rows=len(rows),
                    races=rows.race_id.nunique(),
                    max_delta=error,
                    fallback=0,
                )
    c.write(
        d.out / "field_checks.json",
        dict(
            results=errors,
            sha=c.file_sha(__file__),
            forecast_sha=records["predictions"],
        ),
    )


if __name__ == "__main__":
    for surface in ("dirt", "hurdle"):
        inspect(surface)
    verify()
