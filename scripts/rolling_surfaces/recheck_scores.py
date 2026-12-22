"""Evaluate the locked dirt experiments only after prediction files are complete."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from . import course_recheck as cr
from . import variant_scores as vs

c, score = cr.c, vs.score
ROOT = cr.ROOT
KEYS = cr.K
EVENTS = cr.L


def tables():
    old = score.OUT / "dirt"
    previous = c.sealed(c.read(old / "scores.json"), "scores_sha")
    path = score.OUT / "market/market.parquet"
    assert c.file_sha(path) == previous["prices"]
    prices = pd.read_parquet(path)
    cohorts = {
        name: pd.read_parquet(old / (name + "-groups.parquet"))
        for name in ("early", "main", "fixed")
    }
    cohorts["dated"] = pd.concat([cohorts["early"], cohorts["main"]], ignore_index=True)
    return prices, cohorts, previous["prices"]


def slices(z):
    yield "all", z
    if z.race_date.min().startswith("2022"):
        yield "2022-23", z[z.race_date.lt("2024")]
    if z.race_date.max().startswith("2026"):
        yield "latest_year", z[z.race_date.ge("2025-11-02")]
    years = z.race_date.str[:4]
    yield from z.groupby(years)
    yield from z.groupby(years + np.where(z.race_date.str[5:7].lt("07"), "H1", "H2"))


def cohorts_for(rows, prices, frozen, final):
    x, y = score.observations(rows, prices, "base")
    chosen = frozen.loc[frozen.race_id.isin(rows.race_id)].reset_index(drop=True)
    keys = KEYS + ["market_group"] if final else KEYS
    pd.testing.assert_frame_equal(
        y[keys].reset_index(drop=True),
        chosen[keys],
        check_dtype=False,
        check_exact=True,
    )
    y["market_group"] = chosen.market_group.to_numpy()
    return x, y


def measure(name, rows, prices, frozen, final):
    x, y = cohorts_for(rows, prices, frozen, final)
    detail = {}
    records = []
    for period, b in slices(x):
        i = b.index
        z = rows.loc[i]
        assert z.race_id.equals(b.race_id)
        m = y.loc[y.race_id.isin(b.race_id)]
        result = score.summary(b, m, ["corrected"])
        detail[period] = result
        p = result["proper"]["corrected"]
        gap = result["market"]["corrected"]
        signed = []
        for k in vs.METRICS:
            if k == "market_pp":
                v = gap
                low, high = v["absolute_error_macro_paired_day_95"]
                scale = 100
            else:
                v = p[k]
                low, high = v["paired_day_95"]
                scale = 1
            base = v["control"] * scale
            candidate = v["candidate"] * scale
            signed.append(candidate - base)
            records.append(
                dict(
                    model=name,
                    period=period,
                    first=z.race_date.min(),
                    last=z.race_date.max(),
                    days=z.race_date.nunique(),
                    races=z.race_id.nunique(),
                    runners=len(z),
                    market_races=m.race_id.nunique(),
                    market_runners=len(m),
                    metric=k,
                    base=base,
                    new=candidate,
                    delta=candidate - base,
                    low=low * scale,
                    high=high * scale,
                )
            )
        np.testing.assert_allclose(
            signed,
            vs.losses(z, "base_", "new_") + [vs.group_loss(m)],
            rtol=0,
            atol=1e-12,
        )
        if period in ("all", "2022-23", "latest_year"):
            print(name, period, len(z), [round(d, 8) for d in signed], flush=True)
    return detail, records


def subgroups(rows, card, exposed):
    z = rows.merge(card, on=KEYS, how="left", validate="one_to_one")
    assert z.age.notna().all()
    up = exposed.new_win.sub(exposed.base_win).ge(0.01)
    ids = pd.MultiIndex.from_frame(exposed.loc[up, KEYS])
    flagged = pd.MultiIndex.from_frame(z[KEYS]).isin(ids)
    assert flagged.sum() == 684
    older = z.age.ge(4)
    for label, group in dict(
        older=older,
        younger=~older,
        prior_older_up=older & flagged,
        prior_younger_up=~older & flagged,
    ).items():
        for period, b in slices(z.loc[group]):
            for h in EVENTS:
                left, right, actual = [
                    b[k + h].to_numpy(float) for k in ("base_", "new_", "")
                ]
                yield dict(
                    segment=label,
                    period=period,
                    metric=h,
                    runners=len(b),
                    races=b.race_id.nunique(),
                    observed=actual.mean(),
                    base=left.mean(),
                    new=right.mean(),
                    brier_delta=np.mean((right - actual) ** 2 - (left - actual) ** 2),
                )


def evaluate(experiment):
    folder = ROOT / experiment
    assert cr.PLAN.read_bytes() == (ROOT / cr.PLAN.name).read_bytes()
    train = folder / ("report.json" if experiment == "course" else "replay.json")
    proof = c.sealed(c.read(train), "report_sha")
    assert proof["plan"] == c.file_sha(cr.PLAN) and proof["odds_invariant"]
    prices, cohorts, price_sha = tables()
    results, subsets, details = [], [], {}
    if experiment == "age":
        card = pd.read_parquet(cr.d.out / "cards.parquet", columns=KEYS + ["age"])
        prev = cr.v.OUT / "opp3.parquet"
        assert c.file_sha(prev) == c.read(cr.prior.OUT / "report.json")["source"]
        exposed = pd.read_parquet(prev)
    for name, digest in proof["files"].items():
        path = folder / (name + ".parquet")
        assert c.file_sha(path) == digest
        rows = pd.read_parquet(path)
        is_live = name.startswith("deployed")
        final = not name.endswith("_raw")
        frozen = cohorts["fixed" if is_live else "dated"]
        details[name], records = measure(name, rows, prices, frozen, final)
        results.extend(records)
        if experiment == "age" and is_live:
            subsets.append(
                pd.DataFrame(subgroups(rows, card, exposed)).assign(model=name)
            )
    files = {}
    datasets = {"metrics": pd.DataFrame(results)}
    if subsets:
        datasets["age_groups"] = pd.concat(subsets, ignore_index=True)
    for k, df in datasets.items():
        path = folder / (k + ".csv")
        df.to_csv(path, index=False)
        files[k] = c.file_sha(path)
    c.write(
        folder / "evaluation.json",
        c.seal(
            dict(
                scores=details,
                files=files,
                training=c.file_sha(train),
                prices=price_sha,
                code=c.file_sha(Path(__file__)),
                forecast_only=False,
                production_changed=False,
            ),
            "evaluation_sha",
        ),
    )


if __name__ == "__main__":
    evaluate(sys.argv[1])
