"""Post-prediction scoring and paired day bootstrap for the v32 dirt trials."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_top2 as fit, flat_podium_score as common, recheck_scores as prior

OUT, c, K, EVENTS = fit.OUT, fit.c, fit.K, fit.EVENTS
DOC = c.ROOT / "docs/research/dirt-top2.csv"
DETAIL = DOC.with_name("dirt-top2-detail.csv")


def market(z, cohort, prices):
    block = z[K + EVENTS].copy()
    block[["base_" + k for k in EVENTS]] = z[fit.cols(cohort)].to_numpy(float)
    block[["new_" + k for k in EVENTS]] = z[fit.cols("cap")].to_numpy(float)
    _, groups = prior.score.observations(block, prices, "base")
    merged = z.merge(
        groups[K + ["market_group"]], how="left", on=K, validate="one_to_one"
    )
    assert merged[K].equals(z[K])
    merged["group"] = merged.market_group.map(
        {"model_higher": 1, "model_lower": -1, "near": 0}
    ).fillna(2)
    return merged


def windows(dates):
    early = dates.lt("2024")
    yield "2022-23", early
    for year in ("2022", "2023"):
        y = dates.str.startswith(year)
        h1 = dates.str[5:7] < "07"
        yield year, y
        yield year + "H1", y & h1
        yield year + "H2", y & ~h1
    for name, sel in common.periods(dates[~early]):
        yield name, dates.isin(dates[~early][sel])


def records(z, cohort):
    dates = z.race_date.drop_duplicates()
    daily = {
        k: common.daily(z, z[fit.cols(k)].to_numpy(float)) for k in ("v32", *fit.ARMS)
    }
    for period, mask in windows(dates):
        q = z[z.race_date.isin(dates[mask])]
        n = int(mask.sum())
        weights = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=common.DRAWS
        )
        counts = np.vstack([np.ones(n), weights])
        control = common.metrics(counts @ daily["v32"][mask.to_numpy()])
        for arm in ["cap"] if q.race_date.max() < "2024" else fit.ARMS:
            metrics = common.metrics(counts @ daily[arm][mask.to_numpy()])
            delta = metrics - control
            assert np.isfinite(delta).all()
            lo, hi = np.quantile(delta[1:], [0.025, 0.975], axis=0)
            p = q[fit.cols(arm)].to_numpy(float)
            diff = p - q[fit.V32].to_numpy(float)
            changed = (np.abs(diff) > 1e-14).any(1)
            row = dict(
                cohort=cohort,
                period=period,
                arm=arm,
                days=n,
                races=q.race_id.nunique(),
                rows=len(q),
                market_races=q[q.group.ne(2)].race_id.nunique(),
                higher=q.group.eq(1).sum(),
                lower=q.group.eq(-1).sum(),
                changed_races=q.race_id[changed].nunique(),
                changed_rows=changed.sum(),
                cut_win=(diff[:, 0] < -1e-14).sum(),
                cut_top2=(diff[:, 1] < -1e-14).sum(),
            )
            for k, values in zip(
                common.METRICS,
                zip(control[0], metrics[0], delta[0], lo, hi, strict=True),
                strict=True,
            ):
                for label, value in zip(
                    ("base", "new", "delta", "lo", "hi"), values, strict=True
                ):
                    row[k + "_" + label] = value
            yield row


def breakdown(z):
    for name, sel in windows(z.race_date):
        q = z[sel]
        for arm in ["cap"] if q.race_date.max() < "2024" else fit.ARMS:
            p = q[arm + "_top2"]
            b = q.v32_top2
            y = q.top2.astype(float)
            diff = (p - y) ** 2 - (b - y) ** 2
            groups = {
                "cut": p < b,
                "raised": p > b,
                "higher": q.group == 1,
                "lower": q.group == -1,
            }
            for tag, take in groups.items():
                if not take.any():
                    continue
                yield dict(
                    period=name,
                    arm=arm,
                    group=tag,
                    races=q.race_id[take].nunique(),
                    rows=take.sum(),
                    hits=int(y[take].sum()),
                    actual=y[take].mean(),
                    base=b[take].mean(),
                    candidate=p[take].mean(),
                    brier_contribution=diff[take].sum() / len(q),
                    abs_gap_delta_pp=100
                    * (abs((p - y)[take].mean()) - abs((b - y)[take].mean())),
                )


def main():
    proof = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert (
        proof["sha"] == c.file_sha(OUT / "predictions.parquet")
        and proof["odds_invariant"]
    )
    z = pd.read_parquet(OUT / "predictions.parquet")
    prices, _, sha = prior.tables()
    main = market(z, "v32", prices)
    data = pd.DataFrame(
        [*records(main, "v32"), *records(market(z, "v30", prices), "v30")]
    )
    data.to_csv(DOC, index=False)
    pd.DataFrame(breakdown(main)).to_csv(DETAIL, index=False)
    views = data[(data.cohort == "v32") & data.period.isin(common.PERIODS)]
    print(
        views[
            ["period", "arm", "races", "market_races", "changed_races"]
            + [k for k in data if k.endswith("_delta")]
        ].to_string(index=False)
    )
    decisions = {}
    for arm, part in views.groupby("arm"):
        assert len(part) == len(common.PERIODS)
        win = part.win_nll_delta
        ok = win.lt(0) if arm == "repeat" else win.eq(0)
        ok &= (
            part.top2_brier_delta.lt(0)
            & part.place_brier_delta.eq(0)
            & part.market_pp_delta.lt(0)
        )
        decisions[arm] = dict(
            strict_all_three=bool(
                (
                    win.lt(0)
                    & part.top2_brier_delta.lt(0)
                    & part.place_brier_delta.lt(0)
                ).all()
            ),
            eligible=bool(ok.all()),
            failed=part.period[~ok].tolist(),
        )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                source=proof["fit_sha"],
                market=sha,
                metrics=c.file_sha(DOC),
                detail=c.file_sha(DETAIL),
                code=c.file_sha(Path(__file__)),
                decisions=decisions,
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    main()
