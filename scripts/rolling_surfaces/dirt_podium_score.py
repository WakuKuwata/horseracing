"""Fixed production-based market cells, paired resampling against incumbent and lock."""

from pathlib import Path
import numpy as np
import pandas as pd

from . import dirt_podium as fit
from . import flat_podium_score as old

OUT, LOCK, c = fit.OUT, fit.LOCK, fit.c
DOC = c.ROOT / "docs/research/dirt-podium.csv"


def panel():
    proof = c.sealed(c.read(OUT / "fit.json"), "fit_sha")
    assert proof["plan"] == c.file_sha(OUT / "plan.json")
    assert proof["predictions"] == c.file_sha(OUT / "predictions.npz")
    z, _ = old.prepared("dirt")
    with np.load(OUT / "predictions.npz") as data:
        preds = {tag: data[tag] for tag in data.files}
    base = z[fit.BASE].to_numpy(float)
    np.testing.assert_array_equal(
        preds[LOCK], base + (z[fit.FULL].to_numpy(float) - base) * 0.5
    )
    return z, {"production": base, **preds}


def records(z, preds):
    daily = {tag: old.daily(z, p) for tag, p in preds.items()}
    dates = z.race_date.drop_duplicates()
    rows = []
    for key, mask in old.periods(dates):
        q = z[z.race_date.isin(dates[mask])]
        n = len(q.race_date.unique())
        draws = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=old.DRAWS
        )
        weights = np.vstack([np.ones(n), draws])
        results = {
            tag: old.metrics(weights @ values[mask.to_numpy()])
            for tag, values in daily.items()
        }
        info = dict(
            period=key,
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            model_higher=q.group.eq(1).sum(),
            model_lower=q.group.eq(-1).sum(),
        )
        for tag, values in results.items():
            if tag == "production":
                continue
            for ref in ["production", LOCK]:
                control = results[ref]
                delta = values - control
                lo, hi = np.quantile(delta[1:], [0.025, 0.975], axis=0)
                rec = dict(
                    **info,
                    arm=tag,
                    reference=ref,
                    improved=bool((delta[0] < 0).all()),
                    upper_negative=bool((hi < 0).all()),
                )
                for k, vals in zip(
                    old.METRICS,
                    zip(control[0], values[0], delta[0], lo, hi, strict=True),
                    strict=True,
                ):
                    for lab, val in zip(
                        ("base", "new", "delta", "lo", "hi"), vals, strict=True
                    ):
                        rec[k + "_" + lab] = val
                rows.append(rec)
    return pd.DataFrame(rows)


def rank(df):
    scored = df[(df.reference == "production") & df.period.isin(old.PERIODS)]
    eligible = scored.groupby("arm").improved.sum().eq(len(old.PERIODS))
    keep = eligible[eligible].index
    all_years = scored[scored.period.eq("all") & scored.arm.isin(keep)].copy()
    all_years["global_rule"] = all_years.arm.map(
        lambda tag: fit.ARMS[tag]["rule"] == "global"
    )
    return all_years.sort_values(
        [
            "global_rule",
            "upper_negative",
            "win_nll_new",
            "top2_brier_new",
            "market_pp_new",
        ],
        ascending=[False, False, True, True, True],
    )


def main():
    z, preds = panel()
    table = records(z, preds)
    previous = (
        pd.read_csv(old.DOC).query("surface=='dirt' and arm==@LOCK").set_index("period")
    )
    same = table[(table.arm == LOCK) & (table.reference == "production")].set_index(
        "period"
    )
    for k in old.METRICS:
        np.testing.assert_allclose(
            same[k + "_delta"],
            previous.loc[same.index, k + "_delta"],
            rtol=0,
            atol=1e-12,
        )
    assert (table.loc[table.reference == LOCK, "place_brier_delta"] == 0).all()
    table.to_csv(DOC, index=False)
    passed = rank(table)
    print(passed.groupby(["global_rule", "upper_negative"]).size())
    print(
        passed[["arm", "upper_negative"] + [k + "_delta" for k in old.METRICS]]
        .head(8)
        .to_string(index=False)
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                fit=c.file_sha(OUT / "fit.json"),
                csv=c.file_sha(DOC),
                code=c.file_sha(Path(__file__)),
                prices=c.file_sha(old.OUT / "prices.json"),
                passed=passed.arm.tolist(),
                passing_negative=passed.loc[passed.upper_negative, "arm"].tolist(),
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    main()
