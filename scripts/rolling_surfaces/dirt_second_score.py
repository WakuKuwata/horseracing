"""Paired by day. Market prices first enter after model predictions are frozen."""

from pathlib import Path

import numpy as np
import pandas as pd
from . import dirt_second as trial, flat_podium_score as common, recheck_scores as prior

OUT, K, EVENTS, c, cols = trial.OUT, trial.K, trial.EVENTS, trial.c, trial.cols
DOC = c.ROOT / "docs/research/dirt-second.csv"
TABLE = DOC.with_name("dirt-second-decisions.csv")
METRICS = common.METRICS + ["exact2_brier", "exact2_market_pp"]
REQUIRED = common.PERIODS + ["late"]


def inputs():
    proof = c.sealed(c.read(OUT / "fits.json"), "fit_sha")
    assert proof["sha"] == c.file_sha(OUT / "predictions.parquet") and proof[
        "plan"
    ] == c.file_sha(OUT / "plan.json")
    assert (
        proof["odds_invariant"]
        and proof["second_exact"]
        and trial.PLAN == c.read(OUT / "plan.json")["plan"]
    )
    z = pd.read_parquet(OUT / "predictions.parquet")
    prices, _, sha = prior.tables()
    panel = z[K + EVENTS].copy()
    for a, b in [("base", "v32"), ("new", "second")]:
        panel[cols(a)] = z[cols(b)].to_numpy(float)
    _, groups = prior.score.observations(panel, prices, "base")
    q = panel.merge(
        groups[K + ["market_group"]], how="left", on=K, validate="one_to_one"
    )
    assert q[K].equals(z[K]) and z.race_date.is_monotonic_increasing
    z["group"] = q.market_group.map(
        {"model_higher": 1, "model_lower": -1, "near": 0}
    ).fillna(2)
    return z, sha


def daily(z, p):
    y = (z.top2 & ~z.win).to_numpy(float)
    err = p[:, 1] - p[:, 0] - y
    first = np.flatnonzero(~z.race_date.duplicated())
    return np.column_stack([common.daily(z, p), np.add.reduceat(err**2, first)])


def metrics(a):
    # Exact second residual = top-two residual minus win residual.
    gap = np.column_stack([np.abs(a[:, i + 2] - a[:, i + 1]) / a[:, i] for i in (5, 9)])
    return np.column_stack([common.metrics(a), a[:, -1] / a[:, 4], gap.mean(1) * 100])


def records(z):
    tags = ["v32", *trial.ARMS]
    pred = {tag: z[cols(tag)].to_numpy(float) for tag in tags}
    day = {k: daily(z, p) for k, p in pred.items()}
    dates = z.race_date.drop_duplicates()
    for key, mask in [*common.periods(dates), ("late", dates.ge("2025-07-01"))]:
        active = z.race_date.isin(dates[mask]).to_numpy()
        q = z.loc[active, K + ["group"]]
        n = int(mask.sum())
        weights = np.random.default_rng(45821).multinomial(
            n, np.full(n, 1 / n), size=common.DRAWS
        )
        counts = np.vstack([np.ones(n), weights])
        scores = {k: metrics(counts @ a[mask.to_numpy()]) for k, a in day.items()}
        info = dict(
            period=key,
            cohort="v32",
            days=n,
            races=q.race_id.nunique(),
            rows=len(q),
            market_races=q[q.group.ne(2)].race_id.nunique(),
            higher=q.group.eq(1).sum(),
            lower=q.group.eq(-1).sum(),
        )
        ref_move = pred["second"][active, 1] - pred["v32"][active, 1]
        for tag in trial.ARMS:
            move = pred[tag][active, 1] - pred["v32"][active, 1]
            extra = dict(
                moved_pct=30 * abs(move).sum() / abs(ref_move).sum(),
                reverted=((abs(move) < 1e-14) & (abs(ref_move) > 1e-14)).sum(),
                reversed=((move * ref_move < 0) & (abs(move) > 1e-14)).sum(),
            )
            for ref in ["v32", "second"]:
                if ref == tag:
                    continue
                diff = scores[tag] - scores[ref]
                assert np.isfinite(diff).all()
                lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                changed = (np.abs(pred[tag][active] - pred[ref][active]) > 1e-14).any(1)
                rec = dict(
                    **info,
                    **extra,
                    arm=tag,
                    reference=ref,
                    changed_rows=changed.sum(),
                    changed_races=q[changed].race_id.nunique(),
                )
                for k, vals in zip(
                    METRICS,
                    zip(scores[ref][0], scores[tag][0], diff[0], lo, hi, strict=True),
                    strict=True,
                ):
                    for label, v in zip(
                        ("base", "new", "delta", "lo", "hi"), vals, strict=True
                    ):
                        rec[k + "_" + label] = v
                yield rec


def decide(df):
    views = df[df.reference.eq("v32") & df.period.isin(REQUIRED)]
    for tag, q in views.groupby("arm", sort=False):
        assert set(q.period) == set(REQUIRED)
        assert q.win_nll_delta.eq(0).all()
        place = q.place_brier_delta
        if tag.startswith(("separate", "third")):
            good = place.lt(0)
        else:
            assert place.eq(0).all()
            good = place.eq(0)
        ok = good & q.top2_brier_delta.lt(0) & q.market_pp_delta.lt(0)
        late = q.set_index("period").loc["late"]
        overall = q.set_index("period").loc["all"]
        yield dict(
            arm=tag,
            exploratory=tag in trial.EXPLORATORY,
            eligible=ok.all() and tag not in trial.EXPLORATORY,
            strict_three=bool(
                (q.win_nll_delta.lt(0) & q.top2_brier_delta.lt(0) & place.lt(0)).all()
            ),
            passed=ok.sum(),
            failed=",".join(q.period[~ok]),
            top2=overall.top2_brier_delta,
            place=overall.place_brier_delta,
            market=overall.market_pp_delta,
            late_top2=late.top2_brier_delta,
            late_place=late.place_brier_delta,
            late_market=late.market_pp_delta,
        )


def main():
    z, prices = inputs()
    df = pd.DataFrame(records(z))
    assert len(df) == 1027
    df.to_csv(DOC, index=False)
    decisions = pd.DataFrame(decide(df))
    decisions.to_csv(TABLE, index=False)
    print(
        decisions[
            [
                "arm",
                "passed",
                "top2",
                "place",
                "market",
                "late_top2",
                "late_place",
                "late_market",
            ]
        ].to_string(index=False)
    )
    c.write(
        OUT / "scores.json",
        c.seal(
            dict(
                source=c.file_sha(OUT / "fits.json"),
                prices=prices,
                code=c.file_sha(Path(__file__)),
                scores=c.file_sha(DOC),
                decisions=c.file_sha(TABLE),
                eligible=decisions.arm[decisions.eligible].tolist(),
            ),
            "score_sha",
        ),
    )


if __name__ == "__main__":
    main()
