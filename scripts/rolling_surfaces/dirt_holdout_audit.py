"""Reconstruct proportional redistribution and all holdout deltas independently."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import dirt_holdout_score as scoring

fit, c, OUT, K, EVENTS = scoring.fit, scoring.c, scoring.OUT, scoring.K, scoring.EVENTS


def reblend(z):
    b = z[fit.cols("v30")].to_numpy(float)
    r = z[fit.cols("raw")].to_numpy(float)
    fixed = (b + r) * 0.5
    current = fixed.copy()
    current[:, 1] = b[:, 1] * 0.7 + r[:, 1] * 0.3
    current[z.field_size.lt(8)] = b[z.field_size.lt(8)]
    gated = fixed.copy()
    for _, idx in z.groupby("race_id", sort=False).groups.items():
        base = b[idx]
        for k in (0, 1):
            movement = fixed[idx, k] - base[:, k]
            capped = np.where(
                (base[:, 0] > 0.20) & (movement > 0), movement / 2, movement
            )
            down = movement < 0
            if down.any():
                capped[down] *= -capped[~down].sum() / movement[down].sum()
            gated[idx, k] = base[:, k] + capped
    return dict(zip(fit.ARMS, [b, current, fixed, gated], strict=True))


def verify(scope, table, prices):
    z = scoring.inputs(scope)
    pred = reblend(z)
    forecast = max(
        float(np.abs(v - z[fit.cols(key)].to_numpy(float)).max())
        for key, v in pred.items()
    )
    assert forecast < 1e-12
    tape = z[K].merge(prices, on=K, how="left", validate="one_to_one")
    prob = 1 / tape.odds10_win
    market = (prob / prob.groupby(tape.race_id).transform("sum")).to_numpy()
    assert tape[tape.odds10_win.notna()].race_id.nunique() == 1943
    y = z[EVENTS].to_numpy(float)
    period = z.race_date.str[:4] + np.where(z.race_date.str[5:7].lt("07"), "H1", "H2")
    worst = 0.0
    for (cohort, key), rows in table.groupby(["cohort", "period"]):
        sel = period.str.startswith("" if key == "all" else key).to_numpy()
        b = pred[cohort][:, 0]
        groups = [sel & (b > market * 1.5), sel & (b < market * 2 / 3)]
        np.testing.assert_array_equal(
            [g.sum() for g in groups], rows.iloc[0][["higher", "lower"]]
        )

        def score(p):
            win = -np.log(p[sel & (y[:, 0] == 1), 0]).mean()
            brier = ((p[sel, 1:] - y[sel, 1:]) ** 2).mean(0)
            group_err = 100 * np.mean(
                [abs(p[g].mean(0) - y[g].mean(0)) for g in groups]
            )
            return np.array([win, *brier, group_err])

        obs = {arm: score(p) for arm, p in pred.items()}
        for _, row in rows.iterrows():
            d = obs[row.arm] - obs[row.ref]
            error = float(
                abs(
                    d
                    - row[[k + "_delta" for k in scoring.scoring.METRICS]].to_numpy(
                        float
                    )
                ).max()
            )
            worst = max(worst, error)
    assert worst < 1e-11
    x = z[fit.CURRENT + "_win"]
    q = z[fit.CANDIDATE + "_win"]
    breakdown = {}
    for name, sel in [("cut", x.gt(q + 1e-15)), ("refund", x.lt(q - 1e-15))]:
        wins = sel & z.win
        breakdown[name] = dict(
            rows=int(sel.sum()),
            races=int(z.race_id[sel].nunique()),
            wins=int(wins.sum()),
            current=float(x[sel].mean()),
            candidate=float(q[sel].mean()),
            actual=float(z.win[sel].mean()),
            nll=float(np.log(x[wins] / q[wins]).sum() / z.race_id.nunique()),
        )
    return dict(
        max_forecast=forecast, max_score=worst, rows=len(table), breakdown=breakdown
    )


def main():
    proof = c.sealed(c.read(OUT / "scores.json"), "score_sha")
    assert proof["scores"] == c.file_sha(scoring.DOC)
    prices, _cohort, sha = scoring.prior.tables()
    assert sha == proof["prices"]
    df = pd.read_csv(scoring.DOC)
    assert (
        len(df) == 168
        and not df.duplicated(["scope", "cohort", "period", "ref", "arm"]).any()
    )
    checks = {name: verify(name, table, prices) for name, table in df.groupby("scope")}
    print(checks)
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                score_sha=proof["score_sha"],
                code=c.file_sha(Path(__file__)),
                checks=checks,
            ),
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    main()
