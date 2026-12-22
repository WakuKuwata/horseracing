"""Attribute the change in winner NLL to restrained and other runners."""

import numpy as np
import pandas as pd
from . import dirt_holdout_score as score


def main():
    table = pd.read_csv(score.DOC)
    report = score.c.sealed(score.c.read(score.OUT / "scores.json"), "score_sha")
    assert report["scores"] == score.c.file_sha(score.DOC)
    rows = []
    for scope in ["full", "short"]:
        data = score.inputs(scope)
        for period, mask in score.dates(data.race_date):
            z = data[mask]
            ref = z.w50_t30_win.to_numpy(float)
            new = z.high_win_w25_t25_win.to_numpy(float)
            prior = z.v30_win.to_numpy(float)
            y = z.win.to_numpy(float)
            cut = (prior > 0.20) & (ref > prior)
            back = new > ref
            assert np.array_equal(cut, new < ref)
            np.testing.assert_allclose(
                new[cut] - prior[cut], 0.5 * (ref[cut] - prior[cut]), rtol=0, atol=1e-14
            )
            assert np.all(prior[back] > ref[back])
            delta = np.log(ref / new) * y
            n = z.race_id.nunique()
            target = table.loc[
                (table.scope == scope)
                & (table.period == period)
                & (table.cohort == "v30")
                & (table.ref == score.fit.CURRENT)
                & (table.arm == score.fit.CANDIDATE),
                "win_nll_delta",
            ].item()
            np.testing.assert_allclose(delta.sum() / n, target, atol=1e-12, rtol=0)
            for name, sel in [
                ("cut", cut),
                ("returned", back),
                ("unchanged", ~(cut | back)),
            ]:
                rows.append(
                    dict(
                        scope=scope,
                        period=period,
                        group=name,
                        races=n,
                        runners=int(sel.sum()),
                        wins=int(y[sel].sum()),
                        actual=y[sel].mean(),
                        v30=prior[sel].mean(),
                        production=ref[sel].mean(),
                        candidate=new[sel].mean(),
                        winner_nll_contribution=delta[sel].sum() / n,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(score.DOC.with_name("dirt-holdout-winners.csv"), index=False)
    print(
        out[(out.scope == "full") & out.period.isin(score.FLAGS)].to_string(index=False)
    )


if __name__ == "__main__":
    main()
