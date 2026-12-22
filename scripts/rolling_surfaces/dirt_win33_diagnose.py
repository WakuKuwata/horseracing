"""Attribute the NLL movement of the 5% joint arm to winners' v33 bands."""

import numpy as np
import pandas as pd
from . import dirt_win33_score as score


def main():
    source = score.c.sealed(score.c.read(score.OUT / "predictions.json"), "pred_sha")
    path = score.OUT / "predictions.parquet"
    assert source["sha"] == score.c.file_sha(path)
    z = pd.read_parquet(
        path, columns=["race_date", "race_id", "win", "v33_win", "v33_joint5_win"]
    )
    z = z[z.win].copy()
    assert not z.race_id.duplicated().any()
    z["change"] = np.log(z.v33_win / z.v33_joint5_win)
    z["band"] = pd.cut(z.v33_win, [0.0, 0.05, 0.10, 0.20, 1.0])
    results = []
    table = pd.read_csv(score.DOC)
    for name, mask in score.score.common.periods(z.race_date):
        q = z[mask]
        want = table.loc[
            table.period.eq(name) & table.arm.eq("v33_joint5"), "win_nll_delta"
        ].item()
        np.testing.assert_allclose(q.change.mean(), want, atol=1e-13, rtol=0)
        for band, group in q.groupby("band", observed=True):
            results.append(
                dict(
                    period=name,
                    band=str(band),
                    races=len(q),
                    wins=len(group),
                    contribution=group.change.sum() / len(q),
                )
            )
    pd.DataFrame(results).to_csv(
        score.DOC.with_name("dirt-win33-winners.csv"), index=False
    )


if __name__ == "__main__":
    main()
