"""Post-hoc checks of each direction of the market gap and early running position."""

import numpy as np
import pandas as pd

from . import dirt_podium_score as score

DOC = score.c.ROOT / "docs/research/dirt-podium-focus.csv"


def main():
    z, forecasts = score.panel()
    attr = "form_early_pos_frac_mean3"
    q = score.fit.old.panel("dirt")
    z = z.join(q.set_index(score.fit.K)[attr], on=score.fit.K, validate="one_to_one")
    y = z[score.fit.EVENTS].to_numpy(float)
    rows = []
    for period, mask in score.old.periods(z.race_date):
        for direction, idx in [("higher", 1), ("lower", -1)]:
            group = z.group.eq(idx) & mask
            for part, ix in [
                ("all", group),
                ("high", group & z.base_win.gt(0.2)),
                ("front", group & z[attr].le(0.25)),
                ("other", group & z[attr].gt(0.25)),
                ("missing", group & z[attr].isna()),
            ]:
                use = ix.fillna(False).to_numpy(bool)
                if not use.any():
                    continue
                ref = (forecasts["production"][use] - y[use]).mean(0) * 100
                for tag in [score.LOCK, "w50_t30", "high_win_w25_t25"]:
                    err = (forecasts[tag][use] - y[use]).mean(0) * 100
                    for j, target in enumerate(score.fit.EVENTS):
                        rows.append(
                            dict(
                                period=period,
                                direction=direction,
                                part=part,
                                arm=tag,
                                metric=target,
                                n=int(use.sum()),
                                base_bias_pp=ref[j],
                                bias_pp=err[j],
                                abs_delta_pp=abs(err[j]) - abs(ref[j]),
                            )
                        )
    out = pd.DataFrame(rows)
    check = out[out.part.eq("all")].groupby(["arm", "period"]).abs_delta_pp.mean()
    base = (
        pd.read_csv(score.DOC)
        .query("reference=='production'")
        .set_index(["arm", "period"])
    )
    np.testing.assert_allclose(
        check, base.loc[check.index, "market_pp_delta"], rtol=0, atol=1e-11
    )
    out.to_csv(DOC, index=False)
    for period in ["2025", "2025H1", "all"]:
        data = out.loc[
            (out.period == period)
            & (out.direction == "higher")
            & out.part.isin(["high", "front"])
        ]
        print(
            period,
            data.pivot(
                index=["n", "part", "metric", "base_bias_pp"],
                columns="arm",
                values="bias_pp",
            ).round(4),
        )


if __name__ == "__main__":
    main()
