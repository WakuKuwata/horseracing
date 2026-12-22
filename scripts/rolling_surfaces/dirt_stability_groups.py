"""Dated out-of-sample calibration diagnostics for the form hypothesis."""

from pathlib import Path
import pandas as pd
from . import dirt_stability as st, dirt_second_score as score

DOC = score.DOC.with_name("dirt-stability-groups.csv")


def run():
    proof = st.c.sealed(st.c.read(st.OUT / "fits.json"), "fit_sha")
    assert proof["sha"] == st.c.file_sha(st.OUT / "predictions.parquet")
    z = pd.read_parquet(st.OUT / "predictions.parquet")
    base, sha = score.inputs()
    assert z[st.K].equals(base[st.K])
    active = z.field_size.ge(8)
    upward = z.third30_top2 > z.v32_top2
    bands = {
        "all": active,
        "idm_up_clock_down": z.diverge.gt(0),
        "idm_falling_above_median": z.stale_high.gt(0),
        "clock_worse": z.weak_clock.gt(0),
        "both_up": z.idm_change.gt(0) & z.clock_gain.gt(0),
        "prior_overlap": z.overlap.gt(0),
    }
    panel = []
    for period, sel in [
        ("early", z.race_date.lt("2025-07")),
        ("late", z.race_date.ge("2025-07")),
        ("all", active),
    ]:
        for market, g in [
            ("all", active),
            ("higher", base.group.eq(1)),
            ("lower", base.group.eq(-1)),
        ]:
            for side, direction in [("all", active), ("up", upward)]:
                for band, cond in bands.items():
                    q = z[sel & g & direction & active & cond]
                    y = q[st.EVENTS].to_numpy(float)
                    for arm in (
                        "v32",
                        "third30",
                        "trend_joint",
                        "signal_joint",
                        "ratio_two_6_100",
                        "both_two_6_100",
                    ):
                        p = q[st.cols(arm)].to_numpy(float)
                        err = p - y
                        diff = err[:, 1] - err[:, 0]
                        panel.append(
                            dict(
                                period=period,
                                market=market,
                                side=side,
                                band=band,
                                arm=arm,
                                n=len(q),
                                actual=(y[:, 1] - y[:, 0]).mean(),
                                prediction=(p[:, 1] - p[:, 0]).mean(),
                                bias_pp=diff.mean() * 100,
                                second_brier=(diff**2).mean(),
                                top2_brier=(err[:, 1] ** 2).mean(),
                                place_brier=(err[:, 2] ** 2).mean(),
                            )
                        )
    df = pd.DataFrame(panel)
    df.to_csv(DOC, index=False)
    st.c.write(
        st.OUT / "groups.json",
        st.c.seal(
            dict(
                code=st.c.file_sha(Path(__file__)),
                source=proof["fit_sha"],
                prices=sha,
                sha=st.c.file_sha(DOC),
            ),
            "groups_sha",
        ),
    )
    sub = df[(df.market == "all") & df.side.eq("up")]
    print(
        sub.pivot(index=["band", "period", "n"], columns="arm", values="bias_pp")
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    run()
