"""Post hoc controls: turn off promoted-class changes and assess last 38 races."""

import numpy as np
import pandas as pd
from . import hurdle_replay_scores as s

m, n, c, OUT = s.model, s.n, s.c, s.OUT


def run():
    proof, prices, frozen = s.load()
    panel = (
        pd.read_parquet(m.tr.OUT / "panel.parquet")
        .query("race_date>='2018'")
        .reset_index(drop=True)
    )
    active = panel.jump_starts.eq(2) & panel.op.eq(0)
    maiden = active.groupby(panel.race_id).transform("any")
    new = ["new_" + k for k in n.EVENTS]
    base = ["base_" + k for k in n.EVENTS]
    pred = {
        key: pd.read_parquet(OUT / (key + ".parquet"))
        for key in ["fixed", "promotion", "both"]
    }
    for key in ["fixed", "both"]:
        a = pred[key].copy()
        pd.testing.assert_frame_equal(panel[n.K], a[n.K], check_exact=True)
        a.loc[~maiden, new] = a.loc[~maiden, base].to_numpy()
        pred[key + "_maiden_only"] = a
        if key == "fixed":
            recent = panel.race_date.ge("2025-07")
            np.testing.assert_allclose(
                a.loc[recent, new],
                pred["promotion"].loc[recent, new],
                atol=1e-12,
                rtol=0,
            )
        b = pred[key].copy()
        b.loc[~maiden, new] = pred["promotion"].loc[~maiden, new]
        if key == "both":
            pred["near_maiden_scaled_op"] = b
    rows = []
    details = []
    for name, z in pred.items():
        x, market = s.rs.cohorts_for(z, prices, frozen, True)
        win = z.win.eq(1)
        gains = (
            np.log(z.base_win / z.new_win)
            .where(win & z.race_date.ge("2026-07"))
            .dropna()
        )
        top = z.loc[gains.nsmallest(3).index, "race_id"]
        for period, a in s.periods(z):
            g = market[market.race_id.isin(a.race_id)]
            row = dict(model=name, period=period, **s.measures(a, g))
            if period in [
                "all",
                "main",
                "through_h1",
                "latest_year",
                "2026H2",
                "2024-25",
            ]:
                info = s.rs.score.summary(x.loc[a.index], g, ["corrected"])
                for k in s.KEYS:
                    if k == "market_pp":
                        stat = info["market"]["corrected"]
                        ci = np.array(stat["absolute_error_macro_paired_day_95"]) * 100
                        delta = stat["absolute_error_macro_delta"] * 100
                    else:
                        stat = info["proper"]["corrected"][k]
                        ci = stat["paired_day_95"]
                        delta = stat["candidate_minus_control"]
                    np.testing.assert_allclose(row[k], delta, rtol=0, atol=1e-12)
                    row[k + "_low"], row[k + "_high"] = ci
            rows.append(row)
        for start in ["2024", "2026-07"]:
            for tag, keep in [
                ("omit3", ~z.race_id.isin(top)),
                ("maiden", maiden),
                ("other", ~maiden),
            ]:
                a = z[keep & z.race_date.ge(start)]
                if len(a):
                    g = market[market.race_id.isin(a.race_id)]
                    details.append(
                        dict(model=name, period=start, test=tag, **s.measures(a, g))
                    )
    data = pd.DataFrame(rows)
    control = pd.read_csv(OUT / "metrics.csv")
    merged = control.merge(data, on=["model", "period"], validate="one_to_one")
    for k in s.KEYS:
        np.testing.assert_allclose(
            merged[k + "_x"], merged[k + "_y"], atol=1e-12, rtol=0
        )
    joint = pd.concat(
        [control, data[~data.model.isin(control.model)]], ignore_index=True
    )
    joint["passed"] = joint[s.KEYS].lt(-1e-12).all(axis=1)
    verdict = joint.pivot(index="model", columns="period", values="passed")[
        [*s.SCOPES, "all", "2024-25", "through_h1", "latest_year", "2026H2"]
    ]
    assert len(verdict) == 16
    verdict["eligible"] = verdict[list(s.SCOPES)].all(axis=1)
    verdict["exploratory"] = ~verdict.index.isin(control.model)
    verdict = verdict.join(joint.query("period=='main'").set_index("model")[s.KEYS])
    s.save("verdict", verdict.reset_index())
    s.save("controls", data)
    s.save("exclusions", details)
    print(
        data.query(
            "period in ['all','main','through_h1','2024-25','latest_year'] and model not in ['fixed','both']"
        )
        .round(7)
        .to_string(index=False)
    )
    print(pd.DataFrame(details).query("model=='promotion'").to_string(index=False))
    print(proof["report_sha"])


if __name__ == "__main__":
    run()
