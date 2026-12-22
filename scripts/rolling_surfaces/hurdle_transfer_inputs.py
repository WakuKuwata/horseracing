"""Fixed comparison of win scaling, field redistribution and jump finishing skills."""

import numpy as np
import pandas as pd
from . import hurdle_clock as m

c, n, t = m.c, m.n, m.t
OUT = m.OUT.with_name("rolling-hurdle-transfer-v1")
FINISH = [
    "margin_last",
    "margin_mean",
    "margin_change",
    "kick_last",
    "kick_mean",
    "kick_change",
    "finish_support",
]
BASE = m.inp.BASE
FULL = m.inp.DESIGNS["full"]
POP = ["all", "lower"]
ARMS = [
    "shared",
    "half",
    "adaptive",
    "proportional",
    "near",
    "protect",
    "adaptive_near",
    "adaptive_protect",
    "retain",
    "finish",
    "adaptive_finish",
    "class",
    "adaptive_class",
    "combined",
    "full",
    "adaptive_full",
    "full_near",
    "full_protect",
]
PLAN = dict(
    arms=ARMS,
    populations=POP,
    features=[BASE, FULL, FINISH],
    timeline="2018-26 Jan/Jul. D-8 cutoff trailing three years. Additional prequential OOF forecasts from 2016 for scaling, 2015 panel start. Prior jumps D-7.",
    scale="Fit 0<=a<=1 by past OOF winner NLL sum + 0.5*a^2 over trailing 3 years. Freeze a separately by variant and population, also evaluate a=0.5 and 0.0.",
    redistribution="Hold active win shifts and top2/place fixed. Reassign total change to rivals proportional to p, p divided by 1+absolute log win ratio to nearest target, or p times (1-p) for deductions and p times (1+p) for credits. Cap by available win mass and top2.",
    learning="Shared four-rank L2 .12 clock 6 vs 24, by class (maiden or open), and win head on margin/closing plus clock. Combined uses class retention, finish winner and near redistribution with adaptive scaling.",
    gate="Versus matched incumbent. Require strictly lower win NLL, top2 and paid place Brier and incumbent market cohort macro absolute error in each of 2018, 2019-21, 2022-23, 2024 onward. Inspect trailing 12 months. Reused dates, no deployment.",
    parent=c.file_sha(m.__file__),
)


def project(q, hist):
    hist = hist.copy()
    sec = hist.seconds.where(hist.seconds.between(140, 430))
    top = sec.where(hist.finish_order.eq(1)).groupby(hist.race_id).transform("min")
    second = sec.where(hist.finish_order.eq(2)).groupby(hist.race_id).transform("min")
    rival = top.where(~hist.finish_order.eq(1).fillna(False), second)
    hist["lead"] = ((rival - sec) * 1000 / hist.distance).clip(-12, 12)
    take, valid, _ = t.i.memory(q, hist, 3)
    assert (valid.sum(axis=1) == 2).all()
    a = pd.DataFrame(index=q.index)
    for name, col in [("margin", "lead"), ("kick", "closing")]:
        v = take(col)[:, :2]
        a[name + "_last"] = v[:, 0]
        a[name + "_mean"] = t.i.mean(v)
        a[name + "_change"] = v[:, 0] - v[:, 1]
    a["finish_support"] = np.isfinite(take("lead")[:, :2]).sum(axis=1)
    assert list(a) == FINISH
    return a


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert PLAN == c.read(OUT / "plan.json")
    parent = c.sealed(c.read(m.OUT / "report.json"), "report_sha")
    assert parent["code"] == PLAN["parent"] and parent["odds_invariant"]
    assert parent["inputs"] == c.file_sha(m.OUT / "inputs.json")
    src = c.sealed(c.read(m.OUT / "inputs.json"), "input_sha")
    assert src["sha"] == c.file_sha(m.OUT / "panel.parquet")
    z = pd.read_parquet(m.OUT / "panel.parquet")
    pins = {}
    _, hist = m.prev.inp.data(pins)
    q = z.loc[z.jump_starts.eq(2), n.K]
    a = project(q, hist)
    for year in range(2016, 2027):
        day = q.loc[q.race_date.str.startswith(str(year)), "race_date"].min()
        cutoff = str(pd.Timestamp(day).date() - t.timedelta(days=7))
        test = project(
            q[q.race_date.eq(day)].assign(**t.h.PROBE), hist[hist.race_date.le(cutoff)]
        )
        pd.testing.assert_frame_equal(a.loc[test.index], test, check_exact=True)
    assert z.loc[q.index, "op"].isin([0, 1]).all()
    path = OUT / "panel.parquet"
    z.join(a).to_parquet(path, index=False)
    print(a.loc[q.race_date.ge("2018")].count())
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                prior=src["sha"],
                pins=pins,
                plan=PLAN,
                code=c.file_sha(__file__),
                sha=c.file_sha(path),
            ),
            "input_sha",
        ),
    )


if __name__ == "__main__":
    run()
