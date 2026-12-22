"""JRDB lagged margins around second place and opponent-level upsets."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_third as third

c, n, t, m, tr = third.c, third.n, third.t, third.m, third.tr
OUT = third.OUT.with_name("rolling-hurdle-second-v1")
LOCKS = third.inp.LOCKS
FINISH = [
    "second_gap",
    "second_mean",
    "second_change",
    "to_third",
    "margin_last",
    "kick_last",
    "kick_mean",
    "late_hold",
    "close_loss",
    "second_runs",
]
RIVALS = [
    "beat_strong",
    "lost_weak",
    "best_beaten",
    "weakest_ahead",
    "upset_trend",
    "behind_strong",
    "change_idm",
    "change_best",
    "field_idm_gap",
]
MID = [
    "middle",
    "op",
    "middle_fast",
    "middle_repeat",
    "mid_near",
    "mid_weak",
    "mid_fade",
    "mid_op",
]
BASIC = ["second_gap", "kick_last", "margin_last", "speed_recent", "change_idm"]
DESIGNS = {
    "offset": [],
    "finish": FINISH,
    "rivals": RIVALS,
    "middle": MID,
    "mid_only": BASIC,
    "split": BASIC,
    "mid_bias": [],
    "clock": third.inp.FAST,
    "field": third.inp.FIELD,
    "maiden": BASIC,
    "joint": FINISH + RIVALS,
    "full": FINISH + RIVALS + MID,
}
PLAN = dict(
    locks=LOCKS,
    designs=DESIGNS,
    prior=c.file_sha(third.__file__),
    sources=c.file_sha(third.inp.opp.__file__),
    target="Two prior starts over jumps including DNF. Include small fields for top2. Each half Jan/July 2018-26 trained on preceding 3y to D-8. Race features through race day minus 7. Prior same as third study. No prices.",
    learning="Second-only NLL and top2 Brier constrained to 1-win. All active unless middle-only, maiden-only or 3-band split. Ridge .12 and .012. Third initially unchanged, then paired with refitted 50:50 clock-third and field-Brier heads. Reduce second shift only if exceeding remaining probability. Small fields place=top2.",
    decision="Keep locked win exactly. Compare second alone vs pre-third reference and paired vs same lock's prior third blend. Require lower top2/place Brier and market macro vs third blend across four historical blocks for incremental pass. Separately require all four better than incumbent in each block. Inspect 2022-25 and latest year. Recycled periods; no activation.",
)


def races(history):
    a = history.copy()
    sec = a.seconds.where(a.seconds.between(140, 430))
    for pos, label in [(2, "gap2"), (3, "gap3")]:
        par = sec.where(a.finish_order.eq(pos)).groupby(a.race_id).transform("min")
        a[label] = ((par - sec) * 1000 / a.distance).clip(-12, 12)
    a["top_pair"] = a.finish_order.eq(2).astype(float)
    a["hold"] = a.late * a.merit
    # Both horses finished. Ties and nonfinishers provide no head-to-head evidence.
    valid = a.loc[
        a.finish_order.notna(), ["race_id", "horse_id", "finish_order", "idm"]
    ]
    pairs = valid.merge(valid, on="race_id", suffixes=("", "_r"))
    pairs = pairs[
        pairs.horse_id.ne(pairs.horse_id_r)
        & pairs.finish_order.ne(pairs.finish_order_r)
    ].copy()
    beat = pairs.finish_order.lt(pairs.finish_order_r)
    gap = pairs.idm_r - pairs.idm
    pairs["beat_strong"] = (beat & gap.gt(0)).astype(float)
    pairs["lost_weak"] = (~beat & gap.lt(0)).astype(float)
    pairs["best_beaten"] = gap.where(beat)
    pairs["weakest_ahead"] = gap.where(~beat)
    pairs["behind_strong"] = (~beat & gap.gt(0)).astype(float)
    by = pairs.groupby(["race_id", "horse_id"]).agg(
        beat_strong=("beat_strong", "mean"),
        lost_weak=("lost_weak", "mean"),
        best_beaten=("best_beaten", "max"),
        weakest_ahead=("weakest_ahead", "min"),
        behind_strong=("behind_strong", "mean"),
    )
    return a.join(by, on=["race_id", "horse_id"], validate="one_to_one")


def lagged(q, hist):
    take, valid, _ = t.i.memory(q, hist, 3)
    assert (valid.sum(1) == 2).all()
    x = pd.DataFrame(index=q.index)
    gap = take("gap2")[:, :2]
    x["second_gap"] = gap[:, 0]
    x["second_mean"] = t.i.mean(gap)
    x["second_change"] = gap[:, 0] - gap[:, 1]
    x["to_third"] = take("gap3")[:, 0]
    x["second_runs"] = np.nansum(take("top_pair")[:, :2], axis=1)
    x["late_hold"] = t.i.mean(take("hold")[:, :2])
    x["close_loss"] = (
        ((x.second_gap < 0) & (x.second_gap >= -0.5))
        .astype(float)
        .where(x.second_gap.notna())
    )
    for name in RIVALS[:4] + ["behind_strong"]:
        x[name] = t.i.mean(take(name)[:, :2])
    upset = take("beat_strong") - take("lost_weak")
    x["upset_trend"] = upset[:, 0] - upset[:, 1]
    x["mid_near"] = q.middle * x.close_loss
    x["mid_weak"] = q.middle * x.lost_weak
    x["mid_fade"] = q.middle * q.faded
    x["mid_op"] = q.middle * q.op
    return x


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    proof = c.sealed(c.read(third.OUT / "report.json"), "report_sha")
    assert proof["code"] == PLAN["prior"] and proof["odds_invariant"]
    assert proof["inputs"] == c.file_sha(third.OUT / "inputs.json")
    parent = c.sealed(c.read(third.OUT / "inputs.json"), "input_sha")
    assert parent["sha"] == c.file_sha(third.OUT / "panel.parquet")
    z = pd.read_parquet(third.OUT / "panel.parquet")
    q = z[z.jump_starts.eq(2)]
    pins = {}
    hist = races(third.inp.opp.sources(pins))
    x = lagged(q, hist)
    for year in range(2018, 2027):
        day = q.loc[q.race_date.str.startswith(str(year)), "race_date"].min()
        stop = str(pd.Timestamp(day).date() - third.timedelta(days=7))
        check = lagged(
            q[q.race_date.eq(day)].assign(**t.h.PROBE), hist[hist.race_date.le(stop)]
        )
        pd.testing.assert_frame_equal(check, x.loc[check.index], check_exact=True)
    path = OUT / "panel.parquet"
    z.join(x).to_parquet(path, index=False)
    print(x[q.race_date.ge("2018")].count())
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                prior=proof["report_sha"],
                code=c.file_sha(__file__),
                sha=c.file_sha(path),
                plan=PLAN,
                pins=pins,
            ),
            "input_sha",
        ),
    )


if __name__ == "__main__":
    run()
