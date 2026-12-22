"""Build all-experience jump histories from as-of JRDB data for pooled residual learning."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import hurdle_podium_inputs as old

b, n, c, t = old.b, old.n, old.c, old.t
opp = b.third.inp.opp
OUT = old.OUT.with_name("rolling-hurdle-pool-v1")
REF = old.REF
RANK = ["anchor_win", "anchor_top2", "anchor_top3"]
BASE = old.BASE
LABEL = ["win", "top2", "top3"]
EXP = [
    "log_starts",
    "debut",
    "one",
    "two",
    "three",
    "op",
    "promoted",
    "idm_gap",
    "middle",
    "tied",
]
FORM = [
    "last_merit",
    "mean_merit",
    "last_clock",
    "mean_clock",
    "last_late",
    "closing",
    "completion",
    "clock_change",
    "rank_change",
    "log_rest",
]
CLASS = [
    "opp_step",
    "best_step",
    "form_step",
    "proven_step",
    "last_margin",
    "step_margin",
    "open_form",
    "idm_change",
]
SETS = {
    "core": EXP,
    "form": EXP + FORM,
    "class": EXP + CLASS,
    "full": EXP + FORM + CLASS,
}
PLAN = dict(
    previous=c.file_sha(old.__file__),
    history=c.file_sha(opp.__file__),
    features=SETS,
    anchor="Previous promotion x middle intersection. 2018-26 Jan/Jul, D-8 inclusive trailing three years of OOF offsets. Histories D-7 including DNF since 2007. No prices. Restore 3rd-only from original for small fields during rank modeling, paid place=top2.",
    designs=[
        "shared 1..3 starts, common ordinal logit tilt",
        "all runners then two-start MAP update; sensitivity excluding two from pretraining",
        "all promotions then apply only to promoted two-start runners",
        "multinomial offsets for 1st, 2nd, 3rd, outside; 1..3, all, adapted all, two and promoted",
        "within-field rank pair loss on all, 50:50 with multiclass",
    ],
    controls="Two only and all only. Ridge .12, update .24 toward pretrained coefficients in same coordinates. Separate ordinal, categorical and pairwise losses. Balance field, then blend 25%, 50%, 100% with previous. All two-start runners except promotion model. No unobserved events or same-day odds.",
    decision="Strictly lower winner NLL, top2 and paid-place Brier and market macro vs incumbent and intersection in each of 2018, 2019-21, 2022-23, 2024+. Also inspect 2022-25, latest year and through 2026H1, affected and prior intersection subset. Reused dates, no activation.",
)


def lag(q, hist):
    take, valid, _ = t.i.memory(q, hist, 3)
    np.testing.assert_array_equal(valid.sum(1), np.minimum(3, q.jump_starts))

    def last(k):
        return take(k)[:, 0]

    def diff(k):
        return last(k) - take(k)[:, 1]

    a = pd.DataFrame(index=q.index)
    a["promoted"] = (q.op.eq(1) & (last("op") == 0)).astype(float)
    a["last_merit"] = last("merit")
    a["mean_merit"] = t.i.mean(take("merit"))
    a["last_clock"] = last("clock_edge")
    a["mean_clock"] = t.i.mean(take("clock_edge"))
    a["last_late"] = last("late")
    a["closing"] = last("closing")
    a["completion"] = t.i.mean(take("done"))
    a["clock_change"] = diff("clock_edge")
    a["rank_change"] = diff("merit")
    days = q.race_date.to_numpy("datetime64[D]").astype(int) - last("when")
    assert (days[valid[:, 0]] >= 7).all()
    a["log_rest"] = np.log(days / 28)
    for name, col in [
        ("opp_step", "r_idm"),
        ("best_step", "r_best"),
        ("form_step", "r_form"),
        ("proven_step", "r_proven"),
    ]:
        a[name] = q[col] - last(col)
    a["last_margin"] = last("margin")
    a["step_margin"] = a.last_margin * a.opp_step
    a["open_form"] = t.i.mean(take("established"))
    a["idm_change"] = q.idm - last("idm")
    return a


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "plan.json").exists():
        c.write(OUT / "plan.json", PLAN)
    assert c.read(OUT / "plan.json") == PLAN
    previous = c.sealed(c.read(old.OUT / "inputs.json"), "input_sha")
    assert previous["code"] == PLAN["previous"] and previous["sha"] == c.file_sha(
        old.OUT / "panel.parquet"
    )
    meta = c.sealed(c.read(b.OUT / "inputs.json"), "input_sha")
    assert previous["source"] == meta["input_sha"] and meta["sha"] == c.file_sha(
        b.OUT / "panel.parquet"
    )
    source = pd.read_parquet(old.OUT / "panel.parquet")
    third = pd.read_parquet(b.OUT / "panel.parquet", columns=n.K + ["p2", "p3", "top3"])
    pd.testing.assert_frame_equal(source[n.K], third[n.K])
    z = source[
        n.K + n.EVENTS + BASE + REF + ["jump_starts", "idm", "middle", "tied"]
    ].copy()
    z["top3"] = third.top3
    small = z.groupby("race_id").race_id.transform("size").lt(8)
    z["anchor_top3"] = z.anchor_place + (third.p3 - third.p2).where(small, 0.0)
    assert n.mass(z[RANK].to_numpy(float)).min() > 0
    np.testing.assert_allclose(
        z.groupby("race_id")[RANK].sum().to_numpy() - [1, 2, 3], 0, atol=1e-10, rtol=0
    )
    pins = {}
    h = opp.strength(opp.sources(pins))
    sec = h.seconds.where(h.seconds.between(140, 430))
    win = sec.where(h.finish_order.eq(1)).groupby(h.race_id).transform("min")
    second = sec.where(h.finish_order.eq(2)).groupby(h.race_id).transform("min")
    h["margin"] = (
        (win.where(~h.finish_order.eq(1).fillna(False), second) - sec)
        * 1000
        / h.distance
    ).clip(-12, 12)
    # Count all previous starts; the three-start memory window is used only for summaries.
    count = h.groupby("horse_id").cumcount() + 1
    h["cumulative"] = count
    keys = ["op", "r_idm", "r_best", "r_form", "r_proven"]
    q = z[n.K + ["jump_starts", "idm"]].join(
        h.set_index(n.K)[keys], on=n.K, validate="one_to_one"
    )
    assert not q.isna().any().any()
    take, _, _ = t.i.memory(q, h, 1)
    np.testing.assert_array_equal(
        z.jump_starts, np.nan_to_num(take("cumulative")[:, 0])
    )
    x = lag(q, h)
    for _, part in q.groupby(q.race_date.str[:4]):
        sample = part[part.race_date.eq(part.race_date.min())]
        cutoff = str(
            pd.Timestamp(sample.race_date.min()).date() - old.timedelta(days=7)
        )
        probe = lag(sample.assign(**t.h.PROBE), h[h.race_date.le(cutoff)])
        pd.testing.assert_frame_equal(x.loc[sample.index], probe, check_exact=True)
    z = z.join(x)
    z["op"] = q.op
    z["idm_gap"] = q.idm - q.r_idm
    z["log_starts"] = np.log1p(z.jump_starts)
    for j, k in enumerate(["debut", "one", "two", "three"]):
        z[k] = z.jump_starts.eq(j).astype(float)
    sel = z.jump_starts.eq(2)
    for j, k in [
        ("op", "op"),
        ("promoted", "promoted"),
        ("idm_gap", "field_idm_gap"),
        ("last_clock", "speed_recent"),
        ("closing", "kick_last"),
        ("last_margin", "margin_last"),
        ("best_step", "best_step"),
    ]:
        np.testing.assert_allclose(
            z.loc[sel, j], source.loc[sel, k], rtol=0, atol=1e-12, equal_nan=True
        )
    assert not np.isinf(z[SETS["full"]].to_numpy(float)).any()
    assert not any("odds" in k for k in z)
    z.to_parquet(OUT / "panel.parquet", index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                plan=PLAN,
                pins=pins,
                sha=c.file_sha(OUT / "panel.parquet"),
                previous=previous["input_sha"],
                code=c.file_sha(__file__),
            ),
            "input_sha",
        ),
    )
    print(len(z), len(h), z.race_id.nunique(), z.promoted.sum())


if __name__ == "__main__":
    run()
