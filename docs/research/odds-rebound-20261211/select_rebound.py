"""Reconstruct the 157, then freeze screens using only early-period payouts."""

from pathlib import Path

import pandas as pd
import prepare_rebound as p

s, q, OUT = p.s, p.q, p.OUT
PLAN = [
    "Same five-year replay, JRDB through 2023 selects; later 2024+ and JRA distinct.",
    "Every expansion excludes all D, 27, 372 and 157 races before selection. One per race by previous top3 mixture then D rank then number.",
    "Focus on ranks 4-5, 1<EV<=1.5. Also test same band with lower popularity, 6-7, 1-3, 4-5 with adjacent price bands, short controls.",
    "Primary: distance to D3 <=2pp; adversity now eased; hidden effort; prior 3 with evidence. Screen across surfaces separately.",
    "Pick one per family with 20+ tickets, 3+ wins and positive stressed net. Maximize stressed net then net then n, ties by enumeration. No union of overlapping families.",
]


def load():
    assert all(
        s.eh.sha(Path(k)) == v for k, v in s.eh.read(OUT / "inputs.json").items()
    )
    z, y = q.load()
    h = pd.read_parquet(OUT / "history.parquet")
    assert set(z) & set(h) == set(p.f.key)
    z = z.merge(h, on=p.f.key, how="left", validate="1:1")
    z["old157"] = z.index.isin(q.grid(z)["fresh.all.align"])
    z["old"] = z.D | z.old27 | z.old157
    z["unused"] = ~z.race_id.isin(z.loc[z.old | z.prior372, "race_id"])
    z["band"] = z.d_ev.gt(1) & z.d_ev.le(1.5)
    z["r45"] = z.d_rank.between(4, 5)
    z["target"] = z.old157 & z.r45 & z.band
    z["d3gap"] = z.d3 - z.d_p
    z["d1gap"] = z.d1 - z.d_p
    z["p3gap"] = (
        z.race_id.map(z[z.d_rank.eq(3)].set_index("race_id").prob_mix) - z.prob_mix
    )
    z["top_idm"] = z.groupby("race_id").relative_idm_rank.rank(
        ascending=False, method="min"
    )
    z["top_mix"] = z.groupby("race_id").prob_mix.rank(ascending=False, method="min")
    z["loss"] = z.prev_finish.ge(4)
    z["narrow"] = z.loss & z.beaten.le(0.5 + 1e-7)
    z["finish_kick"] = z.loss & (z.prev_split_rank.le(3) | z.prev_late_move.ge(3))
    z["hidden"] = z.narrow | z.finish_kick
    z["against_front"] = z.prev_delta_sec.lt(-0.4) & z.prev_early.le(3)
    z["against_back"] = z.prev_delta_sec.gt(0.4) & z.prev_early.ge(7)
    z["bad"] = z.loss & (z.against_front | z.against_back)
    z["eased"] = z.bad & (
        (z.against_front & z.p_fast.lt(0.5) & z.predicted.ne("fast"))
        | (z.against_back & z.predicted.ne("slow") & z.p_slow.lt(0.5))
    )
    z["shape_back"] = z.loss & z.prev_early.ge(7) & z.prev_others_held.ge(2)
    z["shape_front"] = z.loss & z.prev_early.le(3) & z.prev_others_held.eq(0)
    z["shape_loss"] = z.shape_back | z.shape_front
    z["shape_eased"] = (z.shape_back & z.retain_shift.lt(0)) | (
        z.shape_front & z.retain_shift.ge(0)
    )
    z["less_pressure"] = (
        z.loss & z.prev_early.le(3) & z.fast_count.lt(z.prev_fast_count)
    )
    z["return_trip"] = (
        z.loss & z.prev_distance.ne(z.distance) & z.same_n.ge(2) & z.same_top.gt(0.3)
    )
    z["class_relief"] = z.loss & z.joken_code.map(
        dict(zip(["A1", "A3", "05", "10", "16", "OP"], range(6), strict=True))
    ).lt(z.prev_cls)
    z["reversal"] = (
        z.eased | z.shape_eased | z.less_pressure | z.return_trip | z.class_relief
    )
    z["stable"] = z.cv.le(0.08) & z.votes5.ge(6)
    z["pace_aligned"] = z.preferred.eq(z.predicted)
    z["up1"] = z.gain.ge(0.01) & z.experienced
    z["good_record"] = z.hist_credit.ge(1)
    z["course_fit"] = z.same_n.ge(2) & z.same_top.gt(0.3)
    z["former"] = (
        z.prev_valid & z.loss & (z.prev_finish.ge(6) | z.prev_finish.gt(z.market_rank))
    )
    j = z.source.eq("JRDB")
    assert (j & z.target).sum() == 38 and (j & z.old157).sum() == 157
    assert z.loc[j & z.unused & ~z.short, "race_id"].nunique() == 2031
    assert (j & z.unused & ~z.short & z.r45 & z.band).sum() == 1051
    return z, y


def families(z):
    a = z.unused & ~z.short
    b = a & z.band
    k = b & z.r45
    return dict(
        core=k,
        lower=k & z.d_gap.ge(1),
        six=b & z.d_rank.between(6, 7),
        top=b & z.d_rank.le(3) & z.d_gap.ge(1),
        fair=a & z.r45 & z.d_ev.between(0.8, 1),
        high=a & z.r45 & z.d_ev.gt(1.5) & z.d_ev.le(2),
        short=z.unused & z.short & z.r45 & z.band,
    )


def gates(z):
    near = z.d3gap.le(0.02) & z.d_rank.ge(4)
    return dict(
        all=z.d_rank.gt(0),
        near=near,
        mix_close=z.p3gap.le(0.03) & z.d_rank.ge(4),
        idm=z.top_idm.le(3),
        p3=z.top_mix.le(3),
        tight=z.d1gap.le(0.15),
        stable=z.stable,
        split=z.shape_votes.lt(6),
        narrow=z.narrow,
        kick=z.finish_kick,
        hidden=z.hidden,
        previous=z.good_record,
        against=z.bad,
        eased=z.eased,
        opposite=z.shape_loss,
        shape_eased=z.shape_eased,
        less_pressure=z.less_pressure,
        return_trip=z.return_trip,
        relief=z.reversal,
        near_hidden=near & z.hidden,
        near_history=near & z.good_record,
        stable_hidden=z.stable & z.hidden,
        mix_hidden=z.hidden & z.p3gap.le(0.03),
        up_hidden=z.up1 & z.hidden,
        up_relief=z.up1 & z.reversal,
        pace_hidden=z.pace_aligned & z.hidden,
        pace_relief=z.pace_aligned & z.reversal,
        course=z.course_fit,
        course_loss=z.course_fit & z.loss,
        earlier_credit=z.hist_credit.ge(2),
        loss=z.loss,
        contrast=z.former,
        proven=z.chase_n.ge(2) & z.chase_top.gt(0.3),
        lift=z.up1,
        aligned=z.pace_aligned & z.experienced,
        weak_lift=z.pace_aligned & z.gain.between(0, 0.00999999) & z.experienced,
        age_form=z.gain.ge(0.01) & z.all_n.between(1, 2),
        near_lift=near & z.up1,
        carry=z.lead_n.ge(2) & z.lead_top.gt(0.3),
        closer=z.strong_end_n.ge(1) & z.chase_drive.gt(0),
        restore=z.prev_finish.ge(6) & z.gain.gt(0),
    )


def grid(z):
    masks = {}
    tests = gates(z)
    for family, base in families(z).items():
        order = (
            z.loc[base]
            .sort_values(
                ["prob_mix", "d_rank", "horse_number"], ascending=[False, True, True]
            )
            .index
        )
        for track, m in [("all", z.d_rank.gt(0)), ("dirt", z.dirt), ("turf", ~z.dirt)]:
            for k, v in tests.items():
                idx = order[(m & v).loc[order].fillna(False).to_numpy(dtype=bool)]
                masks[family + "." + track + "." + k] = (
                    z.loc[idx, "race_id"].drop_duplicates().index
                )
    return masks


def select(z, y, flags):
    early = z.source.eq("JRDB") & z.race_date.lt("2024")
    records = {}
    for name, idx in flags.items():
        a = y.loc[idx[early.loc[idx]]]
        net = int(a.paid.sum() - 100 * len(a))
        records[name] = dict(
            n=len(a),
            hits=int(a.win.sum()),
            net=net,
            stress=net - int(a.paid.max() if len(a) else 0),
        )
    choices = {}
    for family in families(z):
        good = [
            k
            for k, v in records.items()
            if k.startswith(family + ".")
            and not k.endswith(".all")
            and v["n"] >= 20
            and v["hits"] >= 3
        ]
        best = max(
            good,
            key=lambda k: tuple(records[k][i] for i in ("stress", "net", "n")),
            default=None,
        )
        choices[family] = dict(
            best=best, pick=best if best and records[best]["stress"] > 0 else None
        )
    return dict(
        choices=choices,
        plan=PLAN,
        records=records,
        hashes={str(k): s.eh.sha(k) for k in [Path(__file__), OUT / "inputs.json"]},
    )


if __name__ == "__main__":
    z, y = load()
    plan = select(z, y, grid(z))
    assert not (OUT / "selection.json").exists()
    s.eh.write(OUT / "selection.json", plan)
    print(len(plan["records"]))
    for k, v in plan["choices"].items():
        print(k, v, plan["records"].get(v["best"]))
