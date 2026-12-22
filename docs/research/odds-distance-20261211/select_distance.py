"""Distance strata and purchase screens. Same-day results are not read as features."""

from pathlib import Path

import extract_history as eh
import numpy as np
import pandas as pd

p, OUT = eh.p, eh.OUT
FEATS = [
    "frame",
    "early_observed_share",
    "early_fast_share",
    "form_first3f_frac_last",
    "form_first3f_frac_mean3",
    "form_last3f_frac_mean3",
    "form_early_pos_frac_mean3",
    "form_last_distance_gap",
    "form_last_same_surface",
    "previous_days_ago",
    "relative_idm_rank",
    "form_surface_starts",
    "workout_rank",
    "previous_finish_order",
    "age",
]
VENUES = dict(
    zip(
        range(1, 11),
        "札幌 函館 福島 新潟 東京 中山 中京 京都 阪神 小倉".split(),
        strict=True,
    )
)
PLAN = [
    "Frozen prior wide one-ticket panel. Split model 95/117 at 1400. Report favourite, baseline D and prior234 separately.",
    "Full data previously viewed. Dirt, distance bands and surface splits are exploratory. Only JRDB through 2023 in selector.",
    "One ticket per race, highest eligible D rank, no overlap with prior234 or D.",
    "Extensions: prior117; new races outside prior372 (strict gap>=3 EV>1.2 and relaxed gap>=1 EV>1.0); "
    "also report mid/long separately. New arms exclude all D races and all prior372 races.",
    "Min 15 early tickets, 2 wins, max net after zeroing single highest return at unchanged spend, "
    "then net and n. Skip unless stress positive. Later 2024+, annual and JRA separate.",
    "Post-race going, turn, corner, sectional times, payouts are descriptive only. No production changes.",
]


def load():
    for index in (p.OUT / "manifest.json", OUT / "receipts.json"):
        mapping = eh.read(index)
        assert all(
            eh.sha(Path(k)) == v for k, v in mapping.get("hashes", mapping).items()
        )
    tape = pd.read_csv(p.OUT / "tickets.csv", dtype={"horse_id": str, "race_id": str})
    r = pd.read_csv(p.OUT / "races.csv", dtype={"race_id": str})
    x = pd.concat(
        [pd.read_parquet(path, columns=p.KEY + p.CONTEXT + FEATS) for path in p.FILES]
    )
    hist = pd.read_parquet(OUT / "history.parquet")
    z = (
        tape.drop(columns=["paid", "win", "refund"])
        .merge(x, on=p.KEY, how="left", validate="1:1")
        .merge(hist, on=p.KEY, how="left", validate="1:1")
        .merge(
            r[["race_id", "wide_side", "wide_horse", "surface", "class_name"]],
            on="race_id",
            validate="m:1",
        )
        .copy()
    )
    assert len(z) == 60205 and z.field_size.eq(z.field_n).all()
    assert (z[p.KEY].to_numpy() == tape[p.KEY].to_numpy()).all()
    z["venue"] = z.venue_code.astype(int).map(VENUES)
    z["model_pick"] = z.wide_side.eq("model") & z.horse_number.eq(z.wide_horse)
    z["market_pick"] = z.wide_side.eq("market") & z.horse_number.eq(z.wide_horse)
    z["short"] = z.distance.le(1400)
    z["mid"] = z.distance.between(1401, 1800)
    z["long"] = z.distance.gt(1800)
    z["prior234"] = z.market_pick | (z.model_pick & z.short)
    z["extension"] = z.model_pick & ~z.short
    z["outside"] = (
        ~z.D_race
        & ~z.race_id.isin(z.loc[z.prior372, "race_id"])
        & ~z.short
        & z.d_rank.le(5)
    )
    z["first3"] = z.form_first3f_frac_mean3.astype(float)
    z["last3"] = z.form_last3f_frac_mean3.astype(float)
    z["pressure"] = z.early_fast_share.astype(float).where(
        z.early_observed_share.ge(0.5)
    )
    z["front_rank"] = z.groupby("race_id").first3.rank(method="min")
    z["front_count"] = z.first3.lt(0.25).groupby(z.race_id).transform("sum")
    z["change_m"] = z.distance.astype(float) - z.prev_m
    z["prior_ok"] = np.isclose(
        z.change_m.abs(), z.form_last_distance_gap, equal_nan=False
    ) & z.form_last_same_surface.eq(z.prev_track.eq(z.track_code).astype(float)).fillna(
        False
    )
    z["change_m"] = z.change_m.where(z.prior_ok)
    z["match"] = z.order.eq("only_first")
    z["wide_course"] = z.venue_code.astype(int).isin([4, 5, 7])
    z["outer"] = z.frame.ge(7)
    z["inner"] = z.frame.le(3)
    z["dirt"] = z.track_code.eq(2)
    z["large"] = z.field_n.ge(16)
    z["fast"] = z.first3.le(1 / 3)
    z["kick"] = z.last3.le(1 / 3)
    z["pace_high"] = z.pressure.ge(0.3)
    z["known"] = z.first3.notna() & z.pressure.notna()
    z["only"] = z.fast & z.known & (z.front_rank <= 2) & z.front_count.le(2)
    z["rest"] = z.previous_days_ago.astype(float)
    z["quarter"] = z.first3.lt(0.25)
    jr = z.source.eq("JRDB")
    assert [
        int((jr & m).sum())
        for m in [z.model_pick & z.short, z.extension, z.prior234, z.market_pick, z.D]
    ] == [95, 117, 234, 139, 151]
    return z, tape[["win", "paid", "refund"]]


def gates(z):
    return {
        "all": z.d_rank.gt(0),
        "early": z.fast,
        "not_early": z.first3.gt(1 / 3),
        "top2_speed": z.front_rank.le(2),
        "few_rivals": z["only"],
        "late": z.kick,
        "pressure": z.pace_high,
        "quiet": z.pressure.lt(0.3),
        "early_quiet": z.fast & z.pressure.lt(0.3),
        "late_pressure": z.kick & z.pace_high,
        "shorten": z.change_m.lt(0),
        "extend": z.change_m.gt(0),
        "same_distance": z.change_m.eq(0),
        "same_surface": z.form_last_same_surface.eq(1),
        "inside": z.inner,
        "outside": z.outer,
        "middle_frame": z.frame.between(4, 6),
        "large": z.large,
        "not_large": ~z.large,
        "maiden": z.class_name.eq("未勝利"),
        "won": ~z.class_name.isin(["未勝利", "新馬"]),
        "split": z.shape_votes.lt(6),
        "consensus": z.shape_votes.ge(6),
        "cv8": z.cv.le(0.08),
        "cv_high": z.cv.gt(0.08),
        "only_first": z.match,
        "rank3": z.d_rank.eq(3),
        "top3": z.d_rank.le(3),
        "back": z.d_rank.gt(3),
        "ev150": z.d_ev.gt(1.5),
        "upper_odds": z.low.ge(10),
        "lower_odds": z.low.lt(10),
        "two": z.two,
        "surface_exp": z.form_surface_starts.ge(3),
        "left_venues": z.wide_course,
    }


def groups(z):
    return {
        "prior": z.extension,
        "strict": z.outside & z.d_gap.ge(3) & z.d_ev.gt(1.2),
        "relaxed": z.outside & z.d_gap.ge(1) & z.d_ev.gt(1),
    }


def grid(z):
    flags = gates(z)
    for family, pool in groups(z).items():
        for side, mask in {
            "both": z.d_rank.gt(0),
            "dirt": z.dirt,
            "turf": ~z.dirt,
        }.items():
            idx = z.loc[pool & mask].sort_values(["d_rank", "horse_number"]).index
            for key, flag in flags.items():
                picked = (
                    z.loc[
                        idx[flag.loc[idx].fillna(False).to_numpy(dtype=bool)], "race_id"
                    ]
                    .drop_duplicates()
                    .index
                )
                yield family, side + "." + key, picked


def select(z, y):
    early = z.source.eq("JRDB") & z.race_date.lt("2024")
    scores = {k: {} for k in groups(z)}
    choices = {}
    for family, key, idx in grid(z):
        b = y.loc[idx[early.loc[idx]]]
        net = int(b.paid.sum() - 100 * len(b))
        scores[family][key] = dict(
            n=len(b),
            hits=int(b.win.sum()),
            net=net,
            stress=net - (int(b.paid.max()) if len(b) else 0),
        )
    for family, rows in scores.items():
        valid = [k for k, d in rows.items() if d["n"] >= 15 and d["hits"] >= 2]
        best = max(
            valid,
            key=lambda k: tuple(rows[k][m] for m in ("stress", "net", "n")),
            default=None,
        )
        choices[family] = dict(
            best=best, pick=best if best and rows[best]["stress"] > 0 else None
        )
    return dict(
        plan=PLAN,
        choices=choices,
        early=scores,
        hashes={
            str(f): eh.sha(f)
            for f in [
                Path(__file__),
                p.OUT / "manifest.json",
                OUT / "receipts.json",
                *p.FILES,
            ]
        },
    )


if __name__ == "__main__":
    z, y = load()
    plan = select(z, y)
    assert not (OUT / "selection.json").exists()
    eh.write(OUT / "selection.json", plan)
    for k, s in plan["choices"].items():
        print(k, s, plan["early"][k].get(s["best"]))
    print(
        "missing signed change",
        ((~z.prior_ok) & z.form_last_distance_gap.notna()).sum(),
    )
