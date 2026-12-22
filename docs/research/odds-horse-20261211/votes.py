"""Post hoc: who wins the first-place vote and who wins the race?"""

from pathlib import Path

import pandas as pd
import score_horse as sh
import select_horse as h


def main():
    z, y = h.load()
    plan = h.s.prev.read(h.OUT / "selection.json")
    assert plan == h.select(z, y)
    masks = sh.rules(z, h.grid(z), plan)
    raw = pd.read_parquet(h.s.prev.SRC)
    a = raw[[k + "_rank" for k in h.s.ARMS]]
    assert (a.eq(1).groupby(z.race_id).sum() == 1).all().all()
    z["first_votes"] = a.eq(1).sum(axis=1)
    z["d_j_shift"] = 100 * (raw.J_win - raw.D_win)
    z["avg_gap12"] = z.q1 - z.q2
    z["fav"] = masks["post.fav5"]
    z["opp"] = masks["post.opp5"]
    t = pd.concat([z, y], axis=1)
    out = []
    pairs = []
    for source, panel in t.groupby("source"):
        for period, u in sh.ev.subsets(panel):
            if not len(u) or period not in ("all", "early", "later"):
                continue
            days = sorted(u.race_date.unique())
            w = sh.ev.weights(len(days))
            ident = dict(source=source, period=period)
            if w is not None and u.fav.any():
                pairs.append(
                    dict(**ident, **sh.paired.compare(u, days, w, "fav", "opp"))
                )
            rev = u.order.eq("reverse")
            for scope, flag in {
                "reverse": u.two & rev & u.market_rank.eq(1),
                "fav": u.fav,
                "opp": u.opp,
                "reverse_other": ~u.two
                & rev
                & u.market_rank.eq(1)
                & u.avg_gap12.gt(0.05),
                "demoted": u.two & ~u.tie & u.role.eq("model_only") & u["diff"].ge(0.1),
                "demoted_new": u.two
                & ~u.tie
                & u.role.eq("model_only")
                & u["diff"].ge(0.1)
                & ~u.prior233
                & ~u.D,
            }.items():
                x = u[flag]
                for label, f in {
                    "all": x.d_rank.gt(0),
                    "none": x.first_votes.eq(0),
                    "some": x.first_votes.between(1, 7),
                    "all8": x.first_votes.eq(8),
                    "cv_low": x.cv.le(0.05),
                    "cv_high": x.cv.gt(0.05),
                    "shape6": x.shape_votes.ge(6),
                    "shape_lt6": x.shape_votes.lt(6),
                    "close": x.model_lead.le(0.04),
                    "wide": x.model_lead.gt(0.04),
                    "D1": x.d_rank.eq(1),
                    "D2": x.d_rank.eq(2),
                }.items():
                    r = x[f]
                    out.append(
                        dict(
                            **ident,
                            pool=scope,
                            segment=label,
                            shift=r.d_j_shift.mean(),
                            **sh.measures(r, days, w),
                        )
                    )
    dest = h.OUT
    for name, records in [("votes", out), ("swap_difference", pairs)]:
        pd.DataFrame(records).to_csv(
            dest / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    t[t.two & (t.avg_rank.le(2) | t.market_rank.le(2))][
        [
            "source",
            "race_date",
            "race_id",
            "decision",
            "horse_number",
            "horse_id",
            "order",
            "role",
            "avg_rank",
            "market_rank",
            "d_rank",
            "first_votes",
            "pair_votes",
            "shape_votes",
            "mean",
            "market",
            "avg_gap12",
            "d_j_shift",
            "cv",
            "rank_span",
            "low",
            "d_ev",
            "fav",
            "opp",
            "focus",
            "paid",
            "win",
            "refund",
        ]
    ].to_csv(dest / "pair_detail.csv", index=False, encoding="utf-8-sig")
    h.s.prev.write(
        dest / "supplement.json",
        {
            str(f): h.c.a.sha(f)
            for f in [
                Path(__file__),
                dest / "votes.csv",
                dest / "swap_difference.csv",
                dest / "pair_detail.csv",
            ]
        },
    )


if __name__ == "__main__":
    main()
