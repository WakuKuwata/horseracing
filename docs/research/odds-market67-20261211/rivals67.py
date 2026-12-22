"""Attribute lost K races to the actual winner, only for explanation."""

import pandas as pd
from profiles67 import load
from score67 import write


def main():
    x = load()
    j = x[x.source.eq("JRDB")]
    t = j[j.T079 & j.six & j.y_keep.eq(1) & ~j.win].copy()
    w = j[j.win & j.race_id.isin(t.race_id)].set_index("race_id")
    assert w.index.is_unique and len(w) == len(t)
    cols = "name s3 s4 real_finish rank_end f_runs f_idm_velocity f_gap_velocity f_work f_workout_rank f_cross f_rival_fast f_draw market_rank D_rank low turn_total".split()
    r = t[["race_id", "race_date", "kind", "y_fight", "track_code"] + cols].join(
        w[cols].add_prefix("winner_"), on="race_id", validate="1:1"
    )
    r["winner_front"] = r.winner_s4.le(3)
    r["winner_behind"] = r.winner_s4.gt(r.s4)
    r["winner_new"] = r.winner_f_runs.lt(2)
    r["winner_popular"] = r.winner_market_rank.le(3)
    r["winner_D"] = r.winner_D_rank.le(3)
    write(r, "lost-K.csv")
    rows = []
    for kind, g in r.groupby("kind"):
        for name in cols[1:]:
            own = g[name]
            other = g["winner_" + name]
            known = own.notna() & other.notna()
            if known.sum():
                rows.append(
                    dict(
                        kind=kind,
                        variable=name,
                        n=known.sum(),
                        horse=own[known].mean(),
                        winner=other[known].mean(),
                        higher=(other[known] > own[known]).sum(),
                    )
                )
    write(pd.DataFrame(rows), "winner-differences.csv")


if __name__ == "__main__":
    main()
