"""Previous opponents' next runs if the result was already available."""

import pandas as pd
import numpy as np
from chase import OUT, folder, KEY, write


def main():
    h = pd.read_parquet(
        folder("stretch") / "history.parquet", columns=KEY + ["date", "known", "finish"]
    ).sort_values(["horse_id", "date"])
    t = pd.read_parquet(OUT / "panel.parquet")
    z = pd.read_parquet(OUT / "flags.parquet")
    u = t[t.prior104 | z.C081].copy()
    u["group"] = np.select(
        [u.prior104, z.C088.loc[u.index]], ["104", "C088"], default="other"
    )
    u["evaluate_day"] = pd.to_datetime(u.race_date)
    u["row"] = u.index
    former = h.merge(
        pd.read_parquet(folder("break") / "panel.parquet", columns=KEY + ["cls"]),
        on=KEY,
        how="left",
        validate="1:1",
    )
    u = u.merge(
        former[["horse_id", "date", "race_id", "known", "cls"]].rename(
            columns={"race_id": "past_id", "date": "last_date", "cls": "past_class"}
        ),
        on=["horse_id", "last_date"],
        how="left",
        validate="m:1",
    )
    assert (u.known.lt(u.evaluate_day) | u.last_date.isna()).all()
    for key in ["finish", "known", "date"]:
        h["next_" + key] = h.groupby("horse_id")[key].shift(-1)
    opp = h[
        ["race_id", "horse_id", "finish", "next_known", "next_finish", "next_date"]
    ].rename(columns={"race_id": "past_id", "horse_id": "other_id"})
    a = u.merge(opp, on="past_id")
    a = a[(a.other_id != a.horse_id) & a.next_known.lt(a.evaluate_day)].copy()
    assert a.next_date.lt(a.evaluate_day).all() and a.next_date.gt(a.last_date).all()
    a["next_win"] = a.next_finish.eq(1)
    a["next_place"] = a.next_finish.between(1, 3)
    b = a.groupby("row").agg(
        observed=("other_id", "size"),
        opponent_wins=("next_win", "sum"),
        opponent_places=("next_place", "sum"),
    )
    u = u.join(b, on="row")
    u["evidence"] = np.select(
        [u.observed.isna(), u.opponent_wins.gt(0)],
        ["unknown", "winner"],
        default="no_winner",
    )
    u["change"] = np.sign(u.f_cls - u.past_class)
    u["days"] = (u.evaluate_day - u.last_date).dt.days
    write(
        u[
            "group source race_id name horse_id race_date past_id last_date days past_class f_cls change last_finish last_late_rank last_enemy enemy observed opponent_wins opponent_places evidence paid win".split()
        ],
        "opponents",
    )
    arr = []
    for key in ["evidence", "change", "win"]:
        for (src, g, v), part in u.groupby(["source", "group", key], dropna=False):
            arr.append(
                dict(
                    source=src,
                    scope=g,
                    factor=key,
                    level=v,
                    n=len(part),
                    wins=part.win.sum(),
                    roi=part.paid.mean(),
                    days=part.days.median(),
                    other_n=part.observed.sum(),
                    other_wins=part.opponent_wins.sum(),
                    other_placed=part.opponent_places.sum(),
                )
            )
    write(pd.DataFrame(arr), "opponent-groups")


if __name__ == "__main__":
    main()
