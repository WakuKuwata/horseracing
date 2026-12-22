"""Post-hoc matched control. Treat the chosen candidate as a race filter."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_score import periods
from adapt_select import pick
from home_raw import KEY, check
from rider_score import ci, summary
from run_panel import OUT, PREV, save
from run_rules import masks


def main():
    check(OUT / "export.json")
    x = pd.read_parquet(OUT / "decision.parquet")
    a = masks(x)["pre47"]
    ids = x.race_id.isin(x.loc[a, "race_id"])
    pool = x.focus & x.experience
    d = pick(x, pool, "d_p")
    main = d & ids
    other = main & ~a
    m = dict(
        original=a,
        D=main,
        unchanged=a & d,
        before=a & ~d,
        switched=other,
        allD=d,
        outside=d & ~ids,
        Dvalue=main & x.consensus_ev.ge(1),
        Dlow=main & x.consensus_ev.lt(1),
    )
    for j in [3, 4, 6, 7]:
        f = masks(x)["test_pre" + str(j)]
        m["D" + str(j)] = d & x.race_id.isin(x.loc[f, "race_id"])
    assert main.sum() == a.sum() and not x.loc[main, "blocked"].any()
    v = pd.read_parquet(OUT / "settled.parquet")
    assert v[KEY].equals(x[KEY])
    rows = []
    for name, mask in m.items():
        for src in ["JRDB", "JRA"]:
            for per, t in periods(v[mask & x.source.eq(src)], True):
                if not len(t):
                    continue
                assert t.race_id.is_unique
                rec = dict(
                    source=src,
                    rule=name,
                    period=per,
                    **summary(t, True),
                    special=t.specific.sum(),
                    spay=t.loc[t.specific.eq(1), "paid"].sum(),
                    rear=t.behind_win.sum(),
                    front=t.joint.sum(),
                    rear_pay=t.loc[t.behind_win.eq(1), "paid"].sum(),
                    quote=t.quote.mean(),
                    rank=t.d_rank.mean(),
                    mean_price=t.low.mean(),
                )
                if name == "D":
                    b = v[a].set_index("race_id").loc[t.race_id]
                    assert np.array_equal(b.decision, t.decision)
                    diff = t.paid - b.paid.to_numpy()
                    low, high = ci(t, diff)
                    rec.update(delta=diff.mean(), lower=low, upper=high)
                rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "switch.csv", index=False)
    y = pd.read_csv(OUT / "target-ja.csv", dtype={"馬ID": str, "レースID": str})
    pair = v[main].set_index("race_id")
    u = y[y.レースID.map(pair.horse_id).eq(y.馬ID)].copy()
    z = y[y["選出_pre47"]].set_index("レースID")
    for k in ["馬名", "馬ID", "D順位", "平均勝率掛ける単勝", "対象勝利順位", "払戻円"]:
        u["元候補" + k] = u.レースID.map(z[k])
    assert len(u) == len(pair) and u.レースID.is_unique
    old = pd.read_csv(PREV / "combined-ja.csv", dtype={"馬ID": str, "レースID": str})
    j = u[u.オッズ出所.eq("JRDB")]
    assert set(j.レースID).isdisjoint(old.レースID)
    whole = pd.concat([old, j.assign(区分="事後検証D")[old.columns]], ignore_index=True)
    assert whole.レースID.is_unique
    whole.sort_values(["日付", "レースID"]).to_csv(
        OUT / "D-reference-ja.csv", index=False, encoding="utf-8-sig"
    )
    for src in ["JRDB", "JRA"]:
        u[u.オッズ出所.eq(src)].to_csv(
            OUT / ("D-" + src + "-ja.csv"), index=False, encoding="utf-8-sig"
        )
    save(
        "switch",
        [
            Path(__file__),
            OUT / "export.json",
            OUT / "switch.csv",
            *[OUT / ("D-" + k + "-ja.csv") for k in ["JRDB", "JRA", "reference"]],
        ],
    )


if __name__ == "__main__":
    main()
