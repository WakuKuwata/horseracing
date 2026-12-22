"""Export the two post-hoc priority rules, with same-race controls and days."""

from pathlib import Path

import pandas as pd
from racesim_fit import KEY, OUT, check, store
from racesim_score import ci, load, periods


def main():
    check(OUT / "sensitivity.json")
    z, m = load()
    a = pd.read_parquet(OUT / "replicas.parquet")
    assert a[KEY].equals(z[KEY])
    rec = pd.read_csv(OUT / "favorite_ledger.csv", dtype={"race_id": str})
    df = pd.read_csv(OUT / "disagree-ja.csv", dtype={"レースID": str, "馬ID": str})
    df["人気馬再計算"] = df.レースID.map(rec.set_index("race_id").alt) * 100
    df["候補種別"] = df.市場首位.eq(df.馬番).map({True: "人気馬", False: "相手"})
    v = z[z.fav & z.race_id.isin(rec[rec.alt.lt(0.3)].race_id)]
    files = []
    res = []
    daily = []
    expected = pd.read_csv(OUT / "sensitivity.csv")
    for k, other in [("combined", z[a.pool8]), ("old", z[m.original])]:
        chosen = pd.concat([v, other[~other.race_id.isin(v.race_id)]]).sort_values(
            ["race_date", "race_id"]
        )
        assert chosen.race_id.is_unique
        t = (
            chosen[["race_id", "horse_number"]]
            .rename(columns={"race_id": "レースID", "horse_number": "馬番"})
            .merge(df, on=["レースID", "馬番"], validate="1:1")
        )
        assert len(t) == len(chosen) and (chosen.paid.to_numpy() == t.払戻円).all()
        p = OUT / (k + "-favorite-ja.csv")
        t.to_csv(p, index=False, encoding="utf-8-sig")
        files.append(p)
        for src, b in chosen.groupby("source"):
            for day, w in b.groupby("race_date"):
                daily.append(
                    dict(
                        source=src,
                        rule=k,
                        date=day,
                        n=len(w),
                        hits=w.win.sum(),
                        net=int(w.paid.sum() - 100 * len(w)),
                    )
                )
            for per, u in periods(b):
                if not len(u):
                    continue
                e = expected[
                    (expected.rule == k + "_favorite_first")
                    & (expected.period.astype(str) == per)
                    & (expected.source == src)
                ].iloc[0]
                assert e.n == len(u) and e.net == int(u.paid.sum() - len(u) * 100)
                for by, f in dict(
                    market=z.fav, D=z.dtop, sim=m.strict_sim, free=m.strict_free
                ).items():
                    ref = z[f].set_index("race_id").loc[u.race_id]
                    assert (ref.decision.to_numpy() == u.decision).all()
                    delta = u.paid - ref.paid.to_numpy()
                    lo, hi = ci(u, delta)
                    res.append(
                        dict(
                            rule=k,
                            source=src,
                            period=per,
                            alt=by,
                            change=delta.mean(),
                            lo=lo,
                            hi=hi,
                            reference=ref.paid.mean(),
                            matching=int((ref.horse_id.to_numpy() == u.horse_id).sum()),
                            n=len(u),
                            roi=u.paid.mean(),
                        )
                    )
    for k, rows in dict(comparison=res, combined_days=daily).items():
        p = OUT / (k + ".csv")
        pd.DataFrame(rows).to_csv(p, index=False)
        files.append(p)
    store("export", [Path(__file__), OUT / "sensitivity.json", *files])


if __name__ == "__main__":
    main()
