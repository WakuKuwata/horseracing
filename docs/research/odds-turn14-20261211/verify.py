"""Cross-check ticket exports from stored keys and quoted prices."""

import json
import re
import pandas as pd
from turn import HERE, OUT, PREV, sha, folder, ONE
from settle import write


def main():
    x = pd.read_parquet(OUT / "audit.parquet")
    f = json.loads((HERE / "fit.json").read_text())
    assert f["code"] == sha(HERE / "turn.py")
    for name in ["pred", "facts"]:
        assert f[name] == sha(OUT / (name + ".parquet"))
    assert f["inputs"]["class"] == sha(ONE / "panel.parquet")
    for k, v in json.loads((HERE / "result.json").read_text())["hashes"].items():
        path = (
            OUT / k
            if k.endswith(".parquet")
            else PREV / k
            if k == "result.json"
            else HERE / k
        )
        assert sha(path) == v
    assert len(x) == 60205 and x[x.existing].race_id.is_unique
    x["active"] = (
        x.distance.eq(1400)
        & x.D_rank.between(4, 7)
        & x.market_rank.le(7)
        & x.keep.ge(0.2)
    )
    p = x[
        x.active
        & (x.low * x.turn_total >= 1)
        & (x[["D_ev", "A_ev", "mean_ev"]].max(axis=1) < 2)
        & ~x.race_id.isin(x[x.existing].race_id)
    ]
    p = p.sort_values(
        ["turn_path", "horse_number"], ascending=[False, True]
    ).drop_duplicates("race_id")
    assert set(p.index) == set(x[x.T079].index)
    old = x[x.source.eq("JRDB") & x.old171]
    assert (
        len(old) == 171
        and len(old[old.distance.eq(1400) & old.class_name.eq("1勝")]) == 27
    )
    for key, mask, n, w, pay in [
        ("one84", old.class_name.eq("1勝"), 84, 20, 13850),
        ("1400m53", old.distance.eq(1400), 53, 13, 9230),
    ]:
        a = old[mask]
        assert (len(a), a.win.sum(), a.paid.sum()) == (n, w, pay)
        prior = pd.read_csv(HERE / "prior.csv", dtype={"race_id": str, "horse_id": str})
        write(prior[prior.race_id.isin(a.race_id)], key + ".csv")
    for source, sizes in [
        ("JRDB", [(636, 76, 71670), (160, 14, 21960), (82, 11, 18880)]),
        ("JRA", [(25, 0, 0), (10, 0, 0), (7, 0, 0)]),
    ]:
        z = pd.read_csv(HERE / (source + "-expanded.csv"), dtype={"レースID": str})
        assert z.レースID.is_unique and not z.レースID.isin(x[x.existing].race_id).any()
        a = z[z.条件.eq("T079")]
        b = a[a.クラス.ne("未勝利")]
        for t, ref in zip([z, a, b], sizes):
            assert (len(t), t.的中.sum(), t.払戻円.sum()) == ref
        write(b, source + "-without-maiden.csv")
    if (HERE / "README.md").exists():
        for dest in re.findall(r"\]\(([^)]+)\)", (HERE / "README.md").read_text()):
            assert (HERE / dest).is_file(), dest
    inputs = [
        folder("sustain") / "panel.parquet",
        folder("dual") / "audit.parquet",
        PREV / "learn.py",
        PREV.parent / "odds-escape-20261211" / "train.py",
    ]
    (HERE / "verified.json").write_text(
        json.dumps(
            {
                "hashes": {
                    str(q): sha(q)
                    for q in inputs
                    + sorted(HERE.glob("*.py"))
                    + sorted(HERE.glob("*.csv"))
                }
            },
            indent=2,
        )
        + "\n"
    )
    print("Verified.")


if __name__ == "__main__":
    main()
