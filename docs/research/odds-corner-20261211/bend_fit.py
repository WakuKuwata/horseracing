"""Train point-in-time annual binary predictors. Top-three positions allow ties."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import pf
from bend_raw import KEY, OUT, check, s, save


def main():
    check(OUT / "panel.json")
    meta = s.eh.read(OUT / "panel.json")
    keep = "year distance track_code layout n_history last_avail reach_n reach_avg reach_hits convert_n convert_hits middle_n middle_hits sweep_n sweep_hits fast_n fast_avg start_avg midfour_n midfour_avg jump_n jump_avg".split()
    if len(sys.argv) > 1:
        q = pd.read_parquet(OUT / "panel.parquet")
        for y in range(int(sys.argv[1]), 2027, 2):
            tr = q.available.le(pd.Timestamp(y, 1, 1))
            assert q.loc[tr, "year"].max() < y
            test = q[q.evaluate & q.year.eq(y)]
            out = test[KEY + keep].copy()
            info = dict(year=y, through=q.loc[tr, "race_date"].max(), test=len(out))
            for label in [
                "reach",
                "convert",
                "behind",
                "fast",
                "start",
                "middle",
                "sweep",
                "hold",
                "jump",
                "three",
            ]:
                for prefix in (
                    ["base", "p"]
                    if label
                    in [
                        "reach",
                        "convert",
                        "behind",
                        "middle",
                        "sweep",
                        "fast",
                        "start",
                    ]
                    else ["p"]
                ):
                    cols = meta["base"] + (meta["extra"] if prefix == "p" else [])
                    assert set(cols).isdisjoint(
                        set(
                            meta["labels"]
                            + [
                                "available",
                                "won",
                                "s1",
                                "s2",
                                "s3",
                                "s4",
                                "pattern",
                                "evaluate",
                                "name",
                            ]
                        )
                    )
                    ok = tr & q[label].notna()
                    info[label] = [int(ok.sum()), int(q.loc[ok, label].sum())]
                    model = pf.model(
                        q,
                        cols,
                        q[label],
                        ok,
                        40 if label in ["convert", "behind", "reach"] else 27,
                    )
                    out[prefix + "_" + label] = pf.predict(model, test, cols)
            for k in ["base", "p"]:
                out[k + "_joint"] = out[k + "_reach"] * out[k + "_convert"]
                out[k + "_back"] = (1 - out[k + "_reach"]) * out[k + "_behind"]
                out[k + "_total"] = out[k + "_joint"] + out[k + "_back"]
            out["p_move"] = out.p_jump * (1 - out.p_three)
            out["p_stay"] = out.p_hold * out.p_three
            out["p_chain"] = out.p_move + out.p_stay
            out.to_parquet(OUT / f"year{y}.parquet", index=False)
            save(
                f"fit{y}",
                [Path(__file__), OUT / "panel.json", OUT / f"year{y}.parquet"],
                fold=info,
            )
            print(info, flush=True)
        return
    sources = [OUT / f"fit{y}.json" for y in range(2021, 2027)]
    for p in sources:
        check(p)
    pred = pd.concat(
        [pd.read_parquet(OUT / f"year{y}.parquet") for y in range(2021, 2027)],
        ignore_index=True,
    )
    assert pred.race_id.nunique() == 4030 and not pred.duplicated(KEY).any()
    assert np.isfinite(pred.filter(regex="^(p_|base_)").to_numpy()).all()
    pred.to_parquet(OUT / "pred.parquet", index=False)
    save(
        "fit",
        [Path(__file__), *sources, OUT / "pred.parquet"],
        folds=[s.eh.read(p)["fold"] for p in sources],
    )


if __name__ == "__main__":
    main()
