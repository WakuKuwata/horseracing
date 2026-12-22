"""Descriptive breakdown of the main hurdle split by prior starts and within-field IDM."""

import pandas as pd
import numpy as np
from .hurdle_split import c, h, OUT, PARTS


def run():
    training = c.sealed(c.read(OUT / "report.json"), "report_sha")
    meta = c.sealed(c.read(h.OUT / "inputs.json"), "input_sha")
    cards = h.OUT / "cards.parquet"
    assert (
        c.file_sha(cards) == meta["files"][cards.name]
        and training["inputs"] == meta["input_sha"]
    )
    profile = pd.read_parquet(cards, columns=h.KEYS + ["jump_starts", "idm"])
    out = []
    for part in PARTS:
        key = f"exp3_{part}_v7"
        src = OUT / (key + ".parquet")
        assert training["files"][key] == c.file_sha(src)
        rows = pd.read_parquet(src).merge(profile, on=h.KEYS, validate="one_to_one")
        assert len(rows) == 3777 and rows[["jump_starts", "idm"]].notna().all().all()
        rows["experience"] = pd.cut(
            rows.jump_starts, [-1, 0, 2, np.inf], labels=["first", "1-2", "3+"]
        )
        rows["idm_top3"] = (
            rows.groupby("race_id").idm.rank(ascending=False, method="min").le(3)
        )
        for period, block in [("all", rows), *rows.groupby(rows.race_date.str[:4])]:
            for (starts, top), s in block.groupby(
                ["experience", "idm_top3"], observed=True
            ):
                for k in ["top2", "place"]:
                    y = s[k].to_numpy(float)
                    a, b = s["base_" + k].to_numpy(), s["new_" + k].to_numpy()
                    dif = (b - y) ** 2 - (a - y) ** 2
                    out.append(
                        dict(
                            model="exp3_" + part,
                            period=period,
                            starts=starts,
                            idm_top3=top,
                            metric=k,
                            runners=len(s),
                            observed=y.mean(),
                            base=a.mean(),
                            new=b.mean(),
                            brier_delta=dif.mean(),
                            contribution=dif.sum() / len(block),
                        )
                    )
    frame = pd.DataFrame(out)
    totals = (
        frame[frame.period.eq("all")].groupby(["model", "metric"]).contribution.sum()
    )
    metrics = (
        pd.read_csv(OUT / "metrics.csv")
        .query("period=='main' and stage=='v7'")
        .set_index(["model", "metric"])
    )
    np.testing.assert_allclose(
        totals, metrics.loc[totals.index, "delta"], rtol=0, atol=1e-12
    )
    frame.to_csv(OUT / "segments.csv", index=False)
    print(
        frame.query("period=='all' and model=='exp3_idm' and metric=='top2'")
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
