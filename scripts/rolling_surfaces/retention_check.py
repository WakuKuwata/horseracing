"""Verify held-out predictions and export the research tables."""

import numpy as np
import pandas as pd

from .retention_inputs import K, EVENTS, OUT, ROOT, c, d
from .retention_dirt import mistakes, predict
from .hurdle_hold import OUT as JUMP, h


def check():
    proof = c.sealed(c.read(OUT / "report.json"), "report_sha")
    assert proof["source"] == c.file_sha(OUT / "inputs.parquet")
    assert proof["predictions"] == c.file_sha(OUT / "predictions.parquet")
    rows = pd.read_parquet(OUT / "inputs.parquet")
    rows = rows.join(mistakes(rows))
    pred = pd.read_parquet(OUT / "predictions.parquet")
    rows = rows.loc[rows.race_date.ge("2024")].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[K + EVENTS], pred[K + EVENTS])
    for anchor, fold in proof["folds"].items():
        future = rows.loc[rows.race_date.ge(anchor)]
        assert fold["last"] < anchor
        # Reproduce one field at a time, changing prices and removing results.
        for race in future.race_id.unique()[:3]:
            query = future.loc[future.race_id.eq(race)].drop(columns=EVENTS)
            for key, p in predict(
                query.assign(**d.f.parent.ODDS_PROBES), fold["params"]
            ).items():
                np.testing.assert_allclose(
                    p,
                    pred.loc[query.index, [key + "_" + e for e in EVENTS]],
                    rtol=0,
                    atol=1e-12,
                )
    jump = pd.read_parquet(JUMP / "locked_idm_v7.parquet").merge(
        pd.read_parquet(h.OUT / "cards.parquet", columns=K + ["jump_starts"]),
        on=K,
        validate="one_to_one",
    )
    old = jump.loc[jump.jump_starts.ge(3)]
    assert len(jump) == 3777 and len(old) == 2105
    for k in EVENTS:
        np.testing.assert_array_equal(old["base_" + k], old["new_" + k])

    def read(folder, report, table, prefix=""):
        receipt = c.sealed(c.read(folder / report), "evaluation_sha")
        path = folder / (prefix + table + ".csv")
        assert receipt["files"][table] == c.file_sha(path)
        return pd.read_csv(path)

    def dirt(name):
        return pd.concat(
            [
                read(OUT, "evaluation.json", name),
                read(OUT, "equal.json", name, "equal_"),
            ],
            ignore_index=True,
        )

    metrics = dirt("metrics").assign(surface="dirt", stage="final")
    hurdle = (
        read(JUMP, "evaluation.json", "metrics")
        .rename(columns={"from_day": "first", "to_day": "last"})
        .assign(surface="hurdle", control="current")
    )
    hurdle["period"] = hurdle.period.replace({"main": "all"})
    doc = c.ROOT / "docs/research/rolling-retention"
    pd.concat([metrics, hurdle], ignore_index=True).to_csv(
        doc.with_suffix(".csv"), index=False
    )
    dirt("age_groups").to_csv(str(doc) + "-ages.csv", index=False)
    assert ROOT == JUMP.parent
    chosen = metrics.loc[metrics.period.str.fullmatch(r"\d{4}")]
    print(
        "Annual passes vs both controls:",
        [m for m, t in chosen.groupby("model") if len(t) == 24 and t.delta.lt(0).all()],
    )
    print("Hurdle fixed:", len(old), "Dirt replays:", len(proof["folds"]) * 3)


if __name__ == "__main__":
    check()
