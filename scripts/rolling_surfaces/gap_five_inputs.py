"""Pre-race workout inputs for the two full turf foundation refits."""

from pathlib import Path

import numpy as np
import pandas as pd
from . import gap_research_inputs as data
from .gap_fit_inputs import K, c, OUT as PRIOR

OUT = PRIOR.parent / "gap-five-v1"
PAIR = ["cha_won", "cha_even", "cha_behind"]
ARMS = {
    "two": PAIR
    + [
        "partner_class",
        "partner_age",
        "work_effort",
        "partner_effort",
        "effort_gap",
        "won_class",
        "won_gap",
    ],
    "three": [
        "cha_last_index",
        "cyb_week_before_index",
        "min_work_rank",
        "work_rank_change",
    ],
}
LEVELS = {"A1": -2, "A2": -1, "A3": 0, "05": 1, "10": 2, "16": 3, "OP": 4}
KEY = ["race_date", "race_id", "horse_number"]


def features(x):
    known = x.cha_paired_result.notna()
    d = x[K].copy()
    for i, f in enumerate(PAIR, 1):
        d[f] = x.cha_paired_result.eq(i).astype(float)
    assert d[PAIR].sum(axis=1).eq(known).all()
    d["partner_class"] = x.cha_paired_class.map(LEVELS).where(known)
    d["partner_age"] = x.cha_paired_age.where(known & x.cha_paired_age.between(2, 12))
    # A larger value means a harder effort. Zero and blanks are unknown.
    for f, k in (
        ("work_effort", "cha_work_kind"),
        ("partner_effort", "cha_paired_kind"),
    ):
        v = pd.to_numeric(x[k], errors="coerce")
        d[f] = (4 - v).where(v.isin([1, 2, 3]) & known)
    d["effort_gap"] = d.partner_effort - d.work_effort
    d["won_class"] = d.cha_won * d.partner_class
    d["won_gap"] = d.cha_won * d.effort_gap
    d["cha_last_index"] = x.cha_last_index
    d["cyb_week_before_index"] = x.cyb_week_before_index.where(
        x.race_date.ge("2019-03-25")
    )
    by = d.groupby("race_id")
    last = by.cha_last_index.rank(pct=True)
    week = by.cyb_week_before_index.rank(pct=True)
    d["min_work_rank"] = np.minimum(week, last)
    d["work_rank_change"] = last - week
    names = ARMS["two"] + ARMS["three"]
    assert not np.isinf(d[names].to_numpy(float)).any()
    assert d.loc[d.race_date.lt("2019-03-25"), ARMS["three"][1:]].isna().all().all()
    d[names] = d[names].astype("float32")
    return d


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ref = c.sealed(c.read(PRIOR / "inputs.json"), "input_sha")
    assert ref["sha"] == c.file_sha(PRIOR / "inputs.parquet")
    assert ref["reader"] == c.file_sha(data.__file__)
    z = pd.read_parquet(
        PRIOR / "inputs.parquet", columns=K + ["cha_paired_result", "cha_last_index"]
    )
    rows = []
    versions = []
    keep = [
        "cha_paired_class",
        "cha_paired_age",
        "cha_work_kind",
        "cha_paired_kind",
        "cyb_week_before_index",
    ]
    for year, part in z.groupby(z.race_date.str[:4]):
        full, proof = data.workouts(set(part.race_date))
        versions.extend(proof)
        rows.append(part.merge(full[KEY + keep], on=KEY, how="left", validate="1:1"))
    assert sorted(versions, key=lambda x: (x["day"], x["kind"])) == sorted(
        ref["workouts"], key=lambda x: (x["day"], x["kind"])
    )
    frame = pd.concat(rows, ignore_index=True)
    x = features(frame)
    np.testing.assert_array_equal(x[K], z[K])
    path = OUT / "workouts.parquet"
    x.to_parquet(path, index=False)
    counts = x.groupby(x.race_date.str[:4])[ARMS["two"] + ARMS["three"]].count()
    print(counts.tail().to_string())
    c.write(
        OUT / "workouts.json",
        c.seal(
            dict(
                code=c.file_sha(Path(__file__)),
                source=ref["input_sha"],
                sha=c.file_sha(path),
                counts=counts.to_dict(),
                arms=ARMS,
            ),
            "input_sha",
        ),
    )


if __name__ == "__main__":
    main()
