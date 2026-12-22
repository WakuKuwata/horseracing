"""Carry forward same JRDB workout inputs and extend through 2025."""

from pathlib import Path
import pandas as pd
import numpy as np
from .gap_fit_inputs import OUT as PREV, K, c, LONG, source

OUT = PREV.parent / "four-check-v1"
FIELDS = ["cha_last_index", "cyb_course_slope"]
DATES = ["2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01"]


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    ref = c.sealed(c.read(PREV / "inputs.json"), "input_sha")
    assert ref["sha"] == c.file_sha(PREV / "inputs.parquet")
    assert ref["reader"] == c.file_sha(source.__file__)
    old = pd.read_parquet(PREV / "inputs.parquet", columns=K + FIELDS)
    files = [LONG / f"year={year}/features.parquet" for year in (2024, 2025)]
    keys = pd.concat([pd.read_parquet(p, columns=K) for p in files], ignore_index=True)
    dates = set(keys.race_date)
    raw, proof = source.workouts(dates)
    assert len(proof) == len(dates) * 2
    join = ["race_date", "race_id", "horse_number"]
    new = keys.merge(raw[join + FIELDS], on=join, how="left", validate="1:1")
    new[FIELDS] = new[FIELDS].astype(float)
    np.testing.assert_array_equal(keys, new[K])
    assert new.cyb_course_slope.dropna().isin([0, 1]).all()
    assert old.race_date.max() < new.race_date.min()
    frame = pd.concat([old, new], ignore_index=True)
    assert not frame.duplicated(K).any()
    path = OUT / "inputs.parquet"
    frame.to_parquet(path, index=False)
    counts = new.groupby(new.race_date.str[:4])[FIELDS].count()
    c.write(
        path.with_suffix(".json"),
        c.seal(
            dict(
                sha=c.file_sha(path),
                code=c.file_sha(Path(__file__)),
                old=ref["input_sha"],
                keys={str(f): c.file_sha(f) for f in files},
                sources=proof,
                counts=counts.to_dict(),
            ),
            "input_sha",
        ),
    )
    print(len(frame), counts)


if __name__ == "__main__":
    prepare()
