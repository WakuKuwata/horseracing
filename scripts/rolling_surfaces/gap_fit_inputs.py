"""Read only four pre-race fields from the JRDB archives. No prices or outcomes."""

from pathlib import Path
from unittest.mock import patch
import pandas as pd
from . import gap_research_inputs as source
from .gap_research_inputs import c, K, LONG, AR

OUT = AR / "gap-fit-v1"
FEATURES = ["cha_paired_result", "cha_last_index", "nyukyu_nth", "cyb_course_slope"]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [LONG / f"year={year}/features.parquet" for year in range(2007, 2024)]
    keys = pd.concat(
        [pd.read_parquet(path, columns=K) for path in paths], ignore_index=True
    )
    assert not keys.duplicated(K).any()
    days = set(keys.race_date)
    with patch.object(source, "KY", {"entry": "nyukyu_nth"}):
        kyi, proof = source.extra(days)
    print("KYI", len(kyi), flush=True)
    pieces = []
    versions = []
    for year in range(2007, 2024):
        table, records = source.workouts({d for d in days if d.startswith(str(year))})
        versions.extend(records)
        pieces.append(
            table[
                [
                    "race_date",
                    "race_id",
                    "horse_number",
                    FEATURES[0],
                    FEATURES[1],
                    FEATURES[3],
                ]
            ]
        )
        print(year, len(table), flush=True)
    rows = keys.merge(kyi, on=K, how="left", validate="1:1", indicator=True)
    assert rows.pop("_merge").eq("both").all()
    rows = rows.merge(
        pd.concat(pieces),
        on=["race_date", "race_id", "horse_number"],
        how="left",
        validate="1:1",
    )[K + FEATURES]
    for f in FEATURES:
        rows[f] = pd.to_numeric(rows[f], errors="coerce").astype("float64")
    assert rows.cha_paired_result.dropna().isin([1, 2, 3]).all()
    assert rows.cyb_course_slope.dropna().isin([0, 1]).all()
    pd.testing.assert_frame_equal(rows[K], keys, check_dtype=False, check_exact=True)
    rows.loc[rows.nyukyu_nth.lt(1), "nyukyu_nth"] = float("nan")
    tmp = OUT / "inputs.tmp"
    path = OUT / "inputs.parquet"
    rows.to_parquet(tmp, index=False)
    counts = rows.groupby(rows.race_date.str[:4])[FEATURES].count()
    print(counts)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                sha=c.file_sha(tmp),
                rows=len(rows),
                columns=FEATURES,
                source=c.file_sha(Path(__file__)),
                reader=c.file_sha(Path(source.__file__)),
                keys={str(p): c.file_sha(p) for p in paths},
                kyi=proof,
                workouts=versions,
                counts=counts.to_dict(),
            ),
            "input_sha",
        ),
    )
    tmp.replace(path)


if __name__ == "__main__":
    build()
