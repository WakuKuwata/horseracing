import numpy as np
import pandas as pd

from scripts.jrdb_archive200 import stable_recency_pedigree as study


def test_progeny_excludes_the_target_and_waits_for_result_availability():
    history = pd.DataFrame(
        {
            "horse_id": ["target", "sibling", "sibling"],
            "sire_id": ["sire"] * 3,
            "race_date": ["2025-01-01", "2025-01-01", "2025-01-05"],
            "sample": [1, 1, 1],
            "win_residual": [0.7, -0.2, 0.8],
            "place_residual": [0.4, -0.6, 0.4],
        }
    )
    query = pd.DataFrame(
        {
            "horse_id": ["target"] * 4,
            "sire_id": ["sire"] * 4,
            "race_date": ["2025-01-07", "2025-01-08", "2025-01-11", "2025-01-12"],
        }
    )
    actual = study._progeny(query, history, "sire", ("sire_id",), 12)

    np.testing.assert_allclose(actual.ped_sire_support, [np.nan, 1, 1, 2])
    np.testing.assert_allclose(
        actual.ped_sire_win, [np.nan, -0.2 / 13, -0.2 / 13, 0.6 / 14]
    )


def test_parent_name_alone_cannot_create_a_pedigree_identity():
    record = bytearray(b" " * 290)
    name = study._RAW_FIELDS["sire_name"].slice
    birth_year = study._RAW_FIELDS["sire_birth_year"].slice
    record[name.start : name.start + 5] = b"Horse"
    assert study._pedigree_identity(bytes(record), 1, "sire", 2016) is None

    record[birth_year] = b"2000"
    assert study._pedigree_identity(bytes(record), 1, "sire", 2016) == "2000/Horse"

    record[birth_year] = b"2020"
    assert study._pedigree_identity(bytes(record), 1, "sire", 2016) is None
