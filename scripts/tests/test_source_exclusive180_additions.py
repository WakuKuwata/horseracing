"""Raw-only regeneration and full-key binding, using invented member bytes."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import make_member_receipt
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.source_exclusive180.additions import decode_year


def member(store, kind, fields, day="2026-11-08"):
    layout = research_layout(kind)
    data = bytearray(b" " * (layout.record_length - 2))
    for field in layout.fields:
        if field.name in fields:
            value = str(fields[field.name]).encode("cp932")
            data[field.slice] = value.ljust(field.length)
    raw = bytes(data) + b"\r\n"
    store.put_blob(raw)
    return make_member_receipt(
        None,
        f"{kind}261108.txt",
        raw,
        kind=kind,
        data_date=day,
        imported_at="2026-11-10T01:00:00Z",
        source_ref=hashlib.sha256(raw).hexdigest(),
    )


def inputs(tmp_path):
    store = ArtifactStore(tmp_path)
    base = pd.DataFrame(
        [
            {
                "race_id": "202605050201",
                "horse_id": f"202000000{n}",
                "horse_number": n,
                "race_date": "2026-11-08",
                "days_since_last": 70.0,
            }
            for n in (1, 2)
        ]
    )
    members = [
        member(
            store,
            "KYI",
            {
                "race_key": "05265201",
                "horse_number": n,
                "blood_reg_no": f"2000000{n}",
                "starts_since_entry": "02",
                "entry_date": "20261025",
                "provided_stable_days": "014",
                "rest_reason": "01",
            },
        )
        for n in (1, 2)
    ]
    members.append(
        member(
            store,
            "CYB",
            {
                "race_key": "05265201",
                "horse_number": 1,
                "workout_index": "060",
                "week_before_index": "052",
                "course_type": "1",
                "training_type": "99",
                "quantity_grade": "A",
            },
        )
    )
    return base, members, store


def test_raw_members_regenerated_on_native_keys(tmp_path):
    base, members, store = inputs(tmp_path)
    got, proof = decode_year(base, members, store)
    assert len(got) == 2
    assert got.jrdb179_stable_days.tolist() == [14, 14]
    assert got.jrdb179_second_in_stable.tolist() == [1, 1]
    assert got.jrdb179_stable_days_x_rest56.tolist() == [14, 14]
    assert got.jrdb179_workout_minus_week_before.iloc[0] == 8
    assert np.isnan(got.jrdb179_workout_index.iloc[1])
    assert got.jrdb179_training_type.isna().all()
    assert got.jrdb179_course_type.iloc[0] == "1"
    assert proof["decode_counts"]["kyi_rows"] == 2


def test_raw_identity_mismatch_never_moves_value_to_another_horse(tmp_path):
    base, members, store = inputs(tmp_path)
    base.loc[0, "horse_id"] = "2020000009"
    got, proof = decode_year(base, members, store)
    assert got.loc[0].filter(like="jrdb179_").isna().all()
    assert (
        proof["binding"].get("horse_id_mismatch", 0)
        or got.jrdb179_stable_days.isna().sum() == 1
    )


def test_receipt_mutation_or_ambiguous_kyi_refused(tmp_path):
    base, members, store = inputs(tmp_path)
    with pytest.raises(ValueError, match="AMBIGUOUS"):
        decode_year(base, members + [members[0]], store)
    members[0]["filename_date"] = "2026-11-07"
    with pytest.raises(ValueError, match="RECEIPT_CHANGED"):
        decode_year(base, members, store)
