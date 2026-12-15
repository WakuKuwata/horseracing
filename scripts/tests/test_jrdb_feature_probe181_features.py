"""Leakage, framing, unknowns and native-key tests with invented original bytes."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from horseracing_scrape.jrdb.research179.layouts import research_layout
from horseracing_scrape.jrdb.research179.receipts import make_member_receipt
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_feature_probe181 import features as F


def base_rows(days=("2026-10-04", "2026-10-10", "2026-10-11", "2026-10-18")):
    return pd.DataFrame(
        {
            "race_id": f"202605050{r}01",
            "horse_id": f"202000000{n}",
            "horse_number": n,
            "race_date": day,
            "field_size": 2.0,
            "result_status": "finished",
            "days_since_last": 7.0,
        }
        for r, day in enumerate(days, 1)
        for n in (1, 2)
    )


def sed_rows(base):
    rows = base[F.KEYS].copy()
    rows["head_count"] = 2
    rows["finish_order"] = [2, 1] * (len(rows) // 2)
    rows["corner_1"] = [2, 1] * (len(rows) // 2)
    rows["corner_2"] = [1, 2] * (len(rows) // 2)
    rows["corner_3"] = np.nan
    rows["corner_4"] = np.nan
    rows["first_3f"] = [36.0, 35.0] * (len(rows) // 2)
    rows["last_3f"] = [34.0, 35.0] * (len(rows) // 2)
    return rows


def test_final_corner_uses_last_packed_position_and_first3f_is_complete_field_only():
    base = base_rows(("2026-10-04",))
    facts, audit = F.build_sed_facts(base, sed_rows(base))
    assert facts.early_position_frac.tolist() == [1.0, 0.5]
    assert facts.final_recorded_position_frac.tolist() == [0.5, 1.0]
    assert facts.position_gain_frac.tolist() == [0.5, -0.5]
    assert facts.finish_gain_from_final_corner_frac.tolist() == [-0.5, 0.5]
    assert facts.estimated_first3f_rank_frac.tolist() == [1.0, 0.5]
    assert facts.last3f_rank_frac.tolist() == [0.5, 1.0]
    assert audit["first3f_complete_field_rows"] == 2


@pytest.mark.parametrize(
    "mutation", ["missing_row", "missing_time", "zero_time", "infinite_time"]
)
def test_one_invalid_clock_hides_whole_source_race_rank(mutation):
    base = base_rows(("2026-10-04",))
    sed = sed_rows(base)
    if mutation == "missing_row":
        sed = sed.iloc[:1]
    else:
        sed.loc[1, "first_3f"] = {
            "missing_time": np.nan,
            "zero_time": 0.0,
            "infinite_time": np.inf,
        }[mutation]
    facts, _ = F.build_sed_facts(base, sed)
    assert facts.estimated_first3f_rank_frac.isna().all()


def test_zero_blank_corner_is_unknown_instead_of_a_front_position():
    base = base_rows(("2026-10-04",))
    sed = sed_rows(base)
    sed.loc[0, ["corner_1", "corner_2"]] = 0
    facts, _ = F.build_sed_facts(base, sed)
    assert pd.isna(facts.loc[0, "early_position_frac"])
    assert pd.isna(facts.loc[0, "final_recorded_position_frac"])


def test_missing_first_slot_is_not_backfilled_from_a_later_corner():
    base = base_rows(("2026-10-04",))
    sed = sed_rows(base)
    sed.loc[0, "corner_1"] = 0
    facts, _ = F.build_sed_facts(base, sed)
    assert pd.isna(facts.loc[0, "early_position_frac"])
    assert pd.isna(facts.loc[0, "position_gain_frac"])
    assert facts.loc[0, "final_recorded_position_frac"] == 0.5


def test_nonfinished_horse_has_no_finish_gain_even_with_numeric_order():
    base = base_rows(("2026-10-04",))
    base.loc[0, "result_status"] = "disqualified"
    facts, _ = F.build_sed_facts(base, sed_rows(base))
    assert pd.isna(facts.loc[0, "finish_gain_from_final_corner_frac"])


def test_seven_day_boundary_excludes_six_day_and_current_results():
    base = base_rows()
    facts, _ = F.build_sed_facts(base, sed_rows(base))
    p, _ = F.build_p_features(base, facts)
    assert p.iloc[:4].isna().all().all()  # debut and the six-day repeat
    assert p.loc[4, "jrdb181_p_days_since_source_race"] == 7
    assert p.loc[6, "jrdb181_p_eligible_source_count_max3"] == 3
    assert p.loc[6, "jrdb181_p_days_since_source_race"] == 7
    # Changing current source facts cannot change that same race's inputs.
    facts.loc[4:5, list(F.METRICS)] = 0.12345
    altered, _ = F.build_p_features(base, facts)
    pd.testing.assert_frame_equal(p.iloc[:6], altered.iloc[:6])
    assert not p.iloc[6:].equals(altered.iloc[6:])


def test_last3_mean_uses_valid_values_and_keeps_source_count_separate():
    base = base_rows()
    facts, _ = F.build_sed_facts(base, sed_rows(base))
    facts.loc[0, "early_position_frac"] = np.nan
    facts.loc[2, "early_position_frac"] = 0.2
    facts.loc[4, "early_position_frac"] = 0.6
    p, audit = F.build_p_features(base, facts)
    assert p.loc[6, "jrdb181_p_mean3_early_position_frac"] == pytest.approx(0.4)
    assert p.loc[6, "jrdb181_p_eligible_source_count_max3"] == 3
    assert audit["valid_previous_measurements"]["early_position_frac"] >= 1


def test_output_order_is_input_order_and_future_mutation_is_blocked():
    base = base_rows()
    facts, _ = F.build_sed_facts(base, sed_rows(base))
    p, _ = F.build_p_features(base, facts)
    order = [6, 1, 3, 2, 0, 7, 4, 5]
    shuffled = base.iloc[order].reset_index(drop=True)
    got, _ = F.build_p_features(shuffled, facts.sample(frac=1, random_state=2))
    pd.testing.assert_frame_equal(got, p.iloc[order].reset_index(drop=True))
    with pytest.raises(ValueError, match="LAG_NOT_REGISTERED"):
        F.build_p_features(base, facts, lag_days=0)


def encode_sed(**fields):
    data = bytearray(b" " * (F.SED_LAYOUT.record_length - 2))
    data[:8] = b"05265101"
    for f in F.SED_LAYOUT.fields:
        if f.name in fields:
            value = str(fields[f.name]).encode("cp932")
            assert len(value) <= f.length
            data[f.slice] = value.rjust(f.length)
    return bytes(data) + b"\r\n"


def test_sed_decode_uses_blood_id_no_translation_or_provider_index():
    raw = encode_sed(
        horse_number="01",
        blood_reg_no="20000001",
        race_date="20261107",
        head_count="02",
        corner_1="02",
        corner_2="01",
        first_3f="351",
        last_3f="340",
        finish_order="02",
    )
    got = F.decode_sed_bytes(raw, day="2026-11-07")
    assert got[0]["horse_id"] == "2020000001"
    assert float(got[0]["first_3f"]) == 35.1
    assert "jrdb_indices" not in got[0]
    with pytest.raises(ValueError, match="DAY_DIFFERS"):
        F.decode_sed_bytes(raw, day="2026-11-08")
    with pytest.raises(ValueError, match="FRAMING"):
        F.decode_sed_bytes(raw[:-3] + b"\r\n", day="2026-11-07")


def test_selected_formal_source_must_match_the_native_canonical_watermark(tmp_path):
    raw = encode_sed(
        horse_number="01",
        blood_reg_no="20000001",
        race_date="20261107",
        head_count="02",
    )
    source = tmp_path / "source.txt"
    source.write_bytes(raw)
    sha = F.file_sha(source)
    receipt = {
        "kind": "SED",
        "edition": "formal",
        "source": "jrdb",
        "selected": True,
        "status": "applied",
        "data_date": "2026-11-07",
        "sha256": sha,
    }
    refs = [
        {
            "path": str(source),
            "receipt": receipt,
            "receipt_sha": F.identity_sha(receipt),
        }
    ]
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(refs))
    watermark = [
        {
            "kind": "SED",
            "data_date": "2026-11-07",
            "sha256": sha,
            "bytes_verified": True,
            "source": "jrdb",
        }
    ]
    provenance = {
        "canonical_raw_watermark": watermark,
        "canonical_raw_watermark_sha": F.identity_sha(watermark),
    }
    frame, _ = F.read_sed_sources(selected, provenance=provenance)
    assert len(frame) == 1
    watermark[0]["sha256"] = "a" * 64
    provenance["canonical_raw_watermark_sha"] = F.identity_sha(watermark)
    with pytest.raises(ValueError, match="CANONICAL_ORIGINAL_DIFFERS"):
        F.read_sed_sources(selected, provenance=provenance)


def test_finished_raw_order_cannot_differ_from_native_label():
    base = base_rows(("2026-10-04",))
    base["finish_order"] = [2.0, 1.0]
    sed = sed_rows(base)
    F.build_sed_facts(base, sed)
    sed.loc[0, "finish_order"] = 1
    with pytest.raises(ValueError, match="FINISH_LABEL_DIFFERS"):
        F.build_sed_facts(base, sed)


def research_member(store, kind, fields, day="2026-11-07"):
    layout = research_layout(kind)
    data = bytearray(b" " * (layout.record_length - 2))
    for field in layout.fields:
        if field.name in fields:
            data[field.slice] = (
                str(fields[field.name]).encode("cp932").ljust(field.length)
            )
    raw = bytes(data) + b"\r\n"
    store.put_blob(raw)
    parent = {
        "receipt_id": "a" * 64,
        "archive_sha256": "b" * 64,
        "requested_variant": "daily",
        "source_stage": "SINGLE_FILE",
        "requested_kind": kind,
        "requested_date": day,
        "fetched_at": "2026-11-06T10:00:00+00:00",
        "processing_completed_at": "2026-11-06T10:00:00+00:00",
    }
    return make_member_receipt(
        parent, kind + "261107.txt", raw, kind=kind, data_date=day
    )


def test_t1_redecodes_raw_and_binds_blood_registration_only(tmp_path):
    store = ArtifactStore(tmp_path)
    base = base_rows(("2026-11-07",))
    base["race_id"] = "202605050101"
    kyi = [
        research_member(
            store,
            "KYI",
            {"race_key": "05265101", "horse_number": n, "blood_reg_no": f"2000000{n}"},
        )
        for n in (1, 2)
    ]
    cha = research_member(
        store,
        "CHA",
        {
            "race_key": "05265101",
            "horse_number": 1,
            "weekday": "水",
            "workout_date": "20261104",
            "reps": 1,
            "furlongs": 5,
            "work_kind": "3",
            "course": "99",
            "work_state": "99",
            "paired_class": "99",
            "ten_raw": "777",
            "workout_index": "999",
        },
    )
    got, audit = F.build_t_year(base, [*kyi, cha], store)
    assert got.loc[0, "jrdb179_workout_days"] == 3
    assert got.loc[0, "jrdb179_reps"] == 1
    assert pd.isna(got.loc[0, "jrdb179_course"])
    assert pd.isna(got.loc[0, "jrdb179_work_state"])
    assert pd.isna(got.loc[0, "jrdb179_paired_class"])
    assert got.iloc[1].isna().all()
    assert not any("index" in name or "_raw" in name for name in got)
    assert audit["binding"]["bound"] == 1
    changed = base.copy()
    changed.loc[0, "horse_id"] = "2020000009"
    refused, audit = F.build_t_year(changed, [*kyi, cha], store)
    assert refused.isna().all().all()
    assert audit["binding"]["horse_id_mismatch"] == 1


def test_member_metadata_or_original_mutation_is_refused(tmp_path):
    store = ArtifactStore(tmp_path)
    member = research_member(
        store,
        "KYI",
        {"race_key": "05265101", "horse_number": 1, "blood_reg_no": "20000001"},
    )
    changed = {**member, "member_sha256": hashlib.sha256(b"invented").hexdigest()}
    with pytest.raises(ValueError, match="RECEIPT_CHANGED"):
        F.check_member(changed, store)
    path = store.path("blobs/sha256/" + member["member_sha256"])
    path.write_bytes(b"invented changed source")
    with pytest.raises(ValueError):
        F.check_member(member, store)


def test_imported_kyi_none_requires_canonical_bytes_but_explicit_false_is_rejected(
    tmp_path,
):
    store = ArtifactStore(tmp_path)
    member = research_member(
        store,
        "KYI",
        {"race_key": "05265101", "horse_number": 1, "blood_reg_no": "20000001"},
    )
    member.update(
        target_match=None,
        edition="imported",
        requested_variant="imported",
        source_stage="LOCAL_IMPORT",
        parent_archive_receipt_id=None,
    )
    member.pop("member_receipt_id")
    member["member_receipt_id"] = F.digest(member)
    provenance = {
        "canonical_raw_watermark": [
            {
                "kind": "KYI",
                "data_date": "2026-11-07",
                "sha256": member["member_sha256"],
                "bytes_verified": True,
                "source": "jrdb",
            }
        ]
    }
    assert (
        F.verify_research_sources([member], store, provenance)["kyi_canonical_matches"]
        == 1
    )
    provenance["canonical_raw_watermark"][0]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="KYI_CANONICAL_BYTES_DIFFER"):
        F.verify_research_sources([member], store, provenance)
    member["target_match"] = False
    member.pop("member_receipt_id")
    member["member_receipt_id"] = F.digest(member)
    with pytest.raises(ValueError, match="EXPLICITLY_NEGATED"):
        F.check_member(member, store)


def test_cha_requires_true_target_correspondence(tmp_path):
    store = ArtifactStore(tmp_path)
    member = research_member(store, "CHA", {"race_key": "05265101", "horse_number": 1})
    member["target_match"] = None
    member.pop("member_receipt_id")
    member["member_receipt_id"] = F.digest(member)
    with pytest.raises(ValueError, match="MEMBER_TARGET_UNPROVEN"):
        F.check_member(member, store)


def test_explicit_future_cha_date_removes_the_whole_observation(tmp_path):
    store = ArtifactStore(tmp_path)
    base = base_rows(("2026-11-07",))
    base["race_id"] = "202605050101"
    kyi = [
        research_member(
            store,
            "KYI",
            {"race_key": "05265101", "horse_number": n, "blood_reg_no": f"2000000{n}"},
        )
        for n in (1, 2)
    ]
    cha = research_member(
        store,
        "CHA",
        {
            "race_key": "05265101",
            "horse_number": 1,
            "workout_date": "20261108",
            "reps": 1,
            "furlongs": 5,
            "work_kind": "3",
        },
    )
    extra, audit = F.build_t_year(base, [*kyi, cha], store)
    assert extra.isna().all().all() and len(extra) == len(base)
    assert audit["decode_counts"]["cha_future_workout_rows"] == 1


def replace_member_payload(member, raw, store):
    changed = dict(member)
    changed["member_sha256"] = store.put_blob(raw)
    changed.pop("member_receipt_id")
    changed["member_receipt_id"] = F.digest(changed)
    return changed


def test_unsupported_54_byte_cha_is_quarantined_without_padding(tmp_path):
    store = ArtifactStore(tmp_path)
    base = base_rows(("2026-11-07",))
    base["race_id"] = "202605050101"
    member = research_member(
        store,
        "CHA",
        {
            "race_key": "05265101",
            "horse_number": 1,
            "workout_date": "20261104",
            "reps": 1,
        },
    )
    raw = store.get_blob(member["member_sha256"])
    member = replace_member_payload(member, raw[:54] + b"\r\n", store)
    extra, audit = F.build_t_year(base, [member], store)
    assert extra.isna().all().all() and len(extra) == len(base)
    assert audit["decode_counts"]["cha_unsupported_layout_rows"] == 1
    assert audit["quarantined_members"][0]["reason"] == "UNSUPPORTED_RECORD_LENGTH"
    assert audit["quarantined_members"][0]["member_sha256"] == member["member_sha256"]


def test_other_unknown_decode_error_is_not_silently_quarantined(tmp_path):
    store = ArtifactStore(tmp_path)
    base = base_rows(("2026-11-07",))
    member = research_member(store, "CHA", {"race_key": "05265101", "horse_number": 1})
    raw = store.get_blob(member["member_sha256"])
    member = replace_member_payload(member, raw[:60] + b"\r\n", store)
    with pytest.raises(ValueError):
        F.build_t_year(base, [member], store)


def test_component_checkpoint_reuse_requires_source_identity_and_physical_bytes(
    tmp_path,
):
    data = tmp_path / "part.parquet"
    data.write_bytes(b"invented component")
    identity = {"source_sha": "a" * 64, "base_file_sha": "b" * 64}
    proof = {
        "status": "COMPONENT_READY",
        "component": "P",
        "identity": identity,
        "file": {"path": str(data), "file_sha": F.file_sha(data)},
    }
    assert F.validate_component(proof, identity, "P") == proof
    with pytest.raises(ValueError, match="COMPONENT_IDENTITY_CHANGED"):
        F.validate_component(proof, {**identity, "source_sha": "c" * 64}, "P")
    data.write_bytes(b"changed component")
    with pytest.raises(ValueError, match="COMPONENT_FILE_CHANGED"):
        F.validate_component(proof, identity, "P")


def test_empty_cha_keeps_every_native_row_unknown(tmp_path):
    base = base_rows(("2026-11-07",))
    got, audit = F.build_t_year(base, [], ArtifactStore(tmp_path))
    assert len(got) == len(base) and list(got) == list(F.T_FEATURES)
    assert got.isna().all().all() and audit["all_missing"] is True


def test_schema_has_no_reserved_index_clock_or_lead_fields():
    assert len(F.P_FEATURES) == 16 and len(F.T_FEATURES) == 12
    assert F.MIN_SED_LAG_DAYS == 7
    assert not F.DEFINITION["historical_point_in_time_proven"]
    assert not any(
        "lead" in name or "index" in name or "_raw" in name for name in F.P_FEATURES
    )
