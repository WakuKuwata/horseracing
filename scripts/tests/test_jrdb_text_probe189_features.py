"""Source/context/NA and shared text masking tests; no HTTP/DB or fitting."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_text_probe189 import features as F


def base(days=(1, 7, 8, 15), horses=None):
    horses = horses or ["2020000001"] * len(days)
    return pd.DataFrame({
        "race_id": [f"2026050101{i+1:02d}" for i in range(len(days))],
        "horse_id": horses,
        "horse_number": [1] * len(days),
        "race_date": pd.to_datetime([f"2026-01-{d:02d}" for d in days]),
        "original_numeric": np.arange(len(days), dtype=float),
        "original_string": pd.Series(["native"] * len(days), dtype="str"),
    })


def source(text, *, full=False):
    return {"text": text, "member_sha": "a" * 64, "raw_comment_sha": "b" * 64, "at_byte_limit": full}


def test_lag_seven_inclusive_and_same_race_excluded():
    b = base()
    assert F.latest_source_positions(b).tolist() == [-1, -1, 0, 2]


def test_different_horse_never_supplies_context():
    b = base((1, 8), ["2020000001", "2020000002"])
    assert F.latest_source_positions(b).tolist() == [-1, -1]


def test_unsorted_base_keeps_original_target_order():
    b = base().iloc[[3, 1, 0, 2]].reset_index(drop=True)
    assert F.latest_source_positions(b).tolist() == [3, -1, -1, 2]


def test_latest_blank_source_does_not_skip_to_older_nonempty():
    b = base()
    sources = {(b.iloc[0].race_id, "2026-01-01"): source("古い短評"),
               (b.iloc[2].race_id, "2026-01-08"): source("")}
    rows, docs, lineage = F.build_rows(b, sources)
    assert rows.iloc[-1][F.META_NUM[0]] == 1
    assert rows.iloc[-1][F.META_NUM[1]] == 0
    assert rows.iloc[-1][F.META_NUM[2]] == 0
    assert pd.isna(rows.iloc[-1][F.TEXT_SHA])
    assert lineage.iloc[-1].source_race_id == b.iloc[2].race_id
    assert docs.text.tolist() == ["古い短評"]


def test_no_source_is_distinct_from_canonical_blank():
    b = base((1, 8))
    rows, _, _ = F.build_rows(b, {(b.iloc[0].race_id, "2026-01-01"): source("")})
    assert rows.iloc[0][F.META_NUM[0]] == 0
    assert rows.iloc[0][list(F.META_NUM[1:])].isna().all()
    assert rows.iloc[1][list(F.META_NUM)].tolist() == [1, 0, 0, 0]


def test_unmatched_srb_is_unknown_but_keeps_selected_native_lineage():
    b = base((1, 8))
    rows, docs, lineage = F.build_rows(b, {})
    assert rows[F.META_NUM[0]].eq(0).all()
    assert rows[list(F.META_NUM[1:])].isna().all().all()
    assert docs.empty
    assert lineage.iloc[1].source_race_id == b.iloc[0].race_id
    assert pd.isna(lineage.iloc[1].srb_member_sha)


def test_referenced_documents_only_sha_utf8_and_deduplicated():
    b = base((1, 8, 15, 22))
    sources = {(r.race_id, str(r.race_date.date())): source("先行有利") for r in b.itertuples()}
    sources[("202605090901", "2020-01-01")] = source("未参照")
    rows, docs, _ = F.build_rows(b, sources)
    expected = hashlib.sha256("先行有利".encode()).hexdigest()
    assert docs.to_dict("records") == [{"text_sha": expected, "text": "先行有利"}]
    assert rows[F.TEXT_SHA].dropna().eq(expected).all()


def test_log1p_character_count_is_masked_character_count():
    b = base((1, 8))
    rows, _, _ = F.build_rows(b, {(b.iloc[0].race_id, "2026-01-01"): source("差し有利")})
    assert rows.iloc[1][F.META_NUM[2]] == np.log1p(4)


def test_byte_limit_flag_does_not_claim_truncation():
    b = base((1, 8))
    rows, _, _ = F.build_rows(b, {(b.iloc[0].race_id, "2026-01-01"): source("短評", full=True)})
    assert rows.iloc[1][F.META_NUM[3]] == 1
    assert "not proven truncation" in F.DEFINITION["byte_limit_flag"]


def test_all_original_cells_types_index_and_order_preserved():
    b = base()
    b.index = [10, 30, 20, 40]
    rows, _, lineage = F.build_rows(b, {})
    assert rows[list(b)].equals(b)
    assert lineage[list(F.KEYS)].equals(b[list(F.KEYS)])
    assert len(rows) == len(b)


def test_target_labels_prices_or_other_columns_do_not_select_or_mask():
    b = base((1, 8))
    b["won"] = [1, 0]
    b["odds"] = [9., 2.]
    inputs = {(b.iloc[0].race_id, "2026-01-01"): source("差し有利")}
    a, d, line = F.build_rows(b, inputs)
    b["won"] = [0, 1]
    b["odds"] = [1.2, 99.]
    c, e, line2 = F.build_rows(b, inputs)
    assert a[list(F.META_NUM) + [F.TEXT_SHA]].equals(c[list(F.META_NUM) + [F.TEXT_SHA]])
    assert d.equals(e) and line.equals(line2)


@pytest.mark.parametrize("change", ["horse_day", "race_horse", "race_number"])
def test_ambiguous_native_keys_refused(change):
    b = base((1, 8))
    if change == "horse_day":
        b.loc[1, "race_date"] = b.loc[0, "race_date"]
    elif change == "race_horse":
        b.loc[1, "race_id"] = b.loc[0, "race_id"]
    else:
        b.loc[1, "race_id"] = b.loc[0, "race_id"]
        b.loc[1, "horse_id"] = "2020000002"
    with pytest.raises(F.TextNotReady, match="AMBIGUOUS"):
        F.latest_source_positions(b)


def test_preexisting_added_columns_refused():
    b = base()
    b[F.TEXT_SHA] = None
    with pytest.raises(F.TextNotReady, match="PREEXIST"):
        F.build_rows(b, {})


def test_missing_native_calendar_day_refused():
    b = base()
    b.loc[0, "race_date"] = pd.NaT
    with pytest.raises(F.TextNotReady, match="DATE_MISSING"):
        F.latest_source_positions(b)


def test_shared_normalization_keeps_other_numbers_and_katakana():
    value, _ = F.mask_text("  前半３Ｆ　３４．５　ダート\n  余力 ", [])
    assert value == "前半3F 34.5 ダート 余力"


def test_source_full_names_longest_first_no_alias_guessing():
    value, stats = F.mask_text("アルファベータとアルファは差し。田中太郎。ベータ", ["アルファ", "アルファベータ", "田中太郎"])
    assert value == "[NAME]と[NAME]は差し。[NAME]。ベータ"
    assert stats["name_occurrences"] == 3


def test_blank_name_does_not_match_every_character():
    value, stats = F.mask_text("余力あり", [" ", "\u3000", ""])
    assert value == "余力あり" and stats.get("name_occurrences", 0) == 0


@pytest.mark.parametrize("date", ["2026-11-17", "2026/11/17", "２０２６年１１月１７日", "20261117", "2026.11.17"])
def test_explicit_calendar_dates_masked(date):
    value, stats = F.mask_text("前走" + date + "は余力", [])
    assert value == "前走[DATE]は余力" and stats["dates"] == 1


def test_invalid_calendar_date_not_silently_converted():
    value, stats = F.mask_text("2026-02-30と2000m", [])
    assert value == "2026-02-30と2000m" and stats.get("dates", 0) == 0


def test_race_horse_identifier_masks_preserve_pace_and_distance():
    value, stats = F.mask_text("202605050501 2020000001 2000m 3F34.5", [])
    assert value == "[RACE_ID] [HORSE_ID] 2000m 3F34.5"
    assert stats["race_ids"] == stats["horse_ids"] == 1


def test_other_race_name_not_implicitly_masked():
    value, _ = F.mask_text("前走はアルファとベータ", ["アルファ"])
    assert value == "前走は[NAME]とベータ"


def test_no_complete_anonymization_or_point_in_time_claim():
    assert F.DEFINITION["complete_anonymization_proven"] is False
    assert F.DEFINITION["historical_point_in_time_proven"] is False


def test_non_normalized_text_input_refused():
    b = base((1, 8))
    with pytest.raises(F.TextNotReady, match="NOT_NORMALIZED"):
        F.build_rows(b, {(b.iloc[0].race_id, "2026-01-01"): source("　余力")})


def test_text_is_one_source_comment_not_current_race_aggregate():
    b = base((1, 8))
    texts = {(b.iloc[0].race_id, "2026-01-01"): source("過去文"),
             (b.iloc[1].race_id, "2026-01-08"): source("今回結果文")}
    rows, docs, _ = F.build_rows(b, texts)
    assert docs.text.tolist() == ["過去文"]
    assert rows.iloc[1][F.TEXT_SHA] == hashlib.sha256("過去文".encode()).hexdigest()
