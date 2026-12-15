"""R18 roster/source isolation and leave-one-out arithmetic; no fits or HTTP."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_race_probe190 import features as F


def peers(values=(1., 2., 2., np.nan), early=(.2, .3, .7, np.nan)):
    n = len(values)
    frame = pd.DataFrame({"race_id": ["202605010101"] * n,
                          "horse_id": [f"202000000{i+1}" for i in range(n)],
                          "horse_number": np.arange(1, n + 1),
                          "race_date": pd.to_datetime(["2026-01-01"] * n)})
    for signal in F.SIGNALS.values():
        frame[signal] = list(values)
    frame[F.SIGNALS["early_position"]] = list(early)
    return frame


def base(frame=None):
    frame = peers() if frame is None else frame
    result = frame.iloc[:2].copy()
    result["won"] = [1, 0][:len(result)]
    result["entry_status"] = ["started", "cancelled"][:len(result)]
    result["odds"] = [2., 8.][:len(result)]
    return result


def feature(alias, kind):
    return f"jrdb190_r_{alias}_{kind}"


def test_delta_and_percentile_exclude_self_and_use_all_known_other_declarations():
    declared = peers()
    result, selected, audit = F.build_rows(base(declared), declared)
    assert result.loc[0, feature("workout", "peer_median_delta")] == -1
    assert result.loc[1, feature("workout", "peer_median_delta")] == .5
    assert result.loc[0, feature("workout", "peer_percentile")] == 0
    assert result.loc[1, feature("workout", "peer_percentile")] == .75
    assert len(selected) == 4 and audit["declared_peers_absent_target_population"] == 2
    assert list(selected) == list(F.KEYS) + list(F.SIGNALS.values())


def test_unknown_declared_peers_remain_in_coverage_denominators():
    result, _, _ = F.build_rows(base(), peers())
    assert result.loc[0, F.META[0]] == 4
    assert result.loc[0, F.META[1]] == pytest.approx(2/3)
    assert result.loc[0, F.META[2]] == pytest.approx(2/3)
    assert result.loc[0, F.META[3]] == pytest.approx(2/3)
    assert "native_peer_coverage" not in str(F.DEFINITION)


def test_known_absent_native_peer_contributes_without_membership_indicator():
    declared = peers((1., 20., 100.), (.2, .5, .8))
    b = base(declared).iloc[:1]
    result, selected, _ = F.build_rows(b, declared)
    assert result.loc[0, feature("workout", "peer_median_delta")] == -59
    assert result.loc[0, F.META[1]] == 1
    assert "native_input_exists" not in selected


def test_target_row_presence_status_and_original_signal_changes_do_not_change_common_R():
    declared = peers()
    b = base(declared)
    first, _, _ = F.build_rows(b, declared)
    altered = b.iloc[:1].copy()
    altered["entry_status"] = "cancelled"
    altered["won"] = 0
    altered["odds"] = 999.
    altered[list(F.SIGNALS.values())] = -999.
    second, _, _ = F.build_rows(altered, declared)
    assert first.iloc[:1][list(F.R_NUM)].equals(second[list(F.R_NUM)])


def test_all_original_cells_dtypes_index_and_order_preserved():
    b = base().iloc[::-1].copy()
    b.index = [21, 17]
    result, _, _ = F.build_rows(b, peers())
    assert result[list(b)].equals(b)
    assert result.index.equals(b.index)
    assert len(F.R_NUM) == 18 and len(set(F.R_NUM)) == 18


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_all_ties_have_half_percentile_when_other_known_exists(n):
    declared = peers([4.] * n, [.2] * n)
    result, _, _ = F.build_rows(base(declared).iloc[:1], declared)
    if n == 1:
        assert result.loc[0, list(F.PAIRED) + list(F.META[1:]) + list(F.PRESSURE)].isna().all()
    else:
        assert result.loc[0, feature("workout", "peer_percentile")] == .5
        assert result.loc[0, feature("workout", "peer_median_delta")] == 0


def test_self_missing_is_unknown_but_peer_coverage_is_observed():
    declared = peers((np.nan, 2., 3.), (np.nan, .3, .8))
    result, _, _ = F.build_rows(base(declared).iloc[:1], declared)
    assert result.loc[0, list(F.PAIRED)].isna().all()
    assert result.loc[0, F.META[1]] == 1
    assert result.loc[0, F.PRESSURE[0]] == .5
    assert pd.isna(result.loc[0, F.PRESSURE[1]])


def test_no_known_others_gives_unknown_comparisons_and_zero_coverage():
    declared = peers((1., np.nan), (.2, np.nan))
    result, _, _ = F.build_rows(base(declared).iloc[:1], declared)
    assert result.loc[0, list(F.PAIRED) + list(F.PRESSURE)].isna().all()
    assert result.loc[0, list(F.META[1:])].eq(0).all()


def test_front_pressure_uses_one_third_inclusive_and_raw_own_frontness():
    declared = peers((1., 2., 3.), (.2, 1/3, .8))
    result, _, _ = F.build_rows(base(declared).iloc[:1], declared)
    assert result.loc[0, F.PRESSURE[0]] == .5
    assert result.loc[0, F.PRESSURE[1]] == pytest.approx(.4)


def test_source_row_order_does_not_change_values():
    first, _, _ = F.build_rows(base(), peers())
    second, _, _ = F.build_rows(base(), peers().iloc[::-1])
    assert first.equals(second)


@pytest.mark.parametrize("bad", ["horse", "number", "date", "missing"])
def test_target_exact_declared_membership_required(bad):
    declared, b = peers(), base()
    if bad == "horse":
        b.loc[0, "horse_id"] = "2020999999"
    elif bad == "number":
        b.loc[0, "horse_number"] = 7
    elif bad == "date":
        b["race_date"] = pd.to_datetime("2026-01-02")
    else:
        declared = declared.iloc[1:]
    with pytest.raises(F.FeatureNotReady, match="NOT_EXACT_DECLARED"):
        F.build_rows(b, declared)


def test_declared_native_keys_must_be_unique():
    declared = pd.concat([peers(), peers().iloc[:1]])
    with pytest.raises(F.FeatureNotReady, match="AMBIGUOUS"):
        F.build_rows(base(), declared)


def test_original_signal_values_are_not_required_for_peer_feature_build():
    b = base().drop(columns=list(F.SIGNALS.values()))
    result, _, _ = F.build_rows(b, peers())
    assert result.loc[0, feature("workout", "peer_median_delta")] == -1


@pytest.mark.parametrize("raw_work,raw_finish,expected_work,expected_finish", [
    (b"000", b"   ", 0., None), (b" 12", b"-02", 12., -2.), (b"bad", b"007", None, 7.)
])
def test_direct_cyb_numeric_zero_blank_invalid_and_negative_semantics(raw_work, raw_finish, expected_work, expected_finish):
    raw = bytearray(b" " * 94)
    raw[29:32], raw[32:35] = raw_work, raw_finish
    actual = F._decode_cyb_indices(bytes(raw))
    for value, expected in zip(actual, (expected_work, expected_finish), strict=True):
        assert pd.isna(value) if expected is None else value == expected


def test_infinite_signal_refused():
    declared = peers()
    declared.loc[2, F.SIGNALS["workout"]] = np.inf
    with pytest.raises(F.FeatureNotReady, match="NONFINITE"):
        F.build_rows(base(), declared)


def test_historical_roster_is_not_claimed_actual_0900_edition():
    assert F.DEFINITION["historical_revised"] is True
    assert F.DEFINITION["historical_point_in_time_proven"] is False
    assert F.DEFINITION["true_0900_edition_proven"] is False
    assert F.DEFINITION["target_native_values_used_for_peer_inputs"] is False


def test_past_reconstruction_interface_is_pure_lag7_and_no_native_membership():
    # The pure production187 algorithm is already independently audited. Assert
    # its boundary directly here for declarations regardless of current status.
    declared = peers((1., 2.), (.2, .4))
    facts = declared[list(F.KEYS)].copy()
    facts["race_date"] = pd.to_datetime(["2025-12-25", "2025-12-26"])
    facts["race_id"] = ["202505010101", "202505010102"]
    for metric in F.past.METRICS:
        facts[metric] = [.25, .75]
    facts["source_exists"] = True
    result = F.past.p_features(declared[list(F.KEYS)], facts)
    assert result.loc[0, F.SIGNALS["early_position"]] == .25
    assert pd.isna(result.loc[1, F.SIGNALS["early_position"]])


@pytest.mark.parametrize("edition", ["archive", "daily"])
def test_cyb_frozen_yearly_and_daily_receipts_bind_to_their_actual_target(edition):
    info = {"day": "2026-09-21", "edition": edition}
    archive = {"requested_variant": edition, "source_stage": "YEARLY_ARCHIVE" if edition == "archive" else "SINGLE_FILE",
               "requested_kind": "CYB", "requested_year": 2026 if edition == "archive" else None,
               "requested_date": None if edition == "archive" else "2026-09-21"}
    member = {**archive, "edition": edition, "target_match": True}
    assert F.cyb_edition_bound(info, member, archive)
    wrong = {**archive, "requested_year": 2025, "requested_date": "2026-09-20"}
    assert not F.cyb_edition_bound(info, member, wrong)
    assert not F.cyb_edition_bound(info, {**member, "target_match": False}, archive)


def test_cyb_weekend_proxy_matches_existing_policy_without_native_membership():
    frame = peers((1., 2., 3., 4.), (.1, .2, .3, .4))
    frame["race_date"] = pd.to_datetime(["2026-11-14", "2026-11-15", "2026-11-16", "2026-11-17"])
    result = F.cyb_historical_policy(frame)
    cyb = list(F.SIGNALS.values())[:2]
    assert result.loc[:1, cyb].equals(frame.loc[:1, cyb])
    assert result.loc[2:, cyb].isna().all().all()
    assert result.drop(columns=cyb).equals(frame.drop(columns=cyb))
    assert frame[cyb].notna().all().all()
