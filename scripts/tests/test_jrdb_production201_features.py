"""Exact197 parity and live cohort/time boundaries; invented bytes, no DB/HTTP/fit."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_loop_probe197 import features_k as K, features_s as S
from scripts.jrdb_production201 import features as F


DAY = "2026-11-21"
RID = "202605050501"
H = [f"202000000{n}" for n in (1, 2, 3)]


def fixture():
    current = pd.DataFrame(
        {
            "race_id": [RID, RID],
            "horse_id": H[:2],
            "horse_number": [1, 2],
            "race_date": [DAY, DAY],
            "field_size": [2.0, 2.0],
            "odds": [3.0, 6.0],
            "incumbent_column": ["preserve-A", "preserve-B"],
        }
    )
    kyi = pd.DataFrame(
        {
            "race_id": [RID] * 3,
            "horse_id": H,
            "horse_number": [1, 2, 3],
            "race_date": [DAY] * 3,
            **{name: np.nan for name in F.KYI_FIELDS},
        }
    )
    kyi["idm"] = [60.0, 50.0, 40.0]
    kyi["sogo_index"] = [1.0, 1.0, 2.0]
    kyi["kijun_odds"] = [2.0, 4.0, 8.0]
    kyi["gekiso_rank"] = [1.0, 2.0, 3.0]
    kyi["josho"] = [1.0, 5.0, 2.0]
    history = pd.DataFrame(
        {
            "race_id": f"202605050{n}01",
            "horse_id": h,
            "horse_number": i,
            "race_date": day,
        }
        for n, day in enumerate(("2026-10-03", "2026-11-07", "2026-11-15"), 1)
        for i, h in enumerate(H[:2], 1)
    )
    sed = history.copy()
    for name in F.SED_FIELDS:
        sed[name] = np.nan
    sed["idm"] = [30.0, 10.0, np.nan, 20.0, 99.0, 99.0]
    sed["soten"] = [20.0, 1.0, 30.0, 2.0, 70.0, 70.0]
    sed["josho"] = 5.0
    return current, kyi, sed, history


def test_exact197_offline_transform_parity_and_old_columns_unchanged():
    current, kyi, sed, history = fixture()
    got, audit = F.build_features(
        current, kyi_rows=kyi, sed_rows=sed, source_base=history, day=DAY
    )
    stitched = pd.concat(
        [history[F.C.KEYS + ["race_date"]], current[F.C.KEYS + ["race_date"]]],
        ignore_index=True,
    )
    exact_s, _ = S.build(stitched, sed[F.C.KEYS + list(F.SED_FIELDS)])
    exact_k, _ = K.build(current, kyi[F.C.KEYS + list(F.KYI_FIELDS)])
    expected = pd.concat(
        [
            current,
            exact_s.iloc[len(history) :][list(S.FEATURES)].reset_index(drop=True),
            exact_k[list(K.FEATURES)],
        ],
        axis=1,
    )
    pd.testing.assert_frame_equal(got, expected)
    pd.testing.assert_frame_equal(got[list(current)], current)
    assert audit["S_columns"] == 30 and audit["K_columns"] == 58
    assert audit["static_feature_count"] == 87
    assert audit["declared_peer_rows"] == 3 and audit["K_joined"] == 2


def test_source_blank_stays_unknown_and_six_day_source_is_not_used():
    current, kyi, sed, history = fixture()
    got, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    assert np.isnan(got.loc[0, S.PREFIX + "prev_idm"])
    assert got.loc[0, S.PREFIX + "mean3_idm"] == 30.0
    assert got.loc[0, S.PREFIX + "max5_idm"] == 30.0
    assert got.loc[1, S.PREFIX + "prev_idm"] == 20.0
    assert got.loc[1, S.PREFIX + "mean3_idm"] == 15.0
    assert got[S.PREFIX + "prev_josho"].isna().all()


def test_live_timestamp_date_preserves_features_and_audit():
    current, kyi, sed, history = fixture()
    source = {"kyi_rows": kyi, "sed_rows": sed, "source_base": history}
    expected, expected_audit = F.build_features(current, **source)
    days = pd.to_datetime(current.race_date)
    actual, actual_audit = F.build_features(current.assign(race_date=days), **source)
    pd.testing.assert_series_equal(actual.race_date, days)
    pd.testing.assert_frame_equal(actual.assign(race_date=current.race_date), expected)
    assert actual_audit == expected_audit


def test_current_cancellation_never_removes_declared_peers():
    current, kyi, sed, history = fixture()
    got, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    assert got[K.PREFIX + "idm_rank_frac"].tolist() == [1 / 3, 2 / 3]
    assert got[K.PREFIX + "gekiso_rank_frac"].tolist() == [1 / 3, 2 / 3]
    # Missing an actual peer measurement is distinct from dropping a declaration:
    # IDM ranks divide by known measurements, the provider RANKS divide by declarations.
    kyi.loc[2, "idm"] = np.nan
    other, _ = F.build_features(
        current, kyi_rows=kyi, sed_rows=sed, source_base=history
    )
    assert other[K.PREFIX + "idm_rank_frac"].tolist() == [0.5, 1.0]
    assert other[K.PREFIX + "gekiso_rank_frac"].tolist() == [1 / 3, 2 / 3]


def test_only_market_ratio_changes_when_current_official_quote_changes():
    current, kyi, sed, history = fixture()
    a, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    current = current.copy()
    current["odds"] *= 2
    b, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    pd.testing.assert_frame_equal(
        a[list(F.STATIC_FEATURES)], b[list(F.STATIC_FEATURES)]
    )
    np.testing.assert_allclose(
        b[F.DYNAMIC_PRICE_FEATURE] - a[F.DYNAMIC_PRICE_FEATURE], np.log(2)
    )


def test_source_population_excludes_other_raw_sed_runs_without_using_their_values():
    current, kyi, sed, history = fixture()
    # A newer raw-only race was not in the authorized flat-started source population.
    extra = sed.iloc[[0]].copy()
    extra["race_id"] = "202605050401"
    extra["race_date"] = "2026-11-10"
    extra["idm"] = 9999.0
    a, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    b, _ = F.build_features(
        current, kyi_rows=kyi, sed_rows=pd.concat([sed, extra]), source_base=history
    )
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    "change",
    [
        "target_sed",
        "future_history",
        "renumbered",
        "wrong_day",
        "bad_price",
        "partial_active",
    ],
)
def test_incomplete_or_impossible_live_inputs_are_rejected(change):
    current, kyi, sed, history = fixture()
    if change == "target_sed":
        sed.loc[0, "race_date"] = DAY
    elif change == "future_history":
        history.loc[0, "race_date"] = "2026-11-22"
    elif change == "renumbered":
        current.loc[0, "horse_number"] = 3
    elif change == "wrong_day":
        kyi["race_date"] = "2026-11-20"
    elif change == "bad_price":
        current.loc[0, "odds"] = np.nan
    else:
        current = current.iloc[:1]
    with pytest.raises(F.FeaturesNotReady):
        F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)


def record(kind, *, number=1, fields=None, day=DAY):
    size = F.C.RECORD[kind]
    raw = bytearray(b" " * size)
    raw[:8] = b"05265501"
    raw[8:10] = f"{number:02d}".encode()
    raw[10:18] = f"2000000{number}".encode()
    if kind == "SED":
        raw[18:26] = day.replace("-", "").encode()
    table = {**K.NUMERIC, **K.RANKS} if kind == "KYI" else {**S.NUMERIC, **S.SINGLE}
    for name, value in (fields or {}).items():
        pos, width = table[name]
        encoded = str(value).encode("ascii")
        assert len(encoded) <= width
        raw[pos - 1 : pos - 1 + width] = encoded.rjust(width)
    return bytes(raw) + b"\r\n"


def test_decoders_preserve_exact197_raw_units_and_missing_fields():
    kyi_raw = record(
        "KYI", fields={"idm": " 61.2", "kijun_odds": " 12.3", "jockey_exp_win": "0210"}
    )
    k = F.decode_kyi(kyi_raw, DAY)
    assert k.loc[0, "horse_id"] == H[0]
    assert k.loc[0, "idm"] == F.C.number(kyi_raw[:-2], 55, 5) == 61.2
    assert (
        k.loc[0, "jockey_exp_win"] == 210.0
    )  # preserve training definition, do not rescale
    assert np.isnan(k.loc[0, "sogo_index"])
    sraw = record(
        "SED",
        fields={
            "idm": "-05",
            "first3f_lead_diff": "012",
            "ten_index": " 31.2",
            "josho": "5",
        },
    )
    s = F.decode_sed(sraw, DAY)
    assert s.loc[0, "first3f_lead_diff"] == 12.0  # unscaled197 model input
    assert s.loc[0, "idm"] == -5.0 and s.loc[0, "ten_index"] == 31.2
    with pytest.raises(F.FeaturesNotReady, match="ROW_DAY_DIFFERS"):
        F.decode_sed(sraw, "2026-11-20")
    with pytest.raises(F.FeaturesNotReady, match="FRAMING"):
        F.decode_kyi(kyi_raw[:-3] + b"\r\n", DAY)


def test_target_day_can_extend_beyond_the_research_window():
    current, kyi, sed, history = fixture()
    assert dt.date.fromisoformat(DAY) > F.C.WINDOW[1]
    got, _ = F.build_features(current, kyi_rows=kyi, sed_rows=sed, source_base=history)
    assert got.race_date.eq(DAY).all()


def test_empty_history_is_unknown_instead_of_zero_imputation():
    current, kyi, sed, history = fixture()
    got, _ = F.build_features(
        current, kyi_rows=kyi, sed_rows=sed.iloc[:0], source_base=history.iloc[:0]
    )
    assert got[list(S.FEATURES)].isna().all().all()
