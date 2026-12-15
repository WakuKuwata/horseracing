"""Pure S30/K58 assembly for the adopted197 model; no readers, HTTP, DB or fit.

The caller proves raw provenance, original before09 timing and formal-source
closure. This module verifies native keys/time shape and reuses the exact197
transforms. A sealed KYI peer roster never changes when an official horse is
scratched. Only K's market/baseline log ratio follows the current quote.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_scrape.jrdb import decode as raw_decode, ids as raw_ids
from horseracing_scrape.jrdb.decode import split_records
from horseracing_training.jrdb_feature_cycle179 import records as common_records
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb_loop_probe197 import common as C
from scripts.jrdb_loop_probe197 import features_k as K
from scripts.jrdb_loop_probe197 import features_s as S

JST = dt.timezone(dt.timedelta(hours=9))
KEYS = ("race_id", "horse_id", "horse_number", "race_date")
S_FEATURES = S.FEATURES
K_FEATURES = K.FEATURES
FEATURES = S_FEATURES + K_FEATURES
DYNAMIC_PRICE_FEATURE = K.PREFIX + "log_odds_over_kijun"
STATIC_FEATURES = tuple(name for name in FEATURES if name != DYNAMIC_PRICE_FEATURE)
KYI_FIELDS = tuple(K.NUMERIC) + tuple(K.RANKS) + ("pred_pace",)
SED_FIELDS = tuple(S.NUMERIC) + tuple(S.SINGLE) + ("race_pace", "uma_pace")
DEFINITION = {
    "version": "source-adoption201-exact197-sk-v1",
    "features": FEATURES,
    "static_features": STATIC_FEATURES,
    "dynamic_price_feature": DYNAMIC_PRICE_FEATURE,
    "S_source_population": "verified native flat-started history, including stopped/disqualified; exact197 source_exists selection",
    "S_timing": "source race <= target day minus 7 calendar days; provenance caller additionally proves actual availability",
    "S_missing": "latest eligible source blank remains blank; means use available values among last3 sources; max IDM last5",
    "K_peers": "all immutable before09 KYI declarations in whole target races, before official active-horse filtering",
    "K_rank_denominators": "internal RANKS6 / declared count; IDM/sogo rank / known measurement count, known>=2",
    "K_price": "log(current official prediction odds / sealed KYI baseline odds), positive values only",
    "source_provenance_owned_by_caller": True,
    "no_historical_revised_as_original_claim": True,
}
SCHEMA_SHA = identity_sha(DEFINITION)


def required_code_paths():
    return {
        str(Path(module.__file__).resolve())
        for module in (C, K, S, raw_decode, raw_ids, common_records)
    } | {str(Path(__file__).resolve())}


class FeaturesNotReady(ValueError):
    """Fixed codes only; malformed source data is never logged verbatim."""


def require(value, code):
    if not value:
        raise FeaturesNotReady(code)


def _date(value):
    if type(value) is dt.date:
        return value
    try:
        require(isinstance(value, str) and len(value) == 10, "SK_DAY_INVALID")
        return dt.date.fromisoformat(value)
    except (ValueError, TypeError):
        raise FeaturesNotReady("SK_DAY_INVALID") from None


def _key_check(frame, *, whole=False):
    require(isinstance(frame, pd.DataFrame), "SK_FRAME_REQUIRED")
    needed = set(KEYS if whole else ("race_id", "horse_id", "race_date"))
    require(needed <= set(frame), "SK_NATIVE_KEYS_MISSING")
    require(
        frame.race_id.astype("string").str.fullmatch(r"[0-9]{12}").fillna(False).all()
        and frame.horse_id.astype("string")
        .str.fullmatch(r"[0-9]{10}")
        .fillna(False)
        .all()
        and not frame.duplicated(C.KEYS).any(),
        "SK_NATIVE_KEYS_INVALID_OR_DUPLICATE",
    )
    if whole:
        n = pd.to_numeric(frame.horse_number, errors="coerce")
        require(
            n.between(1, 18).all() and n.eq(np.floor(n)).all(),
            "SK_HORSE_NUMBER_INVALID",
        )
        require(
            not frame.duplicated(["race_id", "horse_number"]).any(),
            "SK_NUMBER_DUPLICATE",
        )
    try:
        dates = pd.to_datetime(frame.race_date, errors="raise")
        require(dates.notna().all(), "SK_DATE_MISSING")
        require(
            frame.race_id.str[:4].eq(dates.dt.year.astype(str)).all(),
            "SK_ID_YEAR_DIFFERS",
        )
    except (ValueError, TypeError, AttributeError):
        raise FeaturesNotReady("SK_DATE_INVALID") from None


def _records(raw, kind, day):
    require(isinstance(raw, bytes), "SK_RAW_BYTES_REQUIRED")
    try:
        framed, rejected, _ = split_records(raw, C.RECORD[kind])
        require(bool(framed) and not rejected, "SK_RAW_FRAMING_INVALID")
        rows = []
        for _, _, data in framed:
            rid, hid = C.race_and_horse(data, day)
            if rid is None:
                continue
            number = int(data[8:10].decode("ascii"))
            require(1 <= number <= 18, "SK_RAW_NUMBER_INVALID")
            rows.append(
                (
                    data,
                    {
                        "race_id": rid,
                        "horse_id": hid,
                        "horse_number": number,
                        "race_date": day.isoformat(),
                    },
                )
            )
        require(bool(rows), "SK_RAW_NO_NATIVE_ROWS")
        return rows
    except (FeaturesNotReady,):
        raise
    except Exception:
        raise FeaturesNotReady("SK_RAW_NATIVE_KEY_INVALID") from None


def _finite_or_unknown(value):
    require(np.isnan(value) or np.isfinite(value), "SK_RAW_NONFINITE_VALUE")
    return value


def decode_kyi(raw: bytes, day: dt.date | str) -> pd.DataFrame:
    """All declarations; no result status, current cohort or code reinterpretation."""
    day = _date(day)
    rows = []
    for data, key in _records(raw, "KYI", day):
        values = {
            name: _finite_or_unknown(C.number(data, pos, width))
            for name, (pos, width) in {**K.NUMERIC, **K.RANKS}.items()
        }
        rows.append(
            {**key, **values, "pred_pace": K.PACE.get(C.text(data, 379, 1), np.nan)}
        )
    result = pd.DataFrame(rows, columns=[*KEYS, *KYI_FIELDS])
    _key_check(result, whole=True)
    return result


def decode_sed(raw: bytes, day: dt.date | str) -> pd.DataFrame:
    """Exact197 numeric units, including unscaled provider fields and lead gaps."""
    day = _date(day)
    rows = []
    for data, key in _records(raw, "SED", day):
        require(C.text(data, 19, 8) == day.strftime("%Y%m%d"), "SK_SED_ROW_DAY_DIFFERS")
        values = {
            name: _finite_or_unknown(C.number(data, pos, width))
            for name, (pos, width) in {**S.NUMERIC, **S.SINGLE}.items()
        }
        rows.append(
            {
                **key,
                **values,
                "race_pace": S.PACE.get(C.text(data, 222, 1), np.nan),
                "uma_pace": S.PACE.get(C.text(data, 223, 1), np.nan),
            }
        )
    result = pd.DataFrame(rows, columns=[*KEYS, *SED_FIELDS])
    _key_check(result, whole=True)
    return result


def build_features(
    clr_rows: pd.DataFrame,
    *,
    kyi_rows: pd.DataFrame,
    sed_rows: pd.DataFrame,
    source_base: pd.DataFrame,
    day: dt.date | str | None = None,
):
    """Return (CLR rows + exact ordered S30/K58, audit), preserving current row order.

    source_base is the verified historical native source *population*, not all
    raw SED horses. Raw rows outside it (obstacle/foreign/nonstarter) never
    become source races. The caller must retain source rows with blank S values.
    All archive/observed/durable/source-code proof stays with the caller.
    """
    _key_check(clr_rows, whole=True)
    _key_check(kyi_rows, whole=True)
    _key_check(sed_rows)
    _key_check(source_base)
    require(
        len(clr_rows) > 0 and not set(FEATURES) & set(clr_rows),
        "SK_TARGET_EMPTY_OR_ALREADY_ADDED",
    )
    require(
        "odds" in clr_rows
        and set(KYI_FIELDS) <= set(kyi_rows)
        and set(SED_FIELDS) <= set(sed_rows),
        "SK_FEATURE_INPUT_COLUMNS_MISSING",
    )
    prices = pd.to_numeric(clr_rows.odds, errors="coerce")
    require(
        prices.ge(1).all() and np.isfinite(prices).all(), "SK_OFFICIAL_PRICE_NOT_READY"
    )
    dates = pd.to_datetime(clr_rows.race_date).dt.date
    require(dates.nunique() == 1, "SK_MULTIPLE_TARGET_DAYS")
    day = _date(day) if day is not None else dates.iloc[0]
    require(dates.eq(day).all(), "SK_TARGET_DAY_DIFFERS")
    require(
        pd.to_datetime(kyi_rows.race_date).dt.date.eq(day).all(), "SK_KYI_DAY_DIFFERS"
    )
    require(
        pd.to_datetime(source_base.race_date).dt.date.lt(day).all()
        and pd.to_datetime(sed_rows.race_date).dt.date.lt(day).all(),
        "SK_HISTORY_TARGET_OR_FUTURE",
    )
    require(
        not source_base.duplicated(["horse_id", "race_date"]).any(),
        "SK_SOURCE_HORSE_DAY_DUPLICATE",
    )
    if "field_size" in clr_rows:
        require(
            clr_rows.groupby("race_id")
            .horse_id.transform("size")
            .eq(clr_rows.field_size)
            .all(),
            "SK_OFFICIAL_ACTIVE_FIELD_INCOMPLETE",
        )
    # Restrict whole races only. Official scratches/current IDs do not remove peers.
    target_races = set(clr_rows.race_id)
    require(target_races <= set(kyi_rows.race_id), "SK_TARGET_RACE_NOT_DECLARED")
    peers = kyi_rows.loc[kyi_rows.race_id.isin(target_races)].reset_index(drop=True)
    declared = peers[["race_id", "horse_id", "horse_number"]]
    wanted = clr_rows[["race_id", "horse_id", "horse_number"]]
    joined = wanted.merge(
        declared,
        on=["race_id", "horse_id", "horse_number"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    require(joined["_merge"].eq("both").all(), "SK_ACTIVE_HORSE_NOT_DECLARED")
    # S has no across-horse transforms, so restricting past IDs is exact and cheap.
    horses = set(clr_rows.horse_id)
    history = source_base.loc[
        source_base.horse_id.isin(horses), C.KEYS + ["race_date"]
    ].copy()
    observed = sed_rows.loc[sed_rows.horse_id.isin(horses)].copy()
    overlap = history.merge(
        observed[C.KEYS + ["race_date"]],
        on=C.KEYS,
        how="inner",
        validate="one_to_one",
        suffixes=("_base", "_sed"),
    )
    require(
        pd.to_datetime(overlap.race_date_base)
        .eq(pd.to_datetime(overlap.race_date_sed))
        .all(),
        "SK_SED_SOURCE_DATE_DIFFERS",
    )
    target = clr_rows[C.KEYS + ["race_date"]].reset_index(drop=True)
    stitched = pd.concat([history, target], ignore_index=True)
    s_all, s_audit = S.build(stitched, observed[C.KEYS + list(SED_FIELDS)])
    s_frame = s_all.iloc[len(history) :].reset_index(drop=True)
    k_frame, k_audit = K.build(
        clr_rows.reset_index(drop=True), peers[C.KEYS + list(KYI_FIELDS)]
    )
    require(
        s_frame[C.KEYS].equals(target[C.KEYS])
        and k_frame[C.KEYS].equals(target[C.KEYS]),
        "SK_TRANSFORM_TARGET_ORDER_CHANGED",
    )
    original = clr_rows.reset_index(drop=True)
    extra = pd.concat([s_frame[list(S_FEATURES)], k_frame[list(K_FEATURES)]], axis=1)
    require(list(extra) == list(FEATURES), "SK_FEATURE_ORDER_CHANGED")
    numeric = extra.to_numpy(float)
    require((np.isfinite(numeric) | np.isnan(numeric)).all(), "SK_OUTPUT_NONFINITE")
    result = pd.concat([original, extra], axis=1)
    require(result[list(original)].equals(original), "SK_CLR_INPUT_VALUES_CHANGED")
    audit_keys = original[list(KEYS)].assign(
        race_date=pd.to_datetime(original.race_date).dt.strftime("%Y-%m-%d"),
    )
    audit = {
        "schema_sha": SCHEMA_SHA,
        "day": day.isoformat(),
        "target_rows": len(result),
        "S_columns": len(S_FEATURES),
        "K_columns": len(K_FEATURES),
        "declared_peer_rows": len(peers),
        "source_population_rows": len(history),
        "source_sed_rows": len(observed),
        "source_lag_days": C.LAG_DAYS,
        "declared_roster_sha": identity_sha(peers[list(KEYS)].to_dict("records")),
        "current_key_sha": identity_sha(audit_keys.to_dict("records")),
        "current_odds_sha": identity_sha(
            original[C.KEYS + ["odds"]].to_dict("records")
        ),
        "S_source_rows": s_audit["source_rows"],
        "K_joined": k_audit["joined"],
        "coverage": {name: int(result[name].notna().sum()) for name in FEATURES},
        "static_feature_count": len(STATIC_FEATURES),
        "dynamic_price_feature": DYNAMIC_PRICE_FEATURE,
        "external_provenance_required": True,
        "legacy_lookup_reads": 0,
        "HTTP": 0,
        "database_writes": 0,
        "fits": 0,
    }
    return result, audit
