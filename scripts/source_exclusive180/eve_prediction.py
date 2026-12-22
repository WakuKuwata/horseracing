"""Native 77-feature preview scored with evidence available on the previous day."""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_eval.source_exclusive180 import MODEL_VERSIONS
from horseracing_live.source_exclusive180 import RAW_COLUMNS
from horseracing_live.source_exclusive180_seal import fast_frame_sha
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.kyi import LAYOUT as KYI_LAYOUT
from horseracing_training.jrdb_feature_cycle179.model import BASELINE_FEATURES
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.market_ev import build_features
from horseracing_training.source_exclusive180.contract import CONTRACT_SHA, VERSION
from horseracing_training.source_exclusive180.dataset import native_frame_sha
from horseracing_training.source_exclusive180.production import (
    KEYS,
    SEEDS,
    NativeProduction,
    _mean,
)
from horseracing_training.source_exclusive180.schema import finalize_native_features

from .official import _field, _origin

JST = dt.timezone(dt.timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[2]
STATUSES = {"started", "cancelled", "excluded"}
SHA = re.compile(r"[0-9a-f]{64}")


class EvePredictionNotReady(ValueError):
    """A first-party preview reason code."""


def _require(valid, reason):
    if not valid:
        raise EvePredictionNotReady(reason)


def _time(value):
    try:
        when = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
        if isinstance(when, dt.datetime) and when.utcoffset() is not None:
            return when
    except ValueError:
        pass
    raise EvePredictionNotReady("EVE_PREDICTION_CLOCK_INVALID")


def _positive_price(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 1


def _market(quote, field, *, race_id, day, now, entry_sha):
    _require(
        quote.get("kind") == "eve_win_odds"
        and quote.get("source") == "jra_official"
        and quote.get("source_contract_version") == VERSION
        and quote.get("source_contract_sha") == CONTRACT_SHA
        and quote.get("entry_receipt_sha") == entry_sha
        and quote.get("quote_kind") in {"advance", "prev_day_final"}
        and quote.get("race_id") == race_id
        and quote.get("race_date") == day.isoformat()
        and isinstance(quote.get("body_sha256"), str)
        and bool(SHA.fullmatch(quote["body_sha256"])),
        "EVE_JRA_QUOTE_SCOPE_INVALID",
    )
    _origin(quote.get("source_url", ""))
    observed = _time(quote.get("observed_at"))
    _require(
        observed <= now
        and observed.astimezone(JST).date() == now.astimezone(JST).date(),
        "EVE_JRA_QUOTE_OBSERVATION_INVALID",
    )
    official = quote.get("official_at")
    if official is not None:
        official = _time(official)
        _require(
            official <= observed
            and official.astimezone(JST).date() == observed.astimezone(JST).date(),
            "EVE_JRA_QUOTE_OBSERVATION_INVALID",
        )
    rows = {}
    for row in quote.get("rows", []):
        number = row.get("horse_number")
        status = row.get("entry_status")
        odds = row.get("win_odds")
        _require(
            type(number) is int
            and number in field
            and number not in rows
            and row.get("horse_id") == field[number]["horse_id"]
            and status in STATUSES
            and (
                status != "started"
                or (
                    field[number]["entry_status"] == "started" and _positive_price(odds)
                )
            ),
            "EVE_JRA_QUOTE_FIELD_INVALID",
        )
        rows[number] = (status, odds)
    _require(set(rows) == set(field), "EVE_JRA_QUOTE_FIELD_INVALID")
    return rows


def _artifact(path):
    path = Path(path)
    _require(
        path.is_absolute()
        and path.is_relative_to(ROOT / "artifacts")
        and path.is_file()
        and not any(p.is_symlink() for p in (path, *path.parents)),
        "EVE_JRDB_REFERENCE_UNAVAILABLE",
    )
    return path


def _reference(runtime, field, *, race_id, day, now, entry_observed):
    """Use only KYI bytes matching the pinned receipt for this very entry card."""
    from .service import _read

    metadata = runtime["config"]["entry_receipts"][day.isoformat()]
    receipt_path = _artifact(metadata["path"])
    intent = _read(_artifact(receipt_path.with_name("write-intent.json")))
    _require(intent.get("day") == day.isoformat(), "EVE_JRDB_REFERENCE_UNAVAILABLE")
    manifest = _read(_artifact(intent["manifest_path"]), intent["manifest_file_sha"])
    item = manifest["files"]["KYI"]
    expected_sha = runtime["entry"]["raw_sha256"]["KYI"]
    _require(
        manifest.get("day") == day.isoformat()
        and manifest.get("source_contract_version") == VERSION
        and manifest.get("source_contract_sha") == CONTRACT_SHA
        and item.get("source") == "jrdb"
        and item.get("sha256") == expected_sha,
        "EVE_JRDB_REFERENCE_UNAVAILABLE",
    )
    seen_at = _time(item["observed_at"])
    _require(seen_at <= entry_observed <= now, "EVE_JRDB_REFERENCE_UNAVAILABLE")
    raw = _artifact(item["path"]).read_bytes()
    _require(
        hashlib.sha256(raw).hexdigest() == expected_sha,
        "EVE_JRDB_REFERENCE_UNAVAILABLE",
    )

    records, rejected, _ = split_records(raw, KYI_LAYOUT.record_length - 2)
    _require(bool(records) and not rejected, "EVE_JRDB_REFERENCE_UNAVAILABLE")
    prices = {}
    for _, _, record in records:
        if race_id_from_key(record[:8].decode("ascii"), file_year=day.year) != race_id:
            continue
        number = int(record[8:10].decode("ascii"))
        _require(
            number in field and number not in prices, "EVE_JRDB_REFERENCE_UNAVAILABLE"
        )
        native = field[number]
        blood_id = horse_id_from_blood_no(
            record[10:18].decode("ascii"),
            race_year=day.year,
            birth_date=dt.date.fromisoformat(native["birth_date"]),
        )
        _require(blood_id == native["horse_id"], "EVE_JRDB_REFERENCE_UNAVAILABLE")
        token = record[95:100].decode("ascii").strip()
        try:
            odds = float(token) if token else None
        except ValueError:
            raise EvePredictionNotReady("EVE_JRDB_REFERENCE_UNAVAILABLE") from None
        status = native["entry_status"]
        _require(
            status != "started" or _positive_price(odds),
            "EVE_JRDB_REFERENCE_UNAVAILABLE",
        )
        prices[number] = (status, odds)
    _require(set(prices) == set(field), "EVE_JRDB_REFERENCE_UNAVAILABLE")
    return prices, seen_at, expected_sha


def _feature_rows(history, entry, prices, *, race_id, day):
    raw = history.raw_rows[list(RAW_COLUMNS)]
    dates = pd.to_datetime(raw.race_date)
    _require(
        not raw.empty and dates.notna().all() and dates.dt.date.lt(day).all(),
        "EVE_HISTORY_CUTOFF_INVALID",
    )
    card_rows = []
    known = {
        "race_id",
        "horse_id",
        "horse_number",
        "frame",
        "sex",
        "age",
        "jockey_weight",
        "jockey_id",
        "trainer_id",
        "race_date",
        "venue_code",
        "race_number",
        "distance",
        "track_type",
        "race_class",
        "grade",
        "prize_money",
        "sire_line",
        "damsire_line",
    }
    # Include the published meeting program so the first/last race flags follow
    # the same recipe as training. Other races contribute no same-day outcomes.
    for item in entry["native_rows"]:
        if item["track_type"] in {"障", "障害"}:
            continue
        number = item["horse_number"]
        selected = item["race_id"] == race_id
        if (prices[number][0] if selected else item["entry_status"]) != "started":
            continue
        values = {key: item.get(key) if key in known else None for key in RAW_COLUMNS}
        for pedigree in ("sire_line", "damsire_line"):
            if values[pedigree] == "0000":
                values[pedigree] = None
        if selected:
            values["odds"] = prices[number][1]
        card_rows.append(values)

    card = pd.DataFrame(card_rows, columns=RAW_COLUMNS)
    combined = pd.concat([raw, card], ignore_index=True)
    all_features = build_features(combined)
    features = all_features.loc[all_features.race_id.eq(race_id)].copy()
    expected = {number for number, (status, _) in prices.items() if status == "started"}
    _require(
        len(expected) >= 2
        and len(features) == len(expected)
        and set(features.horse_number) == expected
        and features.race_ok.all()
        and set(BASELINE_FEATURES) <= set(features),
        "EVE_PREDICTION_FIELD_INVALID",
    )
    for kind in ("jockey", "trainer"):
        columns = [
            name
            for name in BASELINE_FEATURES
            if name.startswith(kind + "_") and name != "jockey_weight"
        ]
        features.loc[features[kind + "_id"].isna(), columns] = np.nan
    features.loc[
        features.jockey_id.isna() | features.trainer_id.isna(),
        [name for name in BASELINE_FEATURES if name.startswith("combo_")],
    ] = np.nan
    return finalize_native_features(features)


def compute_eve_forecast(
    runtime, quote, *, race_id, day, clock=lambda: dt.datetime.now(dt.UTC)
):
    """Run the registered win77 model from a genuine JRA quote or disclosed KYI proxy."""
    started = _time(clock())
    _require(
        type(day) is dt.date
        and started.astimezone(JST).date() + dt.timedelta(days=1) == day,
        "EVE_PREDICTION_REQUIRES_PREVIOUS_DAY",
    )
    entry = runtime["entry"]
    field = _field(entry, runtime["entry_sha"], day, [race_id])[race_id]
    entry_observed = _time(entry.get("observed_at"))
    _require(
        entry.get("status") == "COMMITTED"
        and entry_observed <= started
        and all(row.get("race_date") == day.isoformat() for row in field.values())
        and all(row.get("entry_status") in STATUSES for row in field.values())
        and all(row.get("track_type") not in {"障", "障害"} for row in field.values()),
        "EVE_JRDB_ENTRY_UNAVAILABLE",
    )
    posts = {_time(row.get("post_time")) for row in field.values()}
    _require(
        len(posts) == 1 and next(iter(posts)).astimezone(JST).date() == day,
        "EVE_JRDB_ENTRY_UNAVAILABLE",
    )

    if quote is None:
        prices, price_observed, price_sha = _reference(
            runtime,
            field,
            race_id=race_id,
            day=day,
            now=started,
            entry_observed=entry_observed,
        )
        market_used = "jrdb_reference"
    else:
        prices = _market(
            quote,
            field,
            race_id=race_id,
            day=day,
            now=started,
            entry_sha=runtime["entry_sha"],
        )
        price_observed = _time(quote["observed_at"])
        price_sha = quote["body_sha256"]
        market_used = "jra_official"

    production = runtime["production"]
    history = runtime["history"]
    _require(
        isinstance(production, NativeProduction)
        and production.quality["heads"]["win77"] == "PASS"
        and production.binding["activation_sha"] == identity_sha(runtime["config"])
        and len(production.heads["win77"]) == SEEDS["win77"]
        and [item.manifest["model_sha"] for item in production.heads["win77"]]
        == production.binding["model_shas"]["win77"],
        "EVE_MODEL_NOT_READY",
    )
    _require(
        history.audit.get("raw_rows_sha") == runtime["config"]["history_raw_rows_sha"]
        and fast_frame_sha(history.raw_rows) == history.audit.get("fast_frame_sha"),
        "EVE_HISTORY_CUTOFF_INVALID",
    )
    features = _feature_rows(history, entry, prices, race_id=race_id, day=day)
    probabilities = _mean(production.heads["win77"], features)
    _require(float(probabilities.sum()) > 0, "EVE_MODEL_ZERO_PROBABILITY_MASS")
    completed = _time(clock())
    _require(
        started <= completed
        and completed.astimezone(JST).date() == started.astimezone(JST).date(),
        "EVE_PREDICTION_REQUIRES_PREVIOUS_DAY",
    )
    horses = [
        {
            "horse_id": hid,
            "horse_number": int(number),
            "win_probability": float(probability),
            "win_odds": float(odds) if quote is not None else None,
        }
        for (_, hid, number, odds), probability in zip(
            features[KEYS + ["odds"]].itertuples(index=False, name=None),
            probabilities,
            strict=True,
        )
    ]
    return {
        "model_version": MODEL_VERSIONS["win77"],
        "computed_at": completed.isoformat(),
        "odds_kind": quote["quote_kind"] if quote is not None else None,
        "odds_observed_at": price_observed.isoformat() if quote is not None else None,
        "market_used": market_used,
        "horses": horses,
        "model_audit": {
            "entry_receipt_sha": runtime["entry_sha"],
            "history_raw_rows_sha": history.audit["raw_rows_sha"],
            "activation_sha": production.binding["activation_sha"],
            "feature_rows_sha": native_frame_sha(
                features[list(dict.fromkeys((*KEYS, *BASELINE_FEATURES)))]
            ),
            "model_shas": production.binding["model_shas"]["win77"],
            "market_source_sha": price_sha,
            "market_observed_at": price_observed.isoformat(),
            "market_official_at": quote.get("official_at")
            if quote is not None
            else None,
            "market_row_semantic_sha": identity_sha(
                [
                    [number, o]
                    for number, (status, o) in sorted(prices.items())
                    if status == "started"
                ]
            ),
            "unknown_race_day_fields": ["going", "weather", "weight", "weight_diff"],
            "previous_day_calibration_validated": False,
        },
    }
