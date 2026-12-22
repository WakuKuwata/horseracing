"""Encode the exact morning feature rows and the pre-adjustment annual winner."""

import datetime as dt

import pandas as pd

from scripts import jrdb_10am_feature_winner as winner
from scripts.jrdb_morning184 import common as C


EXACT = "JRA_OFFICIAL_EXACT_10AM"
AROUND = "JRA_OFFICIAL_AROUND_10AM"
JST = dt.timezone(dt.timedelta(hours=9))


def capture(prediction, sk, manifest, audit, *, price_source=EXACT):
    if audit.get("status") != "PROCESSED":
        return {}
    C.require(price_source in {EXACT, AROUND}, "TEN_AM_TRAINING_SOURCE_INVALID")
    raw = [c for c in manifest["columns"] if c not in winner.DERIVED]
    keys = winner.KEYS + ["odds"]
    left, right = prediction.frame.reset_index(drop=True), sk.reset_index(drop=True)
    C.require(left[keys].equals(right[keys]), "TEN_AM_TRAINING_FIELD_DIFFERS")
    matrix = winner.matrix(left, right, manifest["columns"])
    C.require(winner.native_frame_sha(matrix) == audit["features_sha"], "TEN_AM_TRAINING_MATRIX_CHANGED")
    rows = right[keys].join(right[raw].astype(float)).assign(current=left.p_raw)
    serial = rows.astype(object).where(rows.notna(), None).to_dict("records")
    return {"annual_training_input": C.seal({"columns": raw, "rows": serial,
              "matrix_sha": winner.native_frame_sha(matrix.astype(float)),
              "baseline_promotion_sha": audit["base_annual_promotion_sha"], "baseline_exponent": audit["base_calibration_exponent"],
              "price_source": price_source}, "input_sha")}


def read_input(record, manifest):
    payload = C.sealed(record["annual_training_input"], "input_sha")
    source = payload["price_source"]
    C.require(record["status"] in {"PUBLISHED", "ANNUAL_INPUT_CAPTURED"} and source in {EXACT, AROUND},
              "TEN_AM_TRAINING_RECORD_INVALID")
    columns = [c for c in manifest["columns"] if c not in winner.DERIVED]
    C.require(payload["columns"] == columns and payload["baseline_promotion_sha"] == manifest["baseline"]["base_annual_promotion_sha"]
              and payload["baseline_exponent"] == manifest["baseline"]["base_calibration_exponent"], "TEN_AM_TRAINING_BASELINE_CHANGED")
    nominal = dt.datetime.fromisoformat(record["nominal_time"])
    clock = dt.datetime.fromisoformat(record["official_quote"]["official_at"])
    observed = dt.datetime.fromisoformat(record["official_quote"]["observed_at"])
    published = dt.datetime.fromisoformat(record.get("recorded_at") or record["published_at"])
    post = dt.datetime.fromisoformat(record["scheduled_post_at"])
    C.require(all(value.tzinfo is not None and value.utcoffset() is not None
                  for value in (nominal, clock, observed, published, post)), "TEN_AM_TRAINING_QUOTE_TIME_INVALID")
    C.require(nominal.utcoffset() == dt.timedelta(hours=9) and nominal.time() == dt.time(10)
              and str(nominal.date()) == record["race_date"]
              and clock.astimezone(JST).date() == post.astimezone(JST).date() == nominal.date()
              and clock <= observed <= published < post
              and nominal <= observed and 90 <= (post - nominal).total_seconds() / 60 <= 510,
              "TEN_AM_TRAINING_QUOTE_TIME_INVALID")
    if source == EXACT:
        C.require(clock == nominal and observed < nominal + dt.timedelta(minutes=4), "TEN_AM_TRAINING_QUOTE_TIME_INVALID")
    else:
        C.require(observed < nominal + dt.timedelta(minutes=8)
                  and observed - clock <= dt.timedelta(minutes=5)
                  and published < nominal + dt.timedelta(minutes=30), "TEN_AM_TRAINING_QUOTE_TIME_INVALID")
    from_quote = {(r["horse_id"], r["horse_number"]): r["values"]["win_odds"] for r in record["official_quote"]["rows"]
                  if r["values"]["entry_status"] == "started"}
    frame = pd.DataFrame(payload["rows"])
    C.require(frame.race_id.eq(record["race_id"]).all() and len(frame) == len(from_quote) and not frame.duplicated(winner.KEYS).any()
              and all(from_quote.get((row.horse_id, row.horse_number)) == row.odds for row in frame.itertuples(index=False)),
              "TEN_AM_TRAINING_OFFICIAL_PRICE_DIFFERS")
    frame[columns] = frame[columns].astype(float)
    matrix = winner.matrix(frame.assign(p_raw=frame.current), frame, manifest["columns"]).astype(float)
    C.require(winner.native_frame_sha(matrix) == payload["matrix_sha"], "TEN_AM_TRAINING_MATRIX_CHANGED")
    return frame.assign(race_date=record["race_date"], year=nominal.year)
