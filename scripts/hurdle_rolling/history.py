"""D-7 jump history for the field specialist. Only settled starters enter the ledger."""

from datetime import date, timedelta

import pandas as pd

from scripts.jrdb_archive200 import stable_obstacle_clock_study as clock
from scripts.jrdb_archive200 import stable_obstacle_features as src
from scripts.jrdb_morning184 import common as c

KEYS = list(src.KEYS)
THROUGH = date(2026, 12, 13)
CARD = {"BAC", "KYI"}


def _daily(sed, cards):
    """Use the same formal result, clock and roster decoders as the v8 and JRDB studies."""
    c.require(
        src.morning.has_formal_details(sed)
        and all(cards[k].day == sed.day for k in CARD),
        "HURDLE_FIELD_HISTORY_EDITION",
    )
    data = src._history_frame(src.sed_history(sed))
    jumps = data.loc[data.track_code.eq(3)].drop(columns="trainer_id")
    if jumps.empty:
        return None
    rows, *_ = src.long_dataset._entries(sed.day, {k: [cards[k]] for k in CARD})
    fields = pd.DataFrame(rows)[KEYS + ["joken_code", "idm"]]
    finished = jumps.loc[jumps.result_status.eq("finished")]
    timings = clock.enrich(clock.decode_finishers(sed, clock.keys(finished)))
    a = jumps.merge(
        timings[KEYS[:3] + ["seconds", "early", "late", "passing_gain", "rank"]],
        on=KEYS[:3],
        how="left",
        validate="one_to_one",
    ).merge(fields, on=KEYS, how="left", validate="one_to_one")
    a["op"] = a.joken_code.map({"A3": 0.0, "OP": 1.0})
    c.require(
        a[["op", "idm", "jockey_id"]].notna().all().all()
        and a["rank"].fillna(-1).eq(a.finish_order.fillna(-1)).all(),
        "HURDLE_FIELD_HISTORY_ALIGNMENT",
    )
    a["when"] = a.race_date.to_numpy("datetime64[D]").astype(int)
    a["course"] = a.venue_code.astype(int)
    a["rider"] = a.jockey_id.str.split(":").str[-1].astype(int)
    a["merit"] = 1 - (a.finish_order - 1) / (a.field_size - 1)
    a["done"] = a.finish_order.notna().astype(float)
    sec = a.seconds.where(a.seconds.between(140, 430))
    a["clock_edge"] = (
        (sec.groupby(a.race_id).transform("median") - sec) * 1000 / a.distance
    ).clip(-10, 10)
    a["closing"] = a.merit - a.late
    return a


def _join(hist, additions):
    chunks = [
        hist,
        *(a[hist.columns].astype(hist.dtypes) for a in additions if a is not None),
    ]
    out = pd.concat(chunks, ignore_index=True)
    c.require(
        not out.duplicated(["race_date", "horse_id"]).any()
        and not out.duplicated(["race_id", "horse_number"]).any()
        and out.groupby("race_id").race_id.transform("size").eq(out.field_size).all(),
        "HURDLE_FIELD_HISTORY_ROSTER",
    )
    return out.sort_values(["horse_id", "race_date"]).reset_index(drop=True)


def build(pins):
    """Extend the frozen research ledger with the signed JRDB archive, never a future card."""
    from scripts.rolling_surfaces import hurdle_opposition_inputs as opp
    from scripts.stable_rollover221 import flat_rows as f

    hist = opp.sources(pins)
    start = date.fromisoformat(hist.race_date.max())
    archive = f.Archive(pins, start=start, upper=THROUGH)
    calendar, _ = f.official_days(pins)
    additions, refs = [], {}
    for day in f.race_days(archive, start, THROUGH, calendar):
        members = {k: archive._archived(day, k) for k in sorted(CARD | {"SED"})}
        block = _daily(members["SED"], members)
        if day == start:
            # Last research day is the seam: require exact roster, clocks and past features.
            expected = hist.loc[hist.race_date.eq(str(day))].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                _join(hist.iloc[:0], [block]), expected, check_exact=True
            )
            continue
        refs[str(day)] = {k: src.morning.reference(v) for k, v in members.items()}
        additions.append(block)
    out = _join(hist, additions)
    c.require(out.race_date.max() == str(THROUGH), "HURDLE_FIELD_HISTORY_INCOMPLETE")
    out.attrs["sources"] = refs
    return out


def _saved_card(day, cutoff):
    root = src.ROOT / "artifacts/jrdb-morning184/runs" / str(day) / "morning/collector"
    available = list(
        src.candidate_sources.morning_members(
            src.ROOT, CARD, lambda _: False, collector=root
        )
    )
    cards = {
        k: src.morning.latest_before([m for m in available if m.kind == k], cutoff)
        for k in CARD
    }
    c.require(all(cards.values()), "HURDLE_FIELD_PRIOR_CARD_MISSING")
    return cards


def extend(hist, day, cutoff, proof):
    """Replay the parent's exact as-of SED receipts, including late arrivals and revisions."""
    c.require(
        cutoff.utcoffset() is not None
        and cutoff.astimezone(src.morning.JST).date() == day,
        "HURDLE_FIELD_HISTORY_CUTOFF",
    )
    end = day - timedelta(days=src.LAG_DAYS)
    members = src._recent_members(src.ROOT, end, cutoff)
    c.require(
        proof["recent_formal_sed"] == [src.morning.reference(m) for m in members],
        "HURDLE_FIELD_HISTORY_RECEIPTS",
    )
    ready = hist.race_date.le(str(min(src.ARCHIVE_END, end)))
    additions = []
    refs = hist.attrs["sources"]
    for sed in members:
        stamp = str(sed.day)
        frozen = refs.get(stamp)
        if (
            frozen
            and frozen["SED"]["member_sha256"]
            == src.morning.reference(sed)["member_sha256"]
        ):
            ready |= hist.race_date.eq(stamp)
        else:
            additions.append(_daily(sed, _saved_card(sed.day, cutoff)))
    result = _join(hist.loc[ready], additions)
    c.require(result.race_date.le(str(end)).all(), "HURDLE_FIELD_HISTORY_LAG")
    # Pandas 3 infers str on Parquet read. Recover the original study's object keys.
    return result.astype({key: object for key in KEYS[:3]})
