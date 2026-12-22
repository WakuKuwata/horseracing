"""Audit a declared-field JRDB place-vs-win PL residual before historical refits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.layout.kyi import LAYOUT as KYI
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_dirt_preparation_interval_audit as archive


c, flat, publisher = archive.c, archive.flat, archive.publisher
KEYS = archive.KEYS
ODDS = flat.refinement.odds
OUT = archive.OUT.with_name(
    "stable-goal-dirt-reference-place-residual-source-20261205-v2"
)
FEATURE = "ref_place_departure_from_win_pl"
PRICES = tuple(publisher.REF_FIELDS)
RAW_FIELDS = {field.name: field for field in KYI.fields}
JRA_RULE = "https://www.jra.go.jp/kouza/baken/"
REFERENCES = ("ref_win", "ref_place")


def _declared_depth(count):
    return np.select([count.ge(8), count.ge(5)], [3, 2], default=0)


def _read_program(day, bac, kyi, selected, *, with_reference):
    programs = {}
    for declared in publisher.long_dataset._decode(bac):
        race_id = publisher.race_id_from_key(declared.key, file_year=day.year)
        if race_id in selected:
            c.require(
                race_id not in programs
                and declared.race_date == day
                and declared.track_code == 2,
                "DIRT_REFERENCE_RESIDUAL_RAW_DECLARATION",
            )
            programs[race_id] = declared.head_count
    cards, quotes = defaultdict(dict), []
    lines, bad, _ = publisher.split_records(kyi.raw, KYI.record_length - 2)
    c.require(lines and not bad, "DIRT_REFERENCE_RESIDUAL_RAW_KYI_FRAMING")
    for line, _, raw in lines:
        rid = publisher.race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
        if rid not in selected:
            continue
        hid = publisher.horse_id_from_blood_no(
            raw[10:18].decode("ascii"), race_year=day.year
        )
        number = int(raw[8:10])
        c.require(
            hid and number not in cards[rid],
            "DIRT_REFERENCE_RESIDUAL_KYI_UNIQUE_IDENTITY",
        )
        cancelled = publisher.decode_field(raw, RAW_FIELDS["cancelled"], line)
        cards[rid][number] = (hid, not bool(cancelled))
        if with_reference and not cancelled:
            published = [
                publisher.decode_field(raw, RAW_FIELDS[name], line) for name in PRICES
            ]
            quotes.append((day.isoformat(), rid, hid, number, *published))
    counts = []
    for rid, expected in selected.items():
        found = cards[rid]
        size = programs.get(rid)
        valid = size == len(found) and expected == {
            (hid, number) for number, (hid, active) in found.items() if active
        }
        counts.append((day.isoformat(), rid, size if valid else None, valid))
    return counts, quotes


def _program_member(day, candidates, kyi):
    datasets = publisher.long_dataset
    if len(candidates) == 1:
        return datasets._member(c.ROOT, candidates[0], day)

    def key(record):
        return publisher.race_id_from_key(record.key, file_year=day.year)

    expected = {race for record in datasets._decode(kyi) if (race := key(record))}
    matched = []
    for reference in candidates:
        member = datasets._member(c.ROOT, reference, day)
        found = set()
        for record in datasets._decode(member):
            race = key(record)
            if race is None:
                continue
            c.require(
                record.race_date == day and race not in found,
                "DIRT_REFERENCE_RESIDUAL_BAC_EDITION_KEYS",
            )
            found.add(race)
        if found == expected:
            matched.append(member)
    c.require(len(matched) == 1, "DIRT_REFERENCE_RESIDUAL_UNIQUE_MATCHING_BAC_EDITION")
    return matched[0]


def inputs(rows, pins, *, verify_sources=False):
    ld = publisher.long_dataset
    lo, hi = (date.fromisoformat(rows.race_date.agg(mode)) for mode in ("min", "max"))
    originals, information = ld._inventory(c.ROOT, lo, hi)
    head = flat.production._doc(
        flat.refinement.RELEASE / "manifest.json", "release_sha", pins
    )
    c.require(head["archive"] == information, "DIRT_REFERENCE_RESIDUAL_DATED_ARCHIVE")
    path = c.ROOT / information["path"]
    flat._checked_file(path, information["sha256"], pins)
    flat._checked_file(
        path.with_name("qualification.final.json"),
        information["qualification_sha256"],
        pins,
    )
    fields, prices, members, missing = [], [], {}, []
    for stamp, part in rows.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        same_date = originals.get(day, {})
        kyi = ld._single(same_date, "KYI")
        bac_options = same_date.get("BAC", ())
        if not kyi or not bac_options:
            missing.append(stamp)
            continue
        raw_kyi = ld._member(c.ROOT, kyi, day)
        raw_bac = _program_member(day, bac_options, raw_kyi)
        expected = {
            rid: set(
                field[["horse_id", "horse_number"]].itertuples(index=False, name=None)
            )
            for rid, field in part.groupby("race_id", sort=False)
        }
        counts, raw_prices = _read_program(
            day, raw_bac, raw_kyi, expected, with_reference=verify_sources
        )
        fields.extend(counts)
        prices.extend(raw_prices)
        members[stamp] = {
            item.kind: publisher.morning.reference(item)["member_sha256"]
            for item in (raw_bac, raw_kyi)
        }
        if len(bac_options) > 1:
            members[stamp]["multiple_BAC_selected_by_full_KYI_race_key_equality"] = (
                sorted(entry["sha256"] for entry in bac_options)
            )
    info = pd.DataFrame(
        fields, columns=["race_date", "race_id", "declared_count", "valid_source_field"]
    )
    references = pd.DataFrame(prices, columns=[*KEYS, *PRICES])
    return info, references, members, missing


def project(rows, fields):
    ordered = rows[[*KEYS, "field_size", *REFERENCES]].merge(
        fields, on=KEYS[:2], how="left", validate="many_to_one"
    )
    pd.testing.assert_frame_equal(
        rows[KEYS], ordered[KEYS], check_exact=True, check_dtype=False
    )
    amount = pd.to_numeric(ordered.declared_count)
    depth = _declared_depth(amount.fillna(0))
    active = ordered.groupby("race_id", sort=False).horse_id.transform("size")
    okay = ordered.valid_source_field.eq(True) & ordered.field_size.eq(active)
    okay &= (depth >= 2) & (depth == _declared_depth(active))
    clean = np.isfinite(
        ordered[list(REFERENCES)].to_numpy(dtype=float, na_value=np.nan)
    ).all(axis=1)
    valid = (okay & clean).groupby(ordered.race_id, sort=False).transform("all")
    x = ordered.loc[valid]
    residual = np.full(len(ordered), np.nan)
    if not x.empty:
        wins = x.ref_win.to_numpy(float)
        size = ODDS.sizes_from_ids(x.race_id.to_numpy())
        paid = ODDS.marginals(wins, size)[np.arange(len(x)), depth[valid] - 1]
        c.require(
            np.isfinite(paid).all() and (paid > 0).all(),
            "DIRT_REFERENCE_RESIDUAL_VALID_PL",
        )
        residual[valid] = x.ref_place.to_numpy(float) - np.log(paid / depth[valid])
    reasons = {
        "certified_declared_fields": ordered.loc[
            ordered.valid_source_field.eq(True), "race_id"
        ].nunique(),
        "ambiguous_or_below_minimum_depth_fields": ordered.loc[
            ordered.valid_source_field.eq(True) & ~okay, "race_id"
        ].nunique(),
        "otherwise_usable_but_missing_reference_fields": ordered.loc[
            okay & ~valid, "race_id"
        ].nunique(),
        "valid_residual_fields": x.race_id.nunique(),
        "valid_residual_runners": len(x),
        "valid_pairs_by_declared_top_k": {
            str(k): int(count)
            for k, count in pd.Series(depth[valid], index=x.index)
            .groupby(x.race_id)
            .first()
            .value_counts()
            .items()
        },
    }
    return rows[KEYS].assign(**{FEATURE: residual}), reasons


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (__file__, ODDS.__file__, publisher.__file__)
    }
    signed = flat.production._doc(
        flat.SOURCE / "registration.json", "registration_sha", pins
    )
    file = flat.SOURCE / "features.parquet"
    rows = flat._order(
        pd.read_parquet(
            flat._checked_file(file, signed["sources"][str(file)], pins),
            columns=[*KEYS, "field_size", *REFERENCES],
            filters=[
                ("race_date", ">=", "2024-01-01"),
                ("race_date", "<", "2025-01-01"),
                ("track_code", "==", 2),
            ],
        )
    )
    prepared, raw_prices, proof, missing = inputs(rows, pins, verify_sources=True)
    matches = rows.merge(raw_prices, on=KEYS, how="left", validate="one_to_one")
    for name, source in zip(REFERENCES, PRICES, strict=True):
        rebuilt = ODDS._log_share(matches[source], matches.race_id)
        pd.testing.assert_series_equal(
            matches[name],
            rebuilt,
            check_names=False,
            check_dtype=False,
            check_exact=False,
            atol=1e-13,
            rtol=0,
        )
    derived, coverage = project(rows, prepared)
    poison, _ = project(rows.assign(**archive.signed.parent.ODDS_PROBES), prepared)
    pd.testing.assert_frame_equal(derived, poison, check_exact=True)
    support = derived[FEATURE].dropna()
    c.require(
        coverage["valid_residual_fields"] > 1000 and support.abs().max() > 0,
        "DIRT_REFERENCE_RESIDUAL_SOURCE_NONTRIVIAL",
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "definition": "log(JRDB reference place share) minus log(win-JRDB Plackett–Luce paid place inclusion / declared depth)",
                "declaration_contract": "Declared raw BAC count matches authenticated KYI cardinality, and forecast roster equals active KYI keys. Five through seven maps to Top2 and eight or more maps to Top3, under the official headcount convention. Withhold where pre-race cancellation flags cause a threshold crossing, the declared count is under five, sources are unknown or either entire JRDB reference row set is missing. Historical raw declared counts do not prove the earlier sale-opening roster.",
                "public_rule_reference_only": JRA_RULE,
                "tie_or_hjc_outcomes_used_in_projection": False,
                "development_coverage_year": "2024",
                "races": rows.race_id.nunique(),
                "runners": len(rows),
                "counts": coverage,
                "raw_KYI_reference_values_reconstructed_both": True,
                "max_absolute_reference_residual": float(support.abs().max()),
                "same_day_jra_quote_mutation_bitwise": True,
                "dated_source_member_hashes": proof,
                "missing_dates": missing,
                "source_pins": pins,
                "actual_fits": 0,
                "losses_or_target_outcomes_read": False,
            },
            "audit_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
