"""Compare recent signed roster, eligibility, projection and witness keys without scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_morning184 import common as c


ROOT = c.ROOT / "artifacts/jrdb-morning-dataset"
OUT = ROOT / "stable-goal-latest-surface-coverage-20261205-v1"
FIRST, LAST = "2025-11-02", "2026-11-02"
KEYS = ["race_date", "race_id", "horse_id", "horse_number"]
WHERE = [("race_date", ">=", FIRST), ("race_date", "<", LAST)]


def _doc(path, key, pins):
    pins[str(path)] = c.file_sha(path)
    return c.sealed(c.read(path), key)


def _table(path, expected, pins, columns):
    pins[str(path)] = c.file_sha(path)
    c.require(pins[str(path)] == expected, "SURFACE_CENSUS_SIGNED_TABLE_SHA")
    data = pd.read_parquet(path, columns=columns, filters=WHERE)
    if set(KEYS).issubset(data):
        c.require(not data.duplicated(KEYS).any(), "SURFACE_CENSUS_KEYS")
    return data


def _whole(official, evidence):
    common = official[KEYS].merge(evidence[KEYS], on=KEYS, validate="one_to_one")
    from_result, from_input, matched = (
        frame.groupby("race_id", sort=False).size()
        for frame in (official, evidence, common)
    )
    okay = matched.eq(from_result.reindex(matched.index)) & matched.eq(
        from_input.reindex(matched.index)
    )
    accepted = common.loc[common.race_id.isin(matched.index[okay])]
    return accepted, {
        "complete_matched_races": accepted.race_id.nunique(),
        "matched_runner_rows": len(accepted),
        "matched_days": accepted.race_date.nunique(),
        "official_races_missing_or_different": len(from_result)
        - accepted.race_id.nunique(),
        "tape_races_with_extra_or_different_keys": len(from_input)
        - accepted.race_id.nunique(),
        "races_per_calendar_year": accepted.groupby(accepted.race_date.str[:4])
        .race_id.nunique()
        .to_dict(),
    }


def _missing(summary, complete):
    missing = summary.loc[~summary.race_id.isin(complete.race_id)]
    return {
        "missing_race_ids": sorted(missing.race_id.tolist()),
        "observed_flags_not_causal_attribution": {
            "known_declared_to_started_field_change": int(
                missing.field_changed_after_card.eq(True).sum()
            ),
            "dead_heat_in_top_three": int(missing.dead_heat.eq(True).sum()),
            "basic_SED_settlement": int(missing.result_source.eq("basic_sed").sum()),
        },
    }


def _official(pins):
    folder = ROOT / "stable-three-year-official-races-20261204-v1"
    metadata = _doc(folder / "report.json", "report_sha", pins)
    race_cols = [
        "race_date",
        "race_id",
        "track_code",
        "started_count",
        "settlement_status",
        "result_source",
        "saved_morning_card",
        "saved_morning_field_matches_result",
        "field_changed_after_card",
        "dead_heat",
    ]
    runners = [*KEYS, "track_code", "result_status", "place_training_eligible"]
    races, rows = (
        _table(folder / file, metadata["files"][file], pins, columns)
        for file, columns in (
            ("races.parquet", race_cols),
            ("runners.parquet", runners),
        )
    )
    started = rows.loc[~rows.result_status.isin(("cancelled", "excluded"))]
    actual = started.groupby("race_id").size().reindex(races.race_id).to_numpy()
    c.require(
        races.settlement_status.eq("SETTLED").all()
        and started.place_training_eligible.all()
        and (races.started_count.to_numpy() == actual).all(),
        "SURFACE_CENSUS_SED_HJC_SETTLEMENT",
    )
    return metadata, races, started


def _flat_sources(pins):
    long = ROOT / "long-2007-20261108-v1"
    dated = ROOT / "stable-goal-morning-availability-cycle01-20261204-v1"
    manifest = _doc(long / "manifest.json", "manifest_sha", pins)
    fit = _doc(dated / "inputs.json", "inputs_sha", pins)
    ordinary = _table(
        dated / "training_full.parquet",
        fit["files"]["training_full.parquet"],
        pins,
        [*KEYS, "track_code"],
    )
    declarations, outcomes = [], []
    for year in ("2025", "2026"):
        locator = manifest["years"][year]["files"]
        for name, output, columns in (
            ("features", declarations, [*KEYS, "track_code", "entry_status"]),
            (
                "labels",
                outcomes,
                [
                    *KEYS,
                    "reason",
                    "training_eligible",
                    "place_label_status",
                    "place_training_eligible",
                ],
            ),
        ):
            item = locator[name]
            output.append(_table(long / item["path"], item["sha256"], pins, columns))
    labels = pd.concat(declarations).merge(
        pd.concat(outcomes), on=KEYS, validate="one_to_one"
    )
    return ordinary, labels.loc[labels.entry_status.eq("started")]


def _strict_flat(starters, races, ordinary, long, track_code):
    official, local = (
        frame.loc[frame.track_code.eq(track_code)] for frame in (starters, long)
    )
    labels_permitted = local.loc[
        local.training_eligible & local.place_training_eligible
    ]
    declaration, decl_info = _whole(official, local)
    eligible, elig_info = _whole(official, labels_permitted)
    projected, project_info = _whole(
        official, ordinary.loc[ordinary.track_code.eq(track_code)]
    )
    final = projected.loc[projected.race_id.isin(eligible.race_id)]
    final, final_info = _whole(official, final)
    blocked_labels = local.loc[
        local.race_id.isin(declaration.race_id)
        & ~local.race_id.isin(eligible.race_id)
        & ~(local.training_eligible & local.place_training_eligible)
    ]
    unique_reason = blocked_labels[
        ["race_id", "reason", "place_label_status"]
    ].drop_duplicates()
    return final, {
        "long_archive_declaration_key_parity": decl_info,
        "long_archive_flat_learner_label_eligibility": elig_info,
        "dated_flat_learner_projection_keys": project_info,
        "common_label_and_projection_population": final_info,
        "exclusive_exclusion_counts": {
            "long_archive_starter_key_disagreement": official.race_id.nunique()
            - declaration.race_id.nunique(),
            "stricter_flat_label_rules_after_matching_declarations": declaration.race_id.nunique()
            - eligible.race_id.nunique(),
            "incomplete_or_absent_dated_flat_inputs_after_eligible_labels": eligible.race_id.nunique()
            - final.race_id.nunique(),
        },
        "archive_label_status_pairs_can_overlap_by_race": {
            f"{label}/{payout}": int(len(group))
            for (label, payout), group in unique_reason.groupby(
                ["reason", "place_label_status"], dropna=False
            )
        },
        "excluded": _missing(races.loc[races.track_code.eq(track_code)], final),
    }


def _witness(pins, folder, tape, digest_key, *, document="report.json"):
    path = ROOT / folder
    sign = _doc(path / document, "report_sha", pins)
    digest = sign
    for key in digest_key:
        digest = digest[key]
    return _table(path / tape, digest, pins, KEYS), sign


def _turf(official, race_rows, pins):
    foundation, foundation_doc = _witness(
        pins,
        "stable-goal-turf-long-rival-factorial-20261205-v1",
        "strict-archive-raw.parquet",
        ("files", "strict-archive-raw.parquet"),
    )
    stock, stock_doc = _witness(
        pins,
        "stable-v16-research-baseline-20261202-v1",
        "turf-archive.parquet",
        ("output_file_sha", "turf-archive.parquet"),
    )
    candidate, candidate_doc = _witness(
        pins,
        "stable-goal-annual-turf-v16-20261205-v1",
        "historical-paired-predictions.parquet",
        ("prediction_tape_sha",),
    )
    exact, foundation_scope = _whole(official, foundation)
    witness, stock_scope = _whole(official, stock)
    analogue, candidate_scope = _whole(official, candidate)
    c.require(len(exact) == len(official), "SURFACE_CENSUS_TURF_FULL_RAW_KEY_PARITY")
    return {
        "fixed_turf_joint_archival_raw_keys": {
            "source_report_sha": foundation_doc["report_sha"],
            **foundation_scope,
        },
        "stock_v16_witness": {
            "source_report_sha": stock_doc["report_sha"],
            "source_basis": stock_doc["basis"],
            **stock_scope,
            "missing_on_whole_field": _missing(race_rows, witness),
        },
        "earlier_paired_v16_analogue": {
            "source_report_sha": candidate_doc["report_sha"],
            **candidate_scope,
            "available_matched_years": sorted(analogue.race_date.str[:4].unique()),
        },
        "latest_full_year_current_compound_turf_correction_witness_available": False,
    }


def _hurdle(official, race_rows, pins):
    input_keys, input_doc = _witness(
        pins,
        "stable-hurdle-three-year-cycles-20261204-v1",
        "official-obstacle-projections.parquet",
        ("projection_sha",),
        document="official-obstacle-projections.json",
    )
    older, historical_doc = _witness(
        pins,
        "stable-goal-hurdle-v7-algebra-20261205-v2",
        "fixed-algebra-predictions.parquet",
        ("tape_sha",),
    )
    data, input_scope = _whole(official, input_keys)
    stored, witness_scope = _whole(official, older)
    verified_modes = pd.Series(data.race_id.unique()).map(input_doc["projection_modes"])
    c.require(
        len(data) == len(official)
        and verified_modes.notna().all()
        and historical_doc["both_numeric_gates_pass"],
        "SURFACE_CENSUS_HURDLE_SIGNED_SOURCE",
    )
    return {
        "dated_projection": {
            "source_report_sha": input_doc["report_sha"],
            **input_scope,
            "mode_by_field_count": verified_modes.value_counts().to_dict(),
        },
        "old_fixed_v3_through_v7_archive_algebra": {
            "source_report_sha": historical_doc["report_sha"],
            **witness_scope,
            "stages": sorted(historical_doc["stored_immediate_anchor_checks"]),
            "missing_on_whole_field": _missing(race_rows, stored),
        },
        "current_v8_exact_corrected_whole_year_witness_available": False,
        "eligibility_note": "Uses obstacle-specific settled SED/HJC roster. The flat learner's long archive training_eligible flag excludes obstacles by design.",
    }


def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    ledger, official_races, starters = _official(pins)
    ordinary, long = _flat_sources(pins)
    surfaces = {}
    for track, name in ((1, "turf"), (2, "dirt"), (3, "hurdle")):
        races = official_races.loc[official_races.track_code.eq(track)]
        official = starters.loc[starters.track_code.eq(track)]
        result = {
            "jrdb_program_result_and_payout_matched_races": len(races),
            "eligible_official_starter_rows": len(official),
            "official_days": races.race_date.nunique(),
            "signed_settled_result_editions": races.result_source.value_counts().to_dict(),
            "races_with_saved_morning_keys_in_shared_ledger": int(
                races.saved_morning_field_matches_result.eq(True).sum()
            ),
        }
        if track in (1, 2):
            final, result["strict_flat_reference_path"] = _strict_flat(
                starters, official_races, ordinary, long, track
            )
        if track == 1:
            result.update(_turf(official, races, pins))
        elif track == 2:
            folder = ROOT / "stable-goal-annual-dirt-latest-reservoir-20261205-v1"
            signed = _doc(folder / "report.json", "report_sha", pins)
            artifact = "immutable-matched-evaluation-keys.parquet"
            keys = _table(folder / artifact, signed["files"][artifact], pins, KEYS)
            _, matched = _whole(final, keys)
            stock = _doc(
                ROOT / "stable-goal-annual-dirt-latest-stock-20261205-v1/report.json",
                "report_sha",
                pins,
            )
            c.require(
                matched["complete_matched_races"]
                == stock["certified_reserved_fields"]
                == 1517
                and stock["full_bitwise_equality"],
                "SURFACE_CENSUS_DIRT_STOCK_CONTROL",
            )
            result[
                "current_flat_reference_stock_v12_v13_with_dirt_v14_v16_passthrough"
            ] = {
                "source_report_sha": stock["report_sha"],
                **matched,
            }
        else:
            result.update(_hurdle(official, races, pins))
        surfaces[name] = result
    return store.write_json(
        "report.json",
        c.seal(
            {
                "period_inclusive_exclusive": [FIRST, LAST],
                "racing_timezone": "Asia/Tokyo",
                "whole_field_key": KEYS,
                "official_basis": "Verified JRDB BAC/KYI program, SED results and HJC official payout numbers. The installed ledger has no independent full JRA site reconciliation.",
                "official_ledger_sha": ledger["report_sha"],
                "official_ledger_qualification": ledger["denominator_basis"],
                "data_access": "Only roster/status/eligibility and projection keys were loaded from Parquet. Temporal retrospective availability is distinct from contemporaneously captured mornings.",
                "surfaces": surfaces,
                "source_pins": pins,
                "predictions_or_loss_fields_opened": False,
                "trained_or_refitted_models": 0,
                "public_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
