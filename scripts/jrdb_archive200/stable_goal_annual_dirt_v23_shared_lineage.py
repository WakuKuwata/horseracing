"""Fixed source treatment for shared UKC lineage codes in the v23 dirt root."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.layout import ukc
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_dirt_v21_body_load_latest as archive
from . import stable_goal_annual_dirt_v21_turn_specialist_latest as reference


OUT = archive.OUT.with_name("stable-goal-annual-dirt-v23-shared-lineage-20261205-v1")
BASELINE = "jrdb-stable-pl-flat-annual-turn-specialist-v23"
BASELINE_SHA = "6e5a12d6b789f9572817c313dfdf6060fca9e7630d5c16cf93235fe6d5d17838"
ROLES = ("sire_line", "damsire_line")
MIN_DISTINCT_HORSES = 64
UNRECOGNIZED = ("ukc_sire_line_other_or_unknown", "ukc_damsire_line_other_or_unknown")
c, flat = archive.c, archive.flat


def _codes(values):
    normalized = values.astype("string").str.strip()
    return normalized.where(normalized.str.fullmatch(r"[0-9]{4}") & ~normalized.isin(("0000", "9999")))


def vocabulary(learning):
    """Freeze supported codes from distinct dirt horses in the pre-calibration split."""
    known = learning.loc[learning.track_code.eq(2), ["horse_id", *ROLES]].drop_duplicates()
    role_observations = [pd.DataFrame({"horse": known.horse_id, "line": _codes(known[col])}) for col in ROLES]
    joined = pd.concat(role_observations, ignore_index=True).dropna()
    count = joined.groupby("line").horse.nunique().sort_index()
    visible = tuple(str(x) for x in count[count.ge(MIN_DISTINCT_HORSES)].index)
    c.require(bool(visible), "DIRT_UKC_LINEAGE_LEARNING_SUPPORT")
    return visible, count


def column_names(visible):
    return tuple(f"ukc_line_role_{code}" for code in visible) + UNRECOGNIZED


def project(rows, visible):
    """The 0/1/2/3 categories encode neither, damsire, sire, and both roles."""
    codes = [_codes(rows[name]).where(lambda x: x.isin(visible)) for name in ROLES]
    values = {
        label: (2 * codes[0].eq(code).fillna(False).to_numpy(np.int8)
                + codes[1].eq(code).fillna(False).to_numpy(np.int8))
        for label, code in zip(column_names(visible)[:len(visible)], visible, strict=True)
    }
    values.update({label: series.isna().to_numpy(np.int8) for label, series in zip(UNRECOGNIZED, codes, strict=True)})
    result = rows.assign(**values)
    support = pd.DataFrame(values, index=rows.index)
    parity = support.iloc[:, :len(visible)].to_numpy()
    np.testing.assert_array_equal((parity >= 2).sum(axis=1) + support[UNRECOGNIZED[0]], np.ones(len(rows)))
    np.testing.assert_array_equal((parity % 2).sum(axis=1) + support[UNRECOGNIZED[1]], np.ones(len(rows)))
    return result


def schema(original, visible):
    c.require(set(ROLES).issubset(original["categorical"]), "DIRT_UKC_LINEAGE_REPLACES_EXACT_TWO_ROLES")
    return {
        **original,
        "numeric": [*original["numeric"], *column_names(visible)],
        "categorical": [name for name in original["categorical"] if name not in ROLES],
    }


def assert_structural():
    test = pd.DataFrame({"sire_line": [None, "1109", None, "1109", "9999", "1308"],
                         "damsire_line": [None, None, "1109", "1109", "9999", "1109"]})
    subset = list(column_names(("1109",)))
    a = project(test, ("1109",))[subset]
    np.testing.assert_array_equal(a.iloc[:, 0], [0, 2, 1, 3, 0, 1])
    np.testing.assert_array_equal(a.iloc[:, 1], [1, 0, 1, 0, 1, 1])
    np.testing.assert_array_equal(a.iloc[:, 2], [1, 1, 0, 0, 1, 0])
    poisoned = test.assign(finish_order=900, **archive.peer.parent.ODDS_PROBES)
    pd.testing.assert_frame_equal(a, project(poisoned, ("1109",))[subset], check_exact=True)
    aligned = pd.DataFrame({"horse_id": [f"h{i}" for i in range(64)] + ["h1"] * 80,
                            "track_code": 2, "sire_line": ["1109"] * 64 + ["1308"] * 80,
                            "damsire_line": None})
    retained, counts = vocabulary(aligned)
    c.require(retained == ("1109",) and counts["1308"] == 1, "DIRT_UKC_LINEAGE_REPEATED_STARTS_NEUTRAL")


def register(output):
    from . import stable_goal_annual_dirt_v21_turn_specialist_latest_replay as v23
    from . import stable_v12_dirt_bloodline as lineage

    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    for mod in (ukc, archive, reference, v23, lineage):
        path = Path(mod.__file__).resolve()
        pins[str(path)] = c.file_sha(path)
    cats = Path(__file__).with_name("stable_goal_flat_catboost_ranker.py").resolve()
    pins[str(cats)] = c.file_sha(cats)
    read = flat.production._doc
    base = read(reference.OUT / "report.json", "report_sha", pins)
    plan = read(reference.OUT / "registration.json", "registration_sha", pins)
    replay = read(reference.OUT / "replay-protocol.json", "protocol_sha", pins)
    locked = read(archive.reservoir.OUT / "report.json", "report_sha", pins)
    stock = read(archive.stock.OUT / "report.json", "report_sha", pins)
    c.require(
        base["report_sha"] == BASELINE_SHA and base["registration_sha"] == plan["registration_sha"]
        and base["original_replay_protocol_sha"] == replay["protocol_sha"]
        and locked["report_sha"] == archive.RESERVOIR_SHA and stock["report_sha"] == archive.STOCK_SHA
        and stock["full_bitwise_equality"] and locked["matched_complete_fields"]["races"] == 1517,
        "DIRT_UKC_LINEAGE_SIGNED_V23_COMPARISON",
    )
    for name, expected in base["files"].items():
        flat._checked_file(reference.OUT / name, expected, pins)
    lineage_source = read(flat.SOURCE / "registration.json", "registration_sha", pins)
    source = flat.SOURCE / "features.parquet"
    verified = flat._checked_file(source, lineage_source["sources"][str(source)], pins)
    cards = pd.read_parquet(verified, columns=["race_date", "race_id", "horse_id", "track_code", *ROLES],
                            filters=[("race_date", ">=", "2016-01-01"), ("race_date", "<", "2025-01-01"), ("track_code", "=", 2)])
    left = cards.loc[cards.race_date.lt("2024-01-01")]
    recent = cards.loc[cards.race_date.ge("2024-01-01")]
    basis, counts = vocabulary(left)
    encoding = project(recent, basis)
    assert_structural()
    corpus = {
        "learning_end_exclusive": "2024-01-01", "development_metadata_2024_only": True,
        "learning_starts": len(left), "learning_horses": int(left.horse_id.nunique()),
        "learning_distinct_literal_codes": len(counts), "supported_basis_codes": len(basis),
        "shared_literal_categories": len(set(_codes(left[ROLES[0]]).dropna()) & set(_codes(left[ROLES[1]]).dropna())),
        "development_starts": len(recent), "development_races": int(recent.race_id.nunique()),
        "development_same_code_both_roles": int(_codes(recent[ROLES[0]]).eq(_codes(recent[ROLES[1]])).sum()),
        "development_supported_rows": {role: int(encoding[unknown].eq(0).sum()) for role, unknown in zip(ROLES, UNRECOGNIZED, strict=True)},
    }
    return store.write_json("registration.json", c.seal({
        "candidate": "v23 main dirt root, shared literal UKC line role encoding",
        "archived_baseline_release": BASELINE, "archived_baseline_report_sha": BASELINE_SHA,
        "hypothesis": "The same JRDB line can inform a tree split whichever parent role carries it, while separate thresholds retain sire-versus-damsire evidence. Two disjoint native category spaces prevent that particular cross-role split.",
        "representation": {"output_per_supported_line": "2 × I(sire line) + I(damsire line); these four values are role codes, not genetic proportion claims",
                           "minimum_pre_calibration_distinct_dirt_horses_across_roles": MIN_DISTINCT_HORSES,
                           "unchanged_raw_source": "UKC version 3 official canonical four-character sire and damsire fields with identical JRDB lineage taxonomy",
                           "role_unknown_handling": "Separate binary indicator for each unsupported, missing, or malformed role; role category codes are not imputed",
                           "replace_only_categorical": list(ROLES), "new_signals_from_outcomes_or_static_external_data": False},
        "other_parts_held_fixed": "Both current v21 root objectives, calibration, training windows, feature sources, seed/trees and other categorical column handling. Keep v23 signed directional expert probabilities, gating, and 25% mix. First establish exact current v23 raw and chronology-safe stock graph before raw/after comparison.",
        "novelty": "Archived dirt bloodline studies use D−7 prior-performance line statistics in residual overlays. The CatBoost study altered both representation and learner/target with independent nominal one-hots. Earlier learned embedding processes all category roles independently. This candidate changes only two same-taxonomy input encodings in the incumbent tree components.",
        "input_only_development_census": corpus,
        "matched_races": locked["matched_complete_fields"]["races"],
        "matched_runners": locked["matched_complete_fields"]["runners"],
        "previously_used_calendar_not_globally_unseen": True,
        "fixed_candidate_specific_holdout_interval_end_exclusive": locked["locked_interval_end_exclusive"],
        "stock_correction_sha": stock["report_sha"], "reserve_sha": locked["report_sha"],
        "served_gate": "Freeze all three OOF dated v23 control predictions; compare paid-place, top2 and winner proper losses with day intervals; require material latest July prediction change and all-three evidence before any rollout consideration.",
        "technical_tests": {"four_role_states_and_missing_verified": True, "distinct_horses_prevent_repeat_support_inflation": True,
                            "same_day_jra_prices_and_target_outcome_mutation_leaves_encoding_bitwise_identical": True},
        "fitting_started": False, "saved_morning_used": False, "source_pins": pins,
    }, "registration_sha"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    print(register(args.output))
