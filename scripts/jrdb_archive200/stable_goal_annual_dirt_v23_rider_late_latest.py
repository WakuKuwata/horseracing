"""Refit v23's dirt root with one fixed verified rider-specific late-clock feature."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_v23_preparation_latest as reference
from . import stable_goal_dirt_rider_pace_source_audit as clock
from . import stable_goal_dirt_rider_pace_source_native as technical


c, flat, latest = reference.c, reference.flat, reference.latest
KEYS, HEADS = reference.KEYS, reference.HEADS
OUT = reference.OUT.with_name(
    "stable-goal-annual-dirt-v23-rider-late-latest-20261205-v1"
)
CONTROL, CANDIDATE = ARMS = ("frozen_v23", "v23_plus_verified_rider_late_clock")
FEATURES = (clock.FEATURE,)
NATIVE_SHA = "f445990f1bec0014d3e6f9362a08ffbfa080666d2f16fc9e412296bdd1abbccd"


def _register(store):
    with TemporaryDirectory(prefix="jrdb-stable-rider-late-v23-") as scratch:
        old, eligible, schedule, foundation, control, baseline, pins = latest._register(
            ArtifactStore(Path(scratch))
        )
    for item in (
        __file__,
        reference.__file__,
        latest.__file__,
        clock.__file__,
        technical.__file__,
    ):
        path = Path(item).resolve()
        pins[str(path)] = c.file_sha(path)
    read, table = flat.production._doc, flat.production._table
    prior = read(latest.OUT / "report.json", "report_sha", pins)
    origin = read(latest.OUT / "registration.json", "registration_sha", pins)
    audited = read(clock.OUT / "report.json", "audit_sha", pins)
    definition = read(clock.OUT / "definition.json", "definition_sha", pins)
    present = read(clock.OUT / "native-source-audit.json", "native_audit_sha", pins)
    c.require(
        prior["report_sha"] == reference.BASELINE_SHA
        and prior["registration_sha"]
        == origin["registration_sha"]
        == old["registration_sha"]
        and prior["stock_v12_v13_bitwise"]
        and prior["same_day_quote_mutation_bitwise_raw_and_all_corrected_stages"]
        and audited["audit_sha"] == technical.ARCHIVE_SHA
        and audited["definition_sha"] == definition["definition_sha"]
        and present["archival_source_audit"] == audited["audit_sha"]
        and present["native_audit_sha"] == NATIVE_SHA
        and not present["same_day_outcomes_or_saved_scores_opened"]
        and not audited["target_outcomes_scored"]
        and not (audited["actual_fits"] or present["actual_model_fits"])
        and len(eligible) == 21522
        and eligible.race_id.nunique() == 1517,
        "DIRT_V23_RIDER_LATE_EXACT_PROVENANCE",
    )
    counts = audited["supported_target_scope"][
        "race_count_with_at_least_one_supported_runner"
    ]
    c.require(
        counts >= 250 and present["support"]["at_least_two_each_riders"] > 0,
        "DIRT_V23_RIDER_LATE_REFERENCE_SOURCE_SUPPORT",
    )
    known = {
        mode: table(
            latest.OUT / f"{mode}.parquet", prior["files"][f"{mode}.parquet"], pins
        )
        for mode in ("raw", "corrected")
    }
    for data in known.values():
        pd.testing.assert_frame_equal(
            data[KEYS], eligible, check_exact=True, check_dtype=False
        )
    fixed = reference._fixed_specialists(old["windows"], prior, pins)
    for vintage in fixed.values():
        for _, spec in vintage.values():
            c.require(
                spec["numeric"] == [*control["numeric"], *latest.frozen.turn.FEATURES]
                and spec["categorical"] == control["categorical"]
                and spec["reference_offset"] == 0.65,
                "DIRT_V23_RIDER_LATE_KEEP_DIRECTION_SPECIALIST_SCHEMA",
            )
    c.require(
        set(FEATURES).isdisjoint(control["numeric"] + control["categorical"]),
        "DIRT_V23_RIDER_LATE_ONE_PROJECTION_ONLY",
    )
    spec = {**control, "numeric": [*control["numeric"], *FEATURES]}
    plan = c.seal(
        {
            "scope": list(latest.SCOPE),
            "scope_reason": "Latest continuous candidate-specific blind year was independently fixed for this candidate before separate 2022 exact references were identified. The three existing chronological specialist checkpoints, exact global baselines and dated graph are already verified on this year. Latest dates were used by other hypotheses; no metric informed this source formulation or roster.",
            "exact_official_roster_sha": origin["frozen_cohort_sha"],
            "exact_official_race_ids": sorted(eligible.race_id.unique()),
            "new_root_feature": clock.FEATURE,
            "fixed_feature_definition_sha": definition["definition_sha"],
            "independent_2024_input_support_sha": audited["audit_sha"],
            "native_technical_input_support_sha": present["native_audit_sha"],
            "primary": list(ARMS),
            "windows": old["windows"],
            "official_archive_coverage": prior["official_archive_coverage"],
            "unchanged_v23_baseline_report_sha": prior["report_sha"],
            "unchanged_latest_stock_graph_sha": old[
                "same_annual_rosters_and_stock_coefficients"
            ],
            "per_anchor_frozen_v21_fit_shas": old["same_v21_checkpoint_each_anchor"],
            "unchanged_july_specialist_sha": reference.JULY_SHA,
            "fixed_25pct_share": latest.frozen.SHARE,
            "same_day_jra_odds_predictors": False,
            "saved_morning_score_performance": False,
            "qualification": "All three proper-loss point deltas negative raw and through unchanged graph on official whole field roster. Require native candidate roots actually change probabilities if qualifying.",
            "source_pins": dict(pins),
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    return (
        plan,
        old,
        eligible,
        schedule,
        foundation,
        control,
        spec,
        baseline,
        fixed,
        known,
        pins,
    )


def _inputs(store, registered):
    plan, old, eligible, schedule, foundation, _, _, _, _, _, pins = registered
    base, through, training, held, prior_source = latest._inputs(
        old, eligible, schedule, foundation, pins
    )
    fields = [*KEYS, "distance", "jockey_id"]
    dirt = pd.concat(
        [training.loc[training.track_code.eq(2), fields], held[fields]],
        ignore_index=True,
    )
    c.require(
        dirt.groupby(KEYS, sort=False)[["distance", "jockey_id"]]
        .nunique(dropna=False)
        .le(1)
        .all()
        .all(),
        "DIRT_V23_RIDER_LATE_SAME_CARD_ON_EACH_ASOF",
    )
    dirt = flat._order(dirt.drop_duplicates(KEYS))
    source = flat.refinement.RELEASE / "manifest.json"
    manifest = flat.production._doc(source, "release_sha", pins)
    path = flat._checked_file(
        source.with_name("form.parquet"), manifest["files"]["form.parquet"], pins
    )
    first = (
        date.fromisoformat(dirt.race_date.min()) - timedelta(days=clock.WINDOW)
    ).isoformat()
    last = (
        date.fromisoformat(dirt.race_date.max()) - timedelta(days=clock.LAG)
    ).isoformat()
    form = pd.read_parquet(
        path,
        columns=[
            *KEYS,
            "distance",
            "track_code",
            "jockey_id",
            "last_3f",
            "abnormal_code",
        ],
        filters=[
            ("race_date", ">=", first),
            ("race_date", "<=", last),
            ("track_code", "==", 2),
        ],
    )
    c.require(
        not form.duplicated(KEYS).any() and not form.empty,
        "DIRT_V23_RIDER_LATE_EXCLUSIVE_FORM_KEYS",
    )
    all_keys = flat._order(pd.concat([dirt[KEYS], form[KEYS]]).drop_duplicates(KEYS))
    people, editions, missing = clock._program_riders(all_keys, manifest, pins)
    history, historic_counts = clock._clock(form, people)
    cards = flat._order(dirt.merge(people, how="left", on=KEYS, validate="one_to_one"))
    both = cards.kyi_jockey_id.notna() & cards.jockey_id.notna()
    c.require(
        cards.loc[both, "kyi_jockey_id"].eq(cards.loc[both, "jockey_id"]).all(),
        "DIRT_V23_RIDER_LATE_DECLARE_KYI_MATCHES_ROOT_JOCKEY",
    )
    result, counts = [], {}
    for year, each in cards.groupby(cards.race_date.str[:4], sort=True):
        lower = (
            date.fromisoformat(each.race_date.min()) - timedelta(days=clock.WINDOW)
        ).isoformat()
        upper = (
            date.fromisoformat(each.race_date.max()) - timedelta(days=clock.LAG)
        ).isoformat()
        fact = history.loc[history.race_date.between(lower, upper)]
        computed, counts[year] = clock._contrast(each, fact)
        result.append(computed)
    features = flat._order(pd.concat(result, ignore_index=True))
    pd.testing.assert_frame_equal(
        features[KEYS], dirt[KEYS], check_exact=True, check_dtype=False
    )
    training = flat._order(
        training.merge(features, how="left", on=KEYS, validate="one_to_one")
    )
    held = flat._join(held, features, FEATURES)
    support = held[clock.FEATURE].notna()
    c.require(support.any(), "DIRT_V23_RIDER_LATE_NONEMPTY_EXACT_OFFICIAL_SUPPORT")
    proof = c.seal(
        {
            "registration_sha": plan["registration_sha"],
            "training_and_target_KYI_members": editions,
            "missing_KYI_dates": missing,
            "historical_form_release_sha": manifest["release_sha"],
            "formal_rider_clock_ledger_counts": historic_counts,
            "combined_train_test_projected_by_year": counts,
            "eligible_held_runners": int(support.sum()),
            "eligible_held_fields": held.loc[support, "race_id"].nunique(),
            "unchanged_specialist_gate": prior_source["target_gate"],
            "source_pins": dict(pins),
            "before_candidate_fitting_and_scoring": True,
        },
        "source_sha",
    )
    store.write_json("source-projection.json", proof)
    return base, through, training, held, proof


@threadpool_limits.wrap(limits=1)
def run(output, *, only_register=False):
    store = ArtifactStore(output.resolve())
    registered = _register(store)
    plan, _, eligible, *_, known, pins = registered
    if only_register:
        return store.root / "registration.json"
    with patch.multiple(
        reference,
        _inputs=_inputs,
        FEATURES=FEATURES,
        ARMS=ARMS,
        CONTROL=CONTROL,
        CANDIDATE=CANDIDATE,
    ):
        raw, fits, source = reference._fit(store, registered)
    with patch.multiple(reference.paired, ARMS=ARMS, CONTROL=CONTROL):
        corrected = reference.paired._correct(raw, pins)
    pd.testing.assert_frame_equal(
        corrected[KEYS], eligible, check_exact=True, check_dtype=False
    )
    incumbent, verified = (
        frame[[f"{name}_{head}" for head in HEADS]].to_numpy(float)
        for frame, name in (
            (corrected, CONTROL),
            (known["corrected"], latest.CANDIDATE),
        )
    )
    np.testing.assert_allclose(incumbent, verified, rtol=0, atol=1e-14)
    panels = {"raw": raw, "corrected": corrected}
    tapes = {
        name: store.write_parquet(f"{name}.parquet", data)
        for name, data in panels.items()
    }
    scores = {
        name: {
            "pooled": reference.fitting.measure(data, reference=CONTROL, arms=ARMS),
            "by_semester": {
                window["anchor"]: reference.fitting.measure(
                    reference.fitting._rows_for_fold(data, window),
                    reference=CONTROL,
                    arms=ARMS,
                )
                for window in plan["windows"]
            },
        }
        for name, data in panels.items()
    }
    qualifies = all(
        max(item["pooled"]["arms"][CANDIDATE]["delta"].values()) < 0
        for item in scores.values()
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "source_projection_sha": source["source_sha"],
                "archived_scope": plan["scope"],
                "new_candidate_trees": sum(
                    fit["new_actual_trees"] for fit in fits.values()
                ),
                "all_three_before_after_point_improve": qualifies,
                "scores": scores,
                "frozen_reference_raw_bitwise": True,
                "frozen_reference_corrected_max_abs_gap": float(
                    np.abs(incumbent - verified).max()
                ),
                "same_day_jra_quote_mutation_bitwise_raw_and_corrected": True,
                "all_correction_routes_and_specialist_sources_fixed": True,
                "saved_morning_scores_read": False,
                "public_changed": False,
                "fit_receipts": {
                    stamp: receipt["fit_sha"] for stamp, receipt in fits.items()
                },
                "files": {path.name: c.file_sha(path) for path in tapes.values()},
                "source_pins": dict(pins),
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fit"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(run(args.output, only_register=args.action == "register"), flush=True)
