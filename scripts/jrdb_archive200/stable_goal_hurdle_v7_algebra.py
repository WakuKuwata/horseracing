"""Check fixed v7 stage algebra on matched revised 2024–26 obstacle fields."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_halfyear_native as native


c, src, study, prior, v7 = (
    native.c,
    native.src,
    native.study,
    native.prior,
    native.deploy,
)
v6, v5 = v7.v6, v7.v6.v5
v4, v3, v2, v1 = v5.v4, v5.v4.v3, v7.v2, v7.v1
research, risk, ref = v4.research, v5.risk, v7.study.ref
KEYS, LABELS, HEADS = prior.KEYS, prior.LABELS, prior.HEADS
OUT = study.OUT.with_name("stable-goal-hurdle-v7-algebra-20261205-v1")
PERIODS = ("2024", "2025", "2026")
TOLERANCE = 1e-12
STAGES = ("v3", "v4", "v5", "v6", "v7")


def _read(path, key, pins):
    return prior._read(path, key, pins)


def _expected(pins):
    sources = (
        (v4.STUDY, "recent_pooled-predictions.parquet"),
        (v6.STUDY, "predictions.parquet"),
        (v7.STUDY, "predictions.parquet"),
    )
    tables = []
    for name, file in sources:
        folder = ref.ROOT / name
        report = _read(folder / "report.json", "report_sha", pins)
        checksum = (
            report["prediction_files"]["recent_pooled"]
            if name == v4.STUDY
            else report["predictions_sha"]
        )
        frame = prior._table(folder / file, checksum, pins)
        cohort = frame.race_date.str[:4].isin(PERIODS)
        if "period" in frame:
            cohort &= frame.period.isin(PERIODS)
        frame = frame.loc[cohort].reset_index(drop=True)
        tables.append(frame)
    first, middle, last = tables
    for other in (middle, last):
        study.prior.baseline._align(first, other, [*KEYS, *LABELS])
    c.require(
        first.race_id.nunique() == 331 and len(first) == 3777,
        "HURDLE_V7_ALGEBRA_OFFICIAL_DISTRIBUTION",
    )
    read = prior.replay.old._array
    stage = {
        "v3": read(first, "v3"),
        "v4": read(first, v4.RULE[:12]),
        "v5": read(middle, "v5"),
        "v6": read(middle, v6.RULE),
        "v7": read(last, v7.RULE),
    }
    np.testing.assert_array_equal(stage["v6"], read(last, "v6"))
    return first, stage


def _frozen(pins):
    root = v7.ROOT
    deployment = _read(v7.release_path(root), "release_sha", pins)
    release6, group6, beta7 = v7.verify_release(root, deployment)
    release5, group5, beta6 = group6
    release4, group4, beta5 = group5
    release3, beta4, group3 = group4
    release2, beta3, clock_history = group3
    base, c7, idm = v2.verify_release(root, release2)
    for module, release in zip(
        (v2, v3, v4, v5, v6, v7),
        (release2, release3, release4, release5, release6, deployment),
        strict=True,
    ):
        path = module.release_path(root)
        c.require(
            _read(path, "release_sha", pins) == release,
            "HURDLE_V7_ALGEBRA_RELEASE_DRIFT",
        )
        for file, checksum in release["files"].items():
            c.require(
                v1._manifest_file(path.parent, release, file).is_file(),
                "HURDLE_V7_ALGEBRA_FILE",
            )
            pins[str(path.with_name(file))] = checksum
    c.require(
        _read(v7.serving.obstacle_release_path(root), "release_sha", pins) == base,
        "HURDLE_V7_ALGEBRA_ROOT",
    )
    return deployment, base, (c7, idm, beta3, beta4, beta5, beta6, beta7), clock_history


def _inputs(clock_history, expected, frozen_base, pins):
    old = v4.research.previous
    base, _, release_evidence, dataset = ref._paths(pins)
    c.require(base == frozen_base, "HURDLE_V7_ALGEBRA_SIGNED_ROOT")
    cards, _ = old.shared.verified_cards(dataset, pins)
    profile, _ = v1._dataset_rows(ref.DATA, dataset)
    profile = old.shared.attach(
        old.shared.attach(profile, cards), old._comparison_cards(dataset, pins)
    )
    historical = profile.loc[profile.race_date.str[:4].isin(PERIODS)].reset_index(
        drop=True
    )
    study.prior.baseline._align(historical, expected, [*KEYS, *LABELS])
    official = prior._read(
        study.OUT / "official-obstacle-projections.json", "report_sha", pins
    )
    scoped = prior._table(
        study.OUT / "official-obstacle-projections.parquet",
        official["projection_sha"],
        pins,
    )
    matched = scoped.loc[scoped.race_id.isin(expected.race_id)].reset_index(drop=True)
    study.prior.baseline._align(historical, matched, [*KEYS, *LABELS])
    history_path = v1._manifest_file(ref.DATA, dataset, "history.parquet")
    history = prior._table(
        history_path, dataset["files"]["history.parquet"]["sha256"], pins, src.HISTORY
    )
    body = history[research.HISTORY_COLUMNS]
    rating = research._opponent_strength(body, pd.Index(profile.horse_id.unique()))
    ledger = risk._ledger(body, pd.Index(profile.horse_id.unique()))
    histories = {
        "clock": v3.clock.project(historical, clock_history),
        "form": (rating, clock_history),
        "support": (historical, risk._form(ledger, historical)),
        "post": official["projection_modes"],
    }
    # The historical source code builds the same bridge/collateral books from
    # the signed revised history. They apply D−7 internally to each field.
    histories["bridge"] = v7.study.prior.History(history)
    histories["collateral"] = v7.study.CollateralBook(
        history.loc[history.race_date.ge("2019-01-01")]
    )
    sign = _read(study.OUT / "report-100.json", "report_sha", pins)
    canonical = prior._table(
        study.OUT / "original-predictions.parquet",
        sign["baseline_predictions_sha"],
        pins,
    )
    canonical = canonical.loc[canonical.race_id.isin(expected.race_id)].reset_index(
        drop=True
    )
    study.prior.baseline._align(historical, canonical, [*KEYS, *LABELS])
    return (
        profile,
        historical,
        histories,
        release_evidence,
        prior.replay.old._array(canonical, prior.CONTROL),
    )


def _annual_reference(profile, cohort, base, evidence):
    selections = []
    for year in PERIODS:
        frame, p, proof = ref._historical(profile, base, evidence, int(year))
        expected = cohort.loc[cohort.race_date.str.startswith(year)]
        study.prior.baseline._align(frame, expected, [*KEYS, *LABELS])
        selections.append(p)
        print("verified annual foundation", year, proof["calibration_last"], flush=True)
    return np.concatenate(selections)


def _apply(rows, raw, parameters, history, expected=None):
    c7, idm, clock, form, support, shift, collateral = parameters
    applied = {"v1": raw}
    parity, fallbacks = {}, {}

    def accept(version, result):
        p, skipped = result[:2]
        applied[version], fallbacks[version] = p, skipped
        if expected is None or version not in expected:
            return True
        difference = np.abs(p - expected[version])
        parity[version] = {
            "maximum_absolute_difference": float(difference.max()),
            "runner_rows_over_tolerance": int(
                np.any(difference > TOLERANCE, axis=1).sum()
            ),
            "fallback_races": len(skipped),
            "passed": bool((difference <= TOLERANCE).all()),
        }
        print(version, parity[version], flush=True)
        return parity[version]["passed"]

    if not accept("v2", v2.apply(rows, raw, rows.idm, c7, idm)):
        return applied, parity
    if not accept(
        "v3",
        v3.apply(
            rows,
            applied["v2"],
            history["clock"],
            clock,
            parent_fallback=fallbacks["v2"],
        ),
    ):
        return applied, parity
    card = rows.assign(venue_code=rows.venue, track_code=3)
    if not accept(
        "v4",
        v4._apply(
            card,
            applied["v3"],
            form,
            form=history["form"],
            parent_fallback=fallbacks["v3"],
        ),
    ):
        return applied, parity
    if not accept(
        "v5",
        v5._apply(
            rows,
            applied["v4"],
            support,
            projected=history["support"],
            parent_fallback=fallbacks["v4"],
        ),
    ):
        return applied, parity
    bridge = history["bridge"].bridge_gate(ref._panel(rows, applied["v4"]))
    if not accept(
        "v6",
        v6._apply(
            rows,
            applied["v5"],
            applied["v4"],
            shift,
            bridged=bridge,
            parent_fallback=fallbacks["v5"],
        ),
    ):
        return applied, parity
    accept(
        "v7",
        v7._apply(
            card,
            applied["v6"],
            collateral,
            history["collateral"],
            parent_fallback=fallbacks["v6"],
        ),
    )
    return applied, parity


@threadpool_limits.wrap(limits=1)
def run(output, *, prepare_only=False):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module.__file__).resolve()): c.file_sha(module.__file__)
        for module in (native, study.prior, v1, v2, v3, v4, v5, v6, v7, risk)
    }
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    expected_rows, witness = _expected(pins)
    deploy, base, stages, clocks = _frozen(pins)
    profile, rows, history, release_report, canonical = _inputs(
        clocks, expected_rows, base, pins
    )
    recipe_registration = c.seal(
        {
            "role": "Frozen-algebra adoption sensitivity only; all 331 fields are revised archival, previously used, and do not establish live as-of eligibility or a new independent holdout.",
            "prior_time_method": "D−7 intrinsic JRDB histories plus revised archive cards. The annual baseline reproduces the release's old chronological vintage roots. Current coefficients are unchanged in the offline pure math, not used through serving or readiness guards.",
            "periods": list(PERIODS),
            "race_ids": sorted(set(rows.race_id)),
            "excluded_race_ids": sorted(set(history["post"]).difference(rows.race_id)),
            "coverage_after_matching": int(rows.race_id.nunique()),
            "actual_09_ready_archived_fields": 0,
            "frozen_correction_recipe_sha": deploy["release_sha"],
            "chronological_annual_root_release_sha": base["release_sha"],
            "six_month_root_archived_rule": prior.CONTROL,
            "old_arm_parity_required_before_outcome_scoring": {
                "stages": list(STAGES),
                "absolute_tolerance": TOLERANCE,
            },
            "future_selection_overlap": "Release adoption referred to 2024–25 teacher, 2026 checks and six mornings. H2 2023 selected the v7 recipe and is excluded.",
            "immutable_sources": pins,
        },
        "registration_sha",
    )
    registration = store.write_json("registration.json", recipe_registration)
    if prepare_only:
        return registration
    annual = _annual_reference(profile, rows, base, release_report)
    old_steps, parity = _apply(rows, annual, stages, history, witness)
    if tuple(parity) != STAGES or not all(p["passed"] for p in parity.values()):
        return store.write_json(
            "report.json",
            c.seal(
                {
                    "registration_sha": recipe_registration["registration_sha"],
                    "scope": "Stopped at first annual-root mismatch; no candidate or outcome score.",
                    "parity": parity,
                    "races": int(rows.race_id.nunique()),
                    "production_changed": False,
                },
                "report_sha",
            ),
        )
    candidate_steps, _ = _apply(rows, canonical, stages, history)
    repriced, _ = _apply(rows.assign(**v7.PRICE_MUTATION), canonical, stages, history)
    for version in candidate_steps:
        np.testing.assert_array_equal(candidate_steps[version], repriced[version])
    years = rows.race_date.str[:4]
    panels = {
        "all_331": rows.race_date.notna(),
        **{year: years.eq(year) for year in PERIODS},
    }
    score = {
        panel: {
            version: study._score(
                rows.loc[take], candidate_steps[version][take], old_steps[version][take]
            )
            for version in ("v1", *STAGES)
        }
        for panel, take in panels.items()
    }
    frame = study._frame(
        rows,
        {
            **{f"annual_{stage}": prob for stage, prob in old_steps.items()},
            **{f"canonical_{stage}": prob for stage, prob in candidate_steps.items()},
        },
    )
    p = store.write_parquet("predictions.parquet", frame)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": recipe_registration["registration_sha"],
                "scope": "Adoption sensitivity on revised prior periods, no independent final eligibility.",
                "parity": parity,
                "races": int(rows.race_id.nunique()),
                "stage_comparisons": score,
                "same_day_odds_mutation_bitwise": True,
                "predictions_sha": c.file_sha(p),
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    arguments = parser.parse_args()
    print(run(arguments.output, prepare_only=arguments.prepare_only), flush=True)
