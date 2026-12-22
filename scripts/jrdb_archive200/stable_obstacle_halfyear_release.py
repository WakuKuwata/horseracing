"""Serve a signed half-year hurdle foundation through the unchanged v7 formulas."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_collateral_release as v7
from . import stable_v7_hurdle_native_inputs_walkforward as inputs


ROOT, common, serving, src = v7.ROOT, v7.common, v7.serving, v7.src
v6, v5 = v7.v6, v7.v6.v5
v4, v3, v2, v1 = v5.v4, v5.v4.v3, v7.v2, v7.v1
KEYS = list(v7.KEYS)
MODEL = "jrdb-stable-pl-obstacle-halfyear-v8"
ANCHOR = "2026-07-01"
OBJECTIVE = "top-three-plackett-luce"
HISTORICAL = "stable-goal-hurdle-early-archive-20261205-v2"
ROOT_COMPARISON = "stable-goal-hurdle-halfyear-archived-2x2-20261205-v1"
REPORTS = (
    "training-report.json",
    "training-registration.json",
    "historical-report.json",
    "historical-registration.json",
    "root-comparison-registration.json",
)
FILES = ("model.txt", "model-inputs.json", *REPORTS)
ODDS_PROBE = v7.PRICE_MUTATION


@dataclass(frozen=True)
class Stage:
    probabilities: np.ndarray
    proof: dict


@dataclass(frozen=True)
class VerifiedRelease:
    parent: dict
    shift: dict
    support: dict
    form: dict
    clock: dict
    idm: dict
    base: dict
    clock_archive: pd.DataFrame
    stage_weights: tuple
    model: lgb.Booster
    specification: dict


def release_path(root):
    return serving.artifact_root(Path(root)) / "releases" / MODEL / "manifest.json"


def _read(path, field):
    return common.sealed(common.read(path), field)


def _code_pins():
    modules = (inputs, inputs.original, v1, src, v2, v3, v4, v5, v6, v7, v3.clock)
    paths = {Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in modules)}
    return {
        str(path.relative_to(ROOT)): common.file_sha(path) for path in sorted(paths)
    }


def _historical_evidence(report, registration):
    primary = ("2019", "2020")
    combined = report["combined"]
    metrics = {"winner_nll", "top2_brier", "place_brier"}
    common.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["historical_comparison_passed"] is True
        and report["production_changed"] is False
        and report["saved_morning_evaluated_races"] == 0
        and report["same_day_odds_invariance_both_arms_all_stages"] is True
        and registration["saved_morning_used"] is False
        and registration["control_fit_same_coefficients_for_candidate"] is True
        and registration["fixed_candidate"] == "halfyear_full_canonical"
        and registration["fixed_reference"] == "annual_native_v1"
        and registration["primary"] == list(map(int, primary))
        and set(report["by_year"]) == set(primary)
        and registration["primary_races"]
        == combined["v1"]["races"]
        == combined["v7"]["races"]
        == 244,
        "OBSTACLE_HALFYEAR_ARCHIVE_APPROVAL",
    )
    for score in (*report["by_year"].values(), combined):
        for stage in ("v1", "v7"):
            result = score[stage]
            common.require(
                result["all_three_improved"] is True
                and set(result["metrics"]) == metrics
                and all(value["delta"] < 0 for value in result["metrics"].values()),
                "OBSTACLE_HALFYEAR_ARCHIVE_METRICS",
            )


def _training_evidence(report, registration, compared, model_files):
    source = report["models"]["obstacle"]
    period, contract = registration["period"], registration["contracts"]["obstacle"]
    common.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["status"] == "candidate_trained"
        and registration["same_day_jra_odds_in_predictors"] is False
        and registration["policy"]["history_from"]["obstacle"] == "2007-01-01"
        and period["anchor"] == ANCHOR
        and period["next_anchor"] == "2027-01-01"
        and source["trained_through"]
        < source["calibrated_from"]
        <= source["calibrated_through"]
        <= period["results_through"]
        < ANCHOR
        and contract["recipe"] == compared["common_recipe"]
        and contract["numeric"] == compared["features_by_arm_family"]["full_canonical"]
        and not contract["categorical"]
        and all(
            source["files"][f"obstacle/{name}"] == model_files[name]
            for name in FILES[:2]
        ),
        "OBSTACLE_HALFYEAR_TRAINING_BINDING",
    )


def _documents(folder):
    fields = (
        "report_sha",
        "registration_sha",
        "report_sha",
        "registration_sha",
        "registration_sha",
    )
    return tuple(
        _read(folder / name, field) for name, field in zip(REPORTS, fields, strict=True)
    )


def verify_release(root, release, *, directory=None):
    """Verify a staged or installed release, using the intact v7 chain as parent."""
    root = Path(root).resolve()
    folder = (
        release_path(root).parent if directory is None else Path(directory).resolve()
    )
    common.require(
        _read(folder / "manifest.json", "release_sha") == release
        and release["model"] == MODEL
        and release["source"] == "jrdb"
        and type(release["track_code"]) is int
        and release["track_code"] == 3
        and release["target_market_prices_used"] is False
        and release["history_lag_days"] == src.LAG_DAYS
        and set(release["files"]) == set(FILES)
        and release["code_sha"] == _code_pins(),
        "OBSTACLE_HALFYEAR_RELEASE_CONTRACT",
    )
    for name in FILES:
        v1._manifest_file(folder, release, name)
    train, training, retrospective, experiment, compared = _documents(folder)
    _historical_evidence(retrospective, experiment)
    _training_evidence(train, training, compared, release["files"])
    common.require(
        train["report_sha"] == release["foundation_training_sha"]
        and training["registration_sha"] == release["foundation_registration_sha"]
        and retrospective["report_sha"] == release["historical_evidence_sha"]
        and compared["registration_sha"] == release["root_comparison_registration_sha"]
        and release["period"] == training["period"]
        and release["model_year"] == date.fromisoformat(ANCHOR).year
        and release["training_cutoff"] == training["period"]["results_through"],
        "OBSTACLE_HALFYEAR_RELEASE_EVIDENCE",
    )
    parent = _read(v7.release_path(root), "release_sha")
    shift, shift_inputs, collateral_beta = v7.verify_release(root, parent)
    support, support_inputs, shift_beta = shift_inputs
    form, form_inputs, support_beta = support_inputs
    clock, form_beta, clock_inputs = form_inputs
    idm, clock_beta, clock_archive = clock_inputs
    base, experience_beta, idm_beta = v2.verify_release(root, idm)
    common.require(
        parent["release_sha"] == release["parent_release_sha"]
        and base["release_sha"]
        == parent["base_release_sha"]
        == release["base_release_sha"],
        "OBSTACLE_HALFYEAR_PARENT_RELEASE",
    )
    model = lgb.Booster(model_file=str(folder / "model.txt"))
    spec = common.read(folder / "model-inputs.json")
    common.require(
        spec["objective"] == OBJECTIVE
        and spec["numeric"]
        == model.feature_name()
        == training["contracts"]["obstacle"]["numeric"]
        and len(spec["numeric"]) == len(set(spec["numeric"]))
        and not any(
            "odds" in name or name in (*KEYS, *inputs.LABELS, "finish_order")
            for name in spec["numeric"]
        )
        and len(spec["temperatures"]) == 3
        and all(np.isfinite(item) and item > 0 for item in spec["temperatures"]),
        "OBSTACLE_HALFYEAR_PREDICTOR_CONTRACT",
    )
    return VerifiedRelease(
        parent,
        shift,
        support,
        form,
        clock,
        idm,
        base,
        clock_archive,
        (
            experience_beta,
            idm_beta,
            clock_beta,
            form_beta,
            support_beta,
            shift_beta,
            collateral_beta,
        ),
        model,
        spec,
    )


def prepare(output, *, root=ROOT):
    """Seal a candidate stage; the active markers and scheduler remain untouched."""
    root = Path(root).resolve()
    training = serving.artifact_root(root) / "training" / ANCHOR
    archive = root / "artifacts/jrdb-morning-dataset"
    origins = (
        training / "obstacle/model.txt",
        training / "obstacle/model-inputs.json",
        training / "report.json",
        training / "registration.json",
        archive / HISTORICAL / "report.json",
        archive / HISTORICAL / "registration.json",
        archive / ROOT_COMPARISON / "registration.json",
    )
    hashes = {
        name: common.file_sha(path) for name, path in zip(FILES, origins, strict=True)
    }
    train, registered, historical, protocol, compared = (
        _read(path, field)
        for path, field in zip(
            origins[2:],
            (
                "report_sha",
                "registration_sha",
                "report_sha",
                "registration_sha",
                "registration_sha",
            ),
            strict=True,
        )
    )
    _historical_evidence(historical, protocol)
    _training_evidence(train, registered, compared, hashes)
    parent = _read(v7.release_path(root), "release_sha")
    v7.verify_release(root, parent)
    store = ArtifactStore(Path(output).resolve())
    for name, path in zip(FILES, origins, strict=True):
        store.write_bytes(name, path.read_bytes())
    manifest = common.seal(
        {
            "model": MODEL,
            "source": "jrdb",
            "track_code": 3,
            "model_year": date.fromisoformat(ANCHOR).year,
            "training_cutoff": registered["period"]["results_through"],
            "period": registered["period"],
            "history_lag_days": src.LAG_DAYS,
            "parent_release_sha": parent["release_sha"],
            "base_release_sha": parent["base_release_sha"],
            "foundation_training_sha": train["report_sha"],
            "foundation_registration_sha": registered["registration_sha"],
            "historical_evidence_sha": historical["report_sha"],
            "root_comparison_registration_sha": compared["registration_sha"],
            "target_market_prices_used": False,
            "code_sha": _code_pins(),
            "files": hashes,
        },
        "release_sha",
    )
    path = store.write_json("manifest.json", manifest)
    verify_release(root, manifest, directory=path.parent)
    return path


def _scope(release, rows, day, cutoff):
    period = release["period"]
    common.require(
        cutoff.tzinfo is not None
        and cutoff.astimezone(serving.JST).date() == day
        and date.fromisoformat(period["anchor"])
        <= day
        < date.fromisoformat(period["next_anchor"])
        and (day - date.fromisoformat(period["results_through"])).days >= 8
        and not rows.empty
        and rows.track_code.eq(3).all()
        and rows.race_date.eq(day.isoformat()).all()
        and not rows[KEYS].duplicated().any(),
        "OBSTACLE_HALFYEAR_INFERENCE_SCOPE",
    )


def _clock_history(root, day, cutoff, archived, formal):
    end = day - timedelta(days=src.LAG_DAYS)
    members = src._recent_members(root, end, cutoff)
    common.require(
        formal == [src.morning.reference(member) for member in members],
        "OBSTACLE_HALFYEAR_CLOCK_RECEIPTS",
    )
    clocks = archived.loc[archived.race_date.le(end.isoformat())]
    additions = []
    for member in members:
        official = src._history_frame(src.sed_history(member))
        finished = official.loc[
            official.track_code.eq(3) & official.result_status.eq("finished")
        ]
        additions.extend(v3.clock.decode_finishers(member, v3.clock.keys(finished)))
    if additions:
        clocks = pd.concat([clocks, v3.clock.enrich(additions)], ignore_index=True)
    common.require(
        clocks.race_date.le(end.isoformat()).all()
        and not clocks.duplicated(KEYS[:3]).any(),
        "OBSTACLE_HALFYEAR_CLOCK_HISTORY",
    )
    return clocks


def _foundation(root, loaded, rows, day, cutoff):
    folder = v1._verified_release(root, loaded.base)
    archive = v1._manifest_file(folder, loaded.base, "history.parquet")
    history, formal = src.production_history(
        root,
        day,
        cutoff,
        pd.read_parquet(archive, columns=src.HISTORY),
        archive_ready_at=datetime.fromisoformat(loaded.base["archive_ready_at"]),
    )
    clocks = _clock_history(root, day, cutoff, loaded.clock_archive, formal)
    card = rows.assign(
        carried_weight=pd.to_numeric(rows.carried_weight, errors="raise")
    )
    features = src.project(card, history)
    common.require(
        features[KEYS].equals(card[KEYS].reset_index(drop=True)),
        "OBSTACLE_HALFYEAR_PROJECTED_ROSTER",
    )
    enriched = inputs.original.RouteHistory(history).project(features)
    enriched = inputs._kyi(enriched, card)
    clock_values = v3.clock.project(enriched, clocks)[:, v3.RECIPE["clock_version"]]
    enriched = enriched.assign(**dict(zip(inputs.CLOCK, clock_values.T, strict=True)))
    enriched = pd.concat([enriched, inputs._collateral(enriched, history)], axis=1)
    common.require(
        enriched[KEYS].equals(features[KEYS])
        and all(name in enriched for name in loaded.specification["numeric"]),
        "OBSTACLE_HALFYEAR_FEATURE_CONTRACT",
    )
    probability = v1._probabilities(loaded.model, enriched, loaded.specification)
    proof = {
        "previous_runs_sha": loaded.base["files"][archive.name],
        "recent_formal_sed": formal,
        "projector_sha": loaded.base["code_sha"][
            str(Path(src.__file__).relative_to(ROOT))
        ],
    }
    return features, Stage(probability, proof)


def _stage(previous, values, fallback, count, **metadata):
    return Stage(
        values,
        {
            **previous.proof,
            **metadata,
            "fallback_races": fallback,
            "adjusted_races": count - len(fallback),
        },
    )


def _chain(root, loaded, rows, day, cutoff, features, first):
    """Run the named v2–v7 overlays without rebinding any production function."""
    experience, idm, clock, form, support, shift, collateral = loaded.stage_weights
    count = rows.race_id.nunique()
    p2, fallback = v2.apply(
        features,
        first.probabilities,
        rows.get("idm", np.full(len(rows), np.nan)),
        experience,
        idm,
    )
    second = _stage(
        first,
        p2,
        fallback,
        count,
        base_release_sha=loaded.base["release_sha"],
        idm_input="JRDB_KYI",
    )

    try:
        clock_data = v3._production_form(
            root, rows, day, cutoff, loaded.clock_archive, second.proof
        )
    except (ValueError, OSError):
        clock_data = np.full((len(rows), len(v3.clock.HALF_LIVES), 8), np.nan)
    p3, after_clock = v3.apply(rows, p2, clock_data, clock, parent_fallback=fallback)
    third = _stage(
        second,
        p3,
        after_clock,
        count,
        parent_release_sha=loaded.idm["release_sha"],
        clock_history_sha=loaded.clock["files"]["clock-history.parquet"],
        clock_history_lag_days=src.LAG_DAYS,
        clock_recipe=v3.RULE,
        kyi_inputs=list(v3.KYI),
        parent_fallback_races=fallback,
    )

    form_data, jump_starts = None, None
    if len(after_clock) != count:
        try:
            ratings, clocks, jump_starts = v4._production_form(
                root, rows, day, cutoff, loaded.clock_archive, loaded.clock, third.proof
            )
            form_data = ratings, clocks
        except (ValueError, OSError, TypeError):
            pass
    p4, after_form = v4._apply(
        rows,
        p3,
        form,
        form=form_data,
        jump_starts=jump_starts,
        parent_fallback=after_clock,
    )
    fourth = _stage(
        third,
        p4,
        after_form,
        count,
        parent_release_sha=loaded.clock["release_sha"],
        form_recipe=v4.RULE,
        parent_fallback_races=after_clock,
    )

    projected = None
    if len(after_form) != count:
        try:
            projected = v5._input_rows(
                root, rows, day, cutoff, loaded.form, fourth.proof
            )
        except (ValueError, OSError, TypeError):
            pass
    p5, after_support = v5._apply(
        rows, p4, support, projected=projected, parent_fallback=after_form
    )
    fifth = _stage(
        fourth,
        p5,
        after_support,
        count,
        parent_release_sha=loaded.form["release_sha"],
        support_recipe=v5.RULE,
        parent_fallback_races=after_form,
    )

    bridge = None
    if len(after_support) != count:
        try:
            history = v6._bridge_history(root, day, cutoff, loaded.support, fifth.proof)
            bridge = v6._bridged(
                rows.loc[~rows.race_id.isin(after_support)], history, day
            )
        except (ValueError, OSError, TypeError):
            pass
    p6, after_bridge, no_bridge = v6._apply(
        rows, p5, p4, shift, bridged=bridge, parent_fallback=after_support
    )
    sixth = _stage(
        fifth,
        p6,
        after_bridge,
        count - len(no_bridge),
        parent_release_sha=loaded.support["release_sha"],
        v4_reference_release_sha=loaded.form["release_sha"],
        shift_recipe=v6.RULE,
        bridge_history_sha=v6.HISTORY_SHA,
        bridge_max_starts=v6.GATE_STARTS,
        bridge_max_days=v6.GATE_DAYS,
        parent_fallback_races=after_support,
        no_bridge_races=no_bridge,
    )

    book = None
    if len(after_bridge) != count:
        try:
            book = v7._history(root, day, cutoff, loaded.shift, sixth.proof)
        except (ValueError, OSError, TypeError):
            pass
    p7, after_collateral, no_collateral = v7._apply(
        rows, p6, collateral, book, parent_fallback=after_bridge
    )
    seventh = _stage(
        sixth,
        p7,
        after_collateral,
        count - len(no_collateral),
        parent_release_sha=loaded.shift["release_sha"],
        collateral_recipe=v7.RULE,
        collateral_history_sha=v6.HISTORY_SHA,
        parent_fallback_races=after_bridge,
        no_collateral_races=no_collateral,
    )
    return first, second, third, fourth, fifth, sixth, seventh


@threadpool_limits.wrap(limits=1)
def predict(root, release, rows, day, cutoff, *, directory=None):
    """Predict with the new foundation and preserve each overlay's fallback rules."""
    root = Path(root).resolve()
    loaded = verify_release(root, release, directory=directory)
    _scope(release, rows, day, cutoff)
    stock_features, first = _foundation(root, loaded, rows, day, cutoff)
    corrected = _chain(root, loaded, rows, day, cutoff, stock_features, first)[-1]
    return corrected.probabilities, {
        **corrected.proof,
        "correction_reference_release_sha": loaded.parent["release_sha"],
        "foundation_training_sha": release["foundation_training_sha"],
        "foundation_model_sha": release["files"]["model.txt"],
        "foundation_input_spec_sha": release["files"]["model-inputs.json"],
        "foundation_anchor": release["period"]["anchor"],
    }


@threadpool_limits.wrap(limits=1)
def compare_stock(root, release, rows, day, cutoff, *, directory=None):
    """Check that using the stock root reproduces the stock path at every stage."""
    root = Path(root).resolve()
    loaded = verify_release(root, release, directory=directory)
    _scope(release, rows, day, cutoff)
    features, raw, proof = v2._base_prediction(root, loaded.base, rows, day, cutoff)
    alternates = _chain(root, loaded, rows, day, cutoff, features, Stage(raw, proof))
    old = []

    def collect(probability, stage_proof):
        old.append(Stage(probability, stage_proof))

    result, evidence = v7.predict(
        root,
        loaded.parent,
        rows,
        day,
        cutoff,
        **{f"on_v{stage}": collect for stage in range(1, 7)},
    )
    old.append(Stage(result, evidence))
    agreement = {}
    for stage, (expected, actual) in enumerate(zip(old, alternates, strict=True), 1):
        np.testing.assert_array_equal(actual.probabilities, expected.probabilities)
        common.require(
            actual.proof == expected.proof, "OBSTACLE_HALFYEAR_STOCK_PROOF_PARITY"
        )
        agreement[f"v{stage}"] = True
    return agreement
