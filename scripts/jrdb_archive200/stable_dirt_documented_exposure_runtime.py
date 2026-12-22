"""Load the frozen dirt exposure expert and apply its mutually exclusive v23 gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_goal_annual_dirt_v23_documented_exposure as exposure
from . import stable_goal_dirt_new_turn_specialist_july as direction


c, flat = direction.c, direction.flat
KEYS, HEADS = direction.KEYS, direction.HEADS
PERIOD = ("2026-07-01", "2027-01-01")
RECIPE = "dirt-verified-exposure-majority-25pct-v1"
LATEST_SHA = "0d80f6fe38d0f996ce9efbebac95eb0e13bf24c0d73cdf01234515b8f1cb2960"
EARLY_SHA = "87bb12a4638708fde1a92da646ee4d809905f9d7ad9661dc0f8418a26651208c"
ARCHIVE_GATE_SHA = "0078d0821cf4922804e60315901c03e611f04c49699fc3b5a96de46835362219"
PARENT_JULY_SHA = "5e20bc407d597311228e2e1f11ffd3576440b9bfde346e97aa5be6ea4a946166"
COMPONENTS = frozenset(f"{role}/{name}" for role in direction.MODEL_COMPONENTS for name in ("model.txt", "model-inputs.json"))


def _code():
    return {Path(module).name: c.file_sha(Path(module)) for module in (__file__, exposure.__file__)}


def prepare(destination):
    """Copy only verified July assets and readiness proofs into a release staging directory."""
    from . import stable_goal_annual_dirt_v23_documented_exposure_2022 as independent

    read = flat.production._doc
    original = read(exposure.OUT / "registration.json", "registration_sha", {})
    latest = read(exposure.OUT / "report.json", "report_sha", {})
    earlier = read(independent.OUT / "report.json", "report_sha", {})
    plan = read(independent.OUT / "registration.json", "registration_sha", {})
    implementation = read(exposure.OUT / "implementation.json", "implementation_sha", {})
    fit = read(exposure.OUT / PERIOD[0] / "fit-receipt.json", "fit_sha", {})
    c.require(
        latest["report_sha"] == LATEST_SHA and earlier["report_sha"] == EARLY_SHA
        and earlier["registration_sha"] == plan["registration_sha"]
        and plan["fixed_exposure_registration_sha"] == original["registration_sha"] == latest["registration_sha"]
        and fit["fit_sha"] == latest["fit_receipts"][PERIOD[0]]
        and fit["implementation_sha"] == implementation["implementation_sha"]
        and implementation["registration_sha"] == original["registration_sha"]
        and all(all(scores.values()) for scores in latest["all_three_improved_by_stage_and_sample"].values())
        and all(all(scores.values()) for scores in earlier["all_three_pooled_and_active"].values())
        and original["source_pins"][str(Path(exposure.__file__).resolve())] == _code()[Path(exposure.__file__).name],
        "DIRT_DOCUMENTED_EXPOSURE_RELEASE_ARCHIVE_BINDING",
    )
    store = ArtifactStore(Path(destination).resolve())
    files, predictor_orders = {}, []
    for group in direction.MODEL_COMPONENTS:
        prefix = f"fits/{PERIOD[0]}/{independent.CANDIDATE}/{group}"
        for source, target in (("stage-1.txt", "model.txt"), ("model-inputs.json", "model-inputs.json")):
            key = f"{prefix}/{source}"
            selected = flat._checked_file(exposure.OUT / key, fit["model_files"][key], {})
            dest = f"{group}/{target}"
            files[dest] = c.file_sha(store.write_bytes(dest, selected.read_bytes()))
            if source == "model-inputs.json":
                layout = c.read(selected)
                predictor_orders.append(layout["numeric"] + layout["categorical"])
    c.require(set(files) == COMPONENTS and predictor_orders[0] == predictor_orders[1], "DIRT_DOCUMENTED_EXPOSURE_RELEASE_COMPONENT_LAYOUT")
    for source, name in ((exposure.OUT / "registration.json", "frozen-rule.json"),
                         (exposure.OUT / "report.json", "latest-full-year.json"),
                         (independent.OUT / "report.json", "independent-2022.json")):
        files[name] = c.file_sha(store.write_bytes(name, source.read_bytes()))
    manifest = c.seal({
        "recipe": RECIPE, "parent_model": exposure.BASELINE,
        "parent_archive_gate_sha": ARCHIVE_GATE_SHA, "parent_July_fit_sha": PARENT_JULY_SHA,
        "period_end_exclusive": list(PERIOD), "mixture_share": exposure.MIX,
        "candidate_only_if_parent_direction_off": True, "known_form_counts": [1, 2],
        "unknown_counts_in_field_denominator": True, "same_day_jra_odds_used": False,
        "latest_annual_report_sha": LATEST_SHA, "confirmation_2022_report_sha": EARLY_SHA,
        "frozen_rule_sha": original["registration_sha"], "july_fit_sha": fit["fit_sha"],
        "predictor_order": predictor_orders[0], "files": files, "code_sha": _code(),
    }, "exposure_release_sha")
    store.write_json("exposure-manifest.json", manifest)
    return manifest


def load(bundle):
    """Return exact candidate model components, sealed registration, and bundle path."""
    bundle = Path(bundle).resolve()
    read = flat.production._doc
    manifest = read(bundle / "exposure-manifest.json", "exposure_release_sha", {})
    c.require(manifest["recipe"] == RECIPE and manifest["code_sha"] == _code()
              and tuple(manifest["period_end_exclusive"]) == PERIOD
              and manifest["parent_model"] == exposure.BASELINE
              and manifest["parent_archive_gate_sha"] == ARCHIVE_GATE_SHA and manifest["parent_July_fit_sha"] == PARENT_JULY_SHA
              and manifest["mixture_share"] == exposure.MIX and manifest["known_form_counts"] == [1, 2]
              and manifest["unknown_counts_in_field_denominator"] and manifest["candidate_only_if_parent_direction_off"]
              and manifest["same_day_jra_odds_used"] is False
              and set(manifest["files"]) == COMPONENTS | {"frozen-rule.json", "latest-full-year.json", "independent-2022.json"},
              "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_MANIFEST")
    paths = {name: flat._checked_file(bundle / name, digest, {}) for name, digest in manifest["files"].items()}
    for name, key, expected in (("frozen-rule.json", "registration_sha", manifest["frozen_rule_sha"]),
                                ("latest-full-year.json", "report_sha", LATEST_SHA),
                                ("independent-2022.json", "report_sha", EARLY_SHA)):
        c.require(read(paths[name], key, {})[key] == expected, "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_SCORE_HISTORY")
    models = {}
    for role in direction.MODEL_COMPONENTS:
        tree = lgb.Booster(model_file=str(paths[f"{role}/model.txt"]))
        spec = c.read(paths[f"{role}/model-inputs.json"])
        c.require(tree.feature_name() == spec["numeric"] + spec["categorical"] == manifest["predictor_order"]
                  and tree.current_iteration() == 82 and spec["reference_offset"] == 0.65,
                  "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_MODEL_FEATURES")
        models[role] = tree, spec
    return models, manifest, bundle


def predict(projected, incumbent, *, history, loaded):
    """Apply the expert after the exact existing v23 dirt projection and prediction."""
    models, manifest, bundle = loaded
    receipt = c.sealed(history[1], "history_sha")
    c.require(
        bool(len(projected)) and not projected.duplicated(KEYS).any() and projected.track_code.eq(2).all()
        and projected.race_date.eq(receipt["date"]).all()
        and date.fromisoformat(PERIOD[0]) <= date.fromisoformat(receipt["date"]) < date.fromisoformat(PERIOD[1]),
        "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_ASOF_AND_SCOPE",
    )
    pd.testing.assert_frame_equal(projected[KEYS].reset_index(drop=True), incumbent[KEYS].reset_index(drop=True),
                                  check_exact=True, check_dtype=False)
    flags = exposure.applies(projected)
    if not flags.any():
        return incumbent, ()
    active = flat._order(projected.loc[flags])
    predictor = {
        "period": {"anchor": PERIOD[0], "next_anchor": PERIOD[1]},
        "predictor_order": manifest["predictor_order"],
    }
    forecast = direction.incumbent.incumbent.predict(active, bundle, history=history, loaded=(models, predictor))
    pd.testing.assert_frame_equal(projected.loc[flags, KEYS].reset_index(drop=True), forecast[KEYS], check_exact=True, check_dtype=False)
    before = incumbent[HEADS].to_numpy(float)
    values = before.copy()
    values[flags] = (1 - exposure.MIX) * before[flags] + exposure.MIX * forecast[HEADS].to_numpy(float)
    np.testing.assert_array_equal(values[~flags], before[~flags])
    c.require(np.isfinite(values).all() and np.all((values >= 0) & (values <= 1))
              and np.all(np.diff(values, axis=1) >= -1e-12), "DIRT_DOCUMENTED_EXPOSURE_RUNTIME_COHERENT_MARGINALS")
    return incumbent.assign(**dict(zip(HEADS, values.T, strict=True))), tuple(active.race_id.unique())
