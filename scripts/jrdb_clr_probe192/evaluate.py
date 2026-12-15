"""Fixed 192 race-objective/relative-feature substitutions versus CLR, with a non-ratcheting 112 raw gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_feature_probe181.evaluate import FIELDS, ensemble, fields, summary
from scripts.jrdb_feature_probe182 import runner as R182
from scripts.jrdb_feature_probe185 import evaluate as E185
from scripts.jrdb_race_probe190 import runner as R190

from . import runner as R

ALL_ARMS = ("RND146", "W", "OPP")
CONTROL_DEFINITION = {"native112": 0.5, "CLR": 0.5}
BLENDS = {a: {"native112": 0.5, "new_parent": 0.5} for a in R.FIT_ARMS}

GATE = {
    **{k: v for k, v in E185.GATE.items() if not k.startswith("screen_") and k not in {"tie_order", "primary_reference"}},
    "primary_reference": "native191_CLR_fixed_raw_50pct112_50pct190CLR",
    "raw_quality_references": ["current_CLR", "original_native112"],
    "raw_quality_requires_both": True,
    "hypotheses": list(ALL_ARMS),
    "screen_years": [2021, 2022, 2023],
    "screen_used_for_selection": False,
    "all_hypotheses_continue_all_periods": True,
    "familywise_alpha": 0.01,
    "family_hypotheses": 3,
    "per_hypothesis_alpha": 0.01 / 3,
    "improvement_confidence": 1 - 0.01 / 3,
    "confirm_selects_again": False,
    "fit_candidates_are_fixed_parent_substitutions": True,
    "probability_renormalization": False,
    "calibration_fit": False,
}
top1 = E185.top1


def parent_context(reg):
    result = {}
    for name, field, module in (
        ("native112", "baseline", R182),
        ("CLR", "blend_parent", R190),
    ):
        meta = reg[field]
        R.require(
            R.file_sha(meta["registration_path"]) == meta["registration_file_sha"],
            "PARENT_REGISTRATION_BYTES_CHANGED",
        )
        old = module.validate_registration(meta["registration_path"])
        R.require(
            old["registration_sha"] == meta["registration_sha"],
            "PARENT_REGISTRATION_CHANGED",
        )
        result[name] = (old, meta, module)
    return result


def weighted_raw(parts, definition):
    """Blend only complete identical fields, never renormalize race probability mass."""
    R.require(
        set(parts) == set(definition) and len(parts) >= 2, "BLEND_PARENT_SET_INVALID"
    )
    R.require(
        all(type(x) is float and 0 < x < 1 for x in definition.values())
        and sum(definition.values()) == 1,
        "BLEND_WEIGHTS_INVALID",
    )
    checked = {name: fields(frame) for name, frame in parts.items()}
    first = next(iter(checked.values()))
    R.require(
        all(x[FIELDS].equals(first[FIELDS]) for x in checked.values()),
        "BLEND_PARENT_FIELDS_DIFFER",
    )
    result = first[FIELDS].copy()
    result["p_raw"] = sum(
        definition[name] * checked[name].p_raw.to_numpy(float) for name in definition
    )
    return fields(result)


def _saved(reg, which, arm, year, seed, contexts, cache, *, replay):
    key_cache = (which, arm, year, seed)
    if key_cache in cache:
        return cache[key_cache]
    old, meta, module = contexts[which]
    job = {"arm": arm, "year": year, "seed": seed}
    key = module.job_id(job)
    path = Path(old["artifact_root"]) / f"completed/{key}.json"
    R.require(R.file_sha(path) == meta["receipts"][key], "PARENT_RECEIPT_CHANGED")
    done = module.completed_job(old, job, replay=replay)
    R.require(done is not None, "PARENT_FIT_MISSING")
    prediction = Path(old["artifact_root"]) / done["output"] / "predictions.parquet"
    value = (
        pd.read_parquet(prediction),
        {
            "job": job,
            "receipt_path": str(path),
            "receipt_file_sha": R.file_sha(path),
            "receipt_sha": done["receipt_sha"],
            "prediction_path": str(prediction),
            "prediction_file_sha": R.file_sha(prediction),
            "registration_sha": old["registration_sha"],
            "native_replay_verified": bool(replay),
        },
    )
    cache[key_cache] = value
    return value


def _new(reg, arm, year, seed, *, replay):
    job = {"arm": arm, "year": year, "seed": seed}
    done = R.completed_job(reg, job, replay=replay)
    R.require(done is not None, "CANDIDATE_FIT_MISSING")
    path = Path(reg["artifact_root"]) / f"completed/{R.job_id(job)}.json"
    prediction = Path(reg["artifact_root"]) / done["output"] / "predictions.parquet"
    return pd.read_parquet(prediction), {
        "job": job,
        "receipt_path": str(path),
        "receipt_file_sha": R.file_sha(path),
        "receipt_sha": done["receipt_sha"],
        "prediction_path": str(prediction),
        "prediction_file_sha": R.file_sha(prediction),
        "registration_sha": reg["registration_sha"],
        "native_replay_verified": bool(replay),
    }


def virtual_prediction(
    reg, arm, year, seed, contexts=None, cache=None, *, create=True, replay=False
):
    R.require(arm in ALL_ARMS or arm == "CONTROL_CLR", "BLEND_NOT_REGISTERED")
    R.require(
        type(year) is int
        and 2021 <= year <= 2026
        and type(seed) is int
        and 1 <= seed <= (15 if year == 2026 else 3),
        "VIRTUAL_JOB_NOT_REGISTERED",
    )
    R.require(
        reg["blend_definitions"] == BLENDS
        and reg["control_definition"] == CONTROL_DEFINITION,
        "BLEND_DEFINITION_CHANGED",
    )
    contexts = parent_context(reg) if contexts is None else contexts
    cache = {} if cache is None else cache
    definition = CONTROL_DEFINITION if arm == "CONTROL_CLR" else BLENDS[arm]
    parts, refs = {}, {}
    for name in definition:
        if name == "native112":
            part, audit = _saved(
                reg, "native112", "C112", year, seed, contexts, cache, replay=replay
            )
        elif name == "CLR":
            part, audit = _saved(
                reg, "CLR", "CLR", year, seed, contexts, cache, replay=replay
            )
        elif name == "new_parent":
            part, audit = _new(reg, arm, year, seed, replay=replay)
        else:
            raise R.ProbeRefused("UNREGISTERED_BLEND_PARENT")
        parts[name], refs[name] = (
            part,
            {k: v for k, v in audit.items() if k != "native_replay_verified"},
        )
    result = weighted_raw(parts, definition)
    directory = f"virtual/{arm}/year={year}/seed={seed}"
    root = Path(reg["artifact_root"]).absolute()
    R.require(
        not any(p.is_symlink() for p in (root, *root.parents)), "VIRTUAL_ROOT_INVALID"
    )
    bound = {
        "kind": "FIXED_RAW_PREDICTION_BLEND192",
        "job": {"arm": arm, "year": year, "seed": seed},
        "registration_sha": reg["registration_sha"],
        "definition": definition,
        "parents": refs,
        "new_fits": 0,
        "model_artifact_present": False,
        "probability_renormalization": False,
        "calibration_fit": False,
    }
    receipt_path, prediction_path = (
        root / directory / "receipt.json",
        root / directory / "predictions.parquet",
    )
    if not receipt_path.exists():
        R.require(create, "VIRTUAL_PREDICTION_MISSING")
        store = ArtifactStore(root)
        store.write_parquet(directory + "/predictions.parquet", result)
        receipt = {**bound, "prediction_file_sha": R.file_sha(prediction_path)}
        receipt["virtual_sha"] = identity_sha(receipt)
        store.write_json(directory + "/receipt.json", receipt)
    else:
        receipt = R.sealed(R.read(receipt_path), "virtual_sha")
        R.require(
            all(receipt.get(k) == v for k, v in bound.items())
            and receipt["prediction_file_sha"] == R.file_sha(prediction_path)
            and pd.read_parquet(prediction_path).equals(result),
            "VIRTUAL_PREDICTION_CHANGED",
        )
    return result, {
        "job": bound["job"],
        "virtual_sha": receipt["virtual_sha"],
        "receipt_file_sha": R.file_sha(receipt_path),
        "native_replay_verified": bool(replay),
        "new_fits": 0,
    }




def selected_arms(reg, stage):
    R.require(stage in R.STAGES, "STAGE_INVALID")
    return list(ALL_ARMS)


def stage_closure(reg, stage):
    path = Path(reg["artifact_root"]) / f"stages/{stage}.json"
    value = R.sealed(R.read(path), "stage_sha")
    arms = list(R.FIT_ARMS) if stage == "screen" else selected_arms(reg, stage)
    jobs = R.stage_jobs(reg, stage, arms)
    R.require(
        value["status"] == "STAGE_COMPLETE"
        and value["registration_sha"] == reg["registration_sha"]
        and value["stage"] == stage
        and value["jobs"] == len(jobs),
        "STAGE_CLOSURE_CHANGED",
    )
    receipts = []
    for job in jobs:
        done = R.completed_job(reg, job, replay=False)
        R.require(done is not None, "STAGE_FIT_MISSING")
        receipts.append(done["receipt_sha"])
    R.require(value["receipts"] == receipts, "STAGE_RECEIPTS_CHANGED")
    return path


def read_report(reg, stage):
    """Strictly read-only validation: missing virtual/report files are never recreated."""
    path = Path(reg["artifact_root"]) / f"evaluation/{stage}/report.json"
    value = R.sealed(R.read(path), "report_sha")
    R.require(
        value["registration_sha"] == reg["registration_sha"]
        and value["gate"] == GATE
        and value["stage"] == stage
        and value["stage_file_sha"] == R.file_sha(stage_closure(reg, stage)),
        "REPORT_CHANGED",
    )
    arms = selected_arms(reg, stage)
    expected = {f"evaluation/{stage}/{a}-ensemble.parquet" for a in arms} | {
        f"evaluation/{stage}/control-ensemble.parquet",
        f"evaluation/{stage}/native112-ensemble.parquet",
    }
    R.require(set(value["ensemble_files"]) == expected, "REPORT_FILES_CHANGED")
    for name, sha in value["ensemble_files"].items():
        R.require(
            R.file_sha(Path(reg["artifact_root"]) / name) == sha, "ENSEMBLE_CHANGED"
        )
    contexts, cache = parent_context(reg), {}
    for year in R.STAGES[stage]["years"]:
        for seed in range(1, R.STAGES[stage]["seeds"] + 1):
            for arm in ["CONTROL_CLR", *arms]:
                virtual_prediction(reg, arm, year, seed, contexts, cache, create=False)
    return value


def compare(candidate, control, native112, *, bootstrap=True):
    result = E185.compare(candidate, control, bootstrap=bootstrap)
    original = E185.compare(candidate, native112, bootstrap=False)
    result["raw_quality_pass_vs_CLR"] = result["raw_quality_pass"]
    result["raw_quality_vs_native112"] = original
    result["raw_quality_pass"] = bool(
        result["raw_quality_pass"] and original["raw_quality_pass"]
    )
    result["ordinary_99_improvement_supported"] = bool(
        result["improvement_supported"] and result["raw_quality_pass"]
    )
    result["improvement_supported"] = False
    result["noninferiority_pass"] = bool(
        result["noninferiority_pass"] and result["raw_quality_pass"]
    )
    result["familywise_improvement_ci"] = None
    if bootstrap and result["sufficient_population"]:
        a, b = fields(candidate), fields(control)
        _, la = summary(a)
        _, lb = summary(b)
        R.require(
            la[["race_id", "race_date"]].equals(lb[["race_id", "race_date"]]),
            "FAMILYWISE_PAIRED_RACES_DIFFER",
        )
        paired = la.assign(difference=la.nll.to_numpy() - lb.nll.to_numpy())
        paired["day"] = paired.race_date.dt.date.astype(str)
        daily = paired.groupby("day").difference.agg(["sum", "size"]).sort_index()
        ci = race_block_ratio_bootstrap_ci_v1(
            daily["sum"].to_numpy(), daily["size"].to_numpy(), list(daily.index),
            b=GATE["bootstrap_replicates"], seed=GATE["bootstrap_seed"],
            alpha=GATE["per_hypothesis_alpha"],
        ).row(0)
        result["familywise_improvement_ci"] = {
            "ci_low": float(ci.ci_low), "ci_high": float(ci.ci_high),
            "confidence": GATE["improvement_confidence"],
            "familywise_alpha": GATE["familywise_alpha"],
            "family_hypotheses": GATE["family_hypotheses"],
            "method": "two_sided_Bonferroni_3_paired_race_day_percentile",
            "bootstrap_replicates": GATE["bootstrap_replicates"],
            "bootstrap_seed": GATE["bootstrap_seed"],
        }
        result["improvement_supported"] = bool(
            ci.ci_high < -GATE["numerical_zero_tolerance"] and result["raw_quality_pass"]
        )
    if not result["raw_quality_pass"]:
        result["status"] = "RAW_QUALITY_FAILED"
    elif result["improvement_supported"]:
        result["status"] = "FAMILYWISE_IMPROVEMENT_SUPPORTED"
    elif result["noninferiority_pass"]:
        result["status"] = "NONINFERIOR"
    elif bootstrap and result["sufficient_population"]:
        result["status"] = "NOT_SUPPORTED"
    return result






def evaluate_stage(registration_path, stage):
    reg = R.validate_registration(registration_path)
    R.require(
        reg["evaluation_gate"] == GATE
        and reg["blend_definitions"] == BLENDS
        and reg["control_definition"] == CONTROL_DEFINITION,
        "GATE_CHANGED",
    )
    store = ArtifactStore(reg["artifact_root"])
    if store.path(f"evaluation/{stage}/report.json").exists():
        return read_report(reg, stage)
    stage_path, arms = stage_closure(reg, stage), selected_arms(reg, stage)
    contexts, cache = parent_context(reg), {}
    spec = R.STAGES[stage]
    result = {
        "status": "SCORED",
        "stage": stage,
        "registration_sha": reg["registration_sha"],
        "stage_file_sha": R.file_sha(stage_path),
        "gate": GATE,
        "arms": {},
        "fit_audit": [],
        "baseline_audit": [],
        "historical_revised": True,
        "unseen_holdout": False,
        "automatic_adoption": False,
    }
    controls, native112s = [], []
    candidates, annual = {a: [] for a in arms}, {a: {} for a in arms}
    for year in spec["years"]:
        control_parts, native_parts = [], []
        for seed in range(1, spec["seeds"] + 1):
            part, audit = virtual_prediction(
                reg, "CONTROL_CLR", year, seed, contexts, cache, replay=True
            )
            control_parts.append(part)
            result["baseline_audit"].append(audit)
            native_parts.append(
                _saved(
                    reg, "native112", "C112", year, seed, contexts, cache, replay=True
                )[0]
            )
        control = ensemble(control_parts, list(range(1, spec["seeds"] + 1)))
        native112 = ensemble(native_parts, list(range(1, spec["seeds"] + 1)))
        controls.append(control)
        native112s.append(native112)
        for arm in arms:
            parts = []
            for seed in range(1, spec["seeds"] + 1):
                part, audit = virtual_prediction(
                    reg, arm, year, seed, contexts, cache, replay=True
                )
                parts.append(part)
                result["fit_audit"].append(audit)
            candidate = ensemble(parts, list(range(1, spec["seeds"] + 1)))
            candidates[arm].append(candidate)
            annual[arm][str(year)] = compare(candidate, control, native112)
    control, native112 = (
        pd.concat(controls, ignore_index=True),
        pd.concat(native112s, ignore_index=True),
    )
    names = {
        f"evaluation/{stage}/control-ensemble.parquet": control,
        f"evaluation/{stage}/native112-ensemble.parquet": native112,
    }
    for arm in arms:
        combined = pd.concat(candidates[arm], ignore_index=True)
        result["arms"][arm] = {
            "by_year": annual[arm],
            "pooled": compare(combined, control, native112),
            "top1_candidate": top1(combined),
            "top1_control": top1(control),
            "recipe_kind": "FIXED_RAW_PARENT_SUBSTITUTION",
        }
        names[f"evaluation/{stage}/{arm}-ensemble.parquet"] = combined
    if stage == "final":
        previous = read_report(reg, "confirm")
        result["confirm_report_sha"] = previous["report_sha"]
        conclusions = {arm: E185.overall_conclusion(previous, result, arm) for arm in arms}
        for item in conclusions.values():
            item["multiplicity_adjusted_for_this_family"] = True
            item["multiplicity_adjusted_for_prior_research"] = False
        result["overall_conclusion"] = {
            "status": "THREE_FIXED_HYPOTHESES_COMPLETE",
            "by_arm": conclusions,
            "improved_arms": [a for a in arms if conclusions[a]["improvement_supported"]],
            "noninferior_arms": [a for a in arms if conclusions[a]["noninferiority_pass"]],
            "automatic_adoption": False,
            "unseen_holdout": False,
        }
    result["ensemble_files"] = {
        name: R.file_sha(store.write_parquet(name, frame))
        for name, frame in names.items()
    }
    R.validate_registration(registration_path)
    result["report_sha"] = identity_sha(result)
    store.write_json(f"evaluation/{stage}/report.json", result)
    return result
