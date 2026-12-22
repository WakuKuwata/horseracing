"""Posthoc time-snapshot mixtures of the fixed15-seed conditional model block.

A rate changes prediction weights inside the conditional half, never the
training sample fraction. The old112 block remains50% for every condition.
There is no fitting, parameter search, production activation or network path.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_clr_confirm196 import common as C
from scripts.jrdb_clr_confirm196 import evaluate as E196
from scripts.jrdb_clr_confirm196 import runner as R196
from scripts.jrdb_clr_update195 import runner as R195

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "artifacts/jrdb-clr-yearend198"
PRIOR = ROOT / "artifacts/jrdb-clr-confirm196/training/registration.json"
PRIOR_FILE_SHA = "f227475f1ec453fd1d1c15ce286c8acb431eb698dc4cf208d264dcb83a4f1e60"
OP196 = ROOT / "artifacts/jrdb-clr-confirm196/reviews/operational-terminal.json"
OP196_FILE_SHA = "318e19df73692a04b8106decd17aaf9d0f5126a6f27c1990876da816bb6d868b"
RATES = (0.25, 0.5, 1.0)
CUTOFFS = {"YEAR_END": "2025-12-31", "JUNE": "2026-06-30", "NOV1": "2026-11-01"}
LEGAL = {"h2_2026": ("YEAR_END", "JUNE"), "latest": ("YEAR_END", "JUNE", "NOV1")}
FIELDS = E196.FIELDS
SEEDS = tuple(range(1, 16))


def require(value, reason):
    if not value:
        raise ValueError(reason)


class Pins:
    """One execution's physical inputs with immutable stat fingerprints."""

    def __init__(self):
        self.files = {}
        self.stats = {}
        self.old = {}

    @staticmethod
    def fingerprint(p):
        s = p.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def bind(self, path, expected=None, *, old=False):
        p = Path(path).absolute()
        require(
            p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)),
            "REGULAR_INPUT_REQUIRED",
        )
        key = str(p)
        before = self.fingerprint(p)
        if key in self.files:
            require(self.stats[key] == before, "INPUT_CHANGED_DURING_EVALUATION")
            digest = self.files[key]
        else:
            with p.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(self.fingerprint(p) == before, "INPUT_CHANGED_DURING_HASH")
            self.files[key], self.stats[key] = digest, before
        if old:
            require(key in self.old, "PRIOR_PROOF_REFERENCE_REQUIRED")
            expected = self.old[key] if expected is None else expected
            require(expected == self.old[key], "PRIOR_PROOF_HASH_CONFLICT")
        require(expected is None or digest == expected, "SOURCE_BYTES_CHANGED")
        return p

    def read(self, path, seal=None, expected=None, *, old=False):
        p = self.bind(path, expected, old=old)
        value = C.read(p)
        return C.sealed(value, seal) if seal else value

    def stable(self):
        require(
            all(self.fingerprint(Path(p)) == s for p, s in self.stats.items()),
            "INPUT_CHANGED_DURING_EVALUATION",
        )


def allowed(snapshot, stage):
    require(
        stage in LEGAL and snapshot in LEGAL[stage], "FUTURE_SNAPSHOT_NOT_ADMISSIBLE"
    )
    require(
        pd.Timestamp(CUTOFFS[snapshot]) < pd.Timestamp(C.FOLDS[stage]["target_start"]),
        "SNAPSHOT_CUTOFF_NOT_BEFORE_TARGET",
    )


def mix_rate(current, small_final, rate):
    require(
        type(rate) in (float, int) and float(rate) in (0.0, *RATES),
        "RATE_NOT_REGISTERED",
    )
    a, b = E196.S.fields(current), E196.S.fields(small_final)
    require(a[FIELDS].equals(b[FIELDS]), "MIX_FIELDS_OR_ODDS_DIFFER")
    result = a[FIELDS].copy()
    result["p_raw"] = (1.0 - rate) * a.p_raw.to_numpy(float) + rate * b.p_raw.to_numpy(
        float
    )
    require(
        np.allclose(
            result.groupby("race_id").p_raw.sum(),
            a.groupby("race_id").p_raw.sum(),
            atol=1e-12,
            rtol=0,
        ),
        "RAW_RACE_MASS_NOT_PRESERVED",
    )
    return E196.S.fields(result)


def period_deltas(candidate, control, stage):
    _, a = E196.S.summary(candidate)
    _, b = E196.S.summary(control)
    require(
        a[["race_id", "race_date"]].equals(b[["race_id", "race_date"]]),
        "PERIOD_RACE_PAIRING_CHANGED",
    )
    f = a.assign(
        control_nll=b.nll.to_numpy(), delta_nll=a.nll.to_numpy() - b.nll.to_numpy()
    )
    f["period"] = f.race_date.dt.strftime("%Y-%m" if stage == "h2_2026" else "%Y-%m-%d")
    result = []
    for label, g in f.groupby("period", sort=True):
        result.append(
            {
                "period": label,
                "races": len(g),
                "candidate_winner_nll": float(g.nll.mean()),
                "control_winner_nll": float(g.control_nll.mean()),
                "delta_nll": float(g.delta_nll.mean()),
            }
        )
    return result


def _scope(root, pins, *, complete):
    root = Path(root).absolute()
    prior = pins.read(PRIOR, "registration_sha", PRIOR_FILE_SHA)
    op = pins.read(OP196, "review_sha", OP196_FILE_SHA)
    require(
        op["status"] == "OPERATIONAL_TERMINAL_PASS"
        and op["registration_sha"] == prior["registration_sha"],
        "PRIOR_TERMINAL_PROOF_CHANGED",
    )
    pins.old = op["physical_references"]
    regpath = root / "registration.json"
    registration = pins.read(regpath)
    require(
        registration["source196"] == {"path": str(PRIOR), "file_sha": PRIOR_FILE_SHA}
        and registration["source195"] == prior["parent_registration"]
        and registration["new_seeds"] == list(range(4, 16))
        and registration["automatic_adoption"] is False,
        "TRAINING_REGISTRATION_CHANGED",
    )
    old = pins.read(
        registration["source195"]["path"],
        "registration_sha",
        registration["source195"]["file_sha"],
        old=True,
    )
    inputs = registration["inputs"]
    require(
        inputs["training_cutoff"] == CUTOFFS["YEAR_END"]
        and inputs["train_from"] == "2007-01-01"
        and inputs["training_rows"] == 857267
        and inputs["rounds"] == 300
        and inputs["recipe"] == C.RECIPE
        and inputs["features"] == list(C.FEATURES)
        and inputs["numeric"] == list(C.NUMERIC)
        and inputs["categorical"] == list(C.CATEGORICAL)
        and inputs["objective_profile"] == C.O.PROFILE
        and inputs["runtime"] == C.runtime()
        and inputs["rows_file_sha"] == prior["dataset"]["file_sha"],
        "YEAR_END_TRAINING_SCOPE_CHANGED",
    )
    require(
        [x["seed"] for x in registration["reused"]] == [1, 2, 3],
        "REUSED_YEAR_END_SEEDS_CHANGED",
    )
    pins.bind(registration["trainer"]["path"], registration["trainer"]["file_sha"])
    marker = None
    if complete:
        marker = pins.read(root / "training-complete.json", "complete_sha")
        require(
            marker["status"] == "COMPLETE"
            and marker["registration_file_sha"] == pins.files[str(regpath)]
            and [x["seed"] for x in marker["fits"]] == list(range(4, 16)),
            "ALL_TWELVE_FITS_REQUIRED",
        )
    return prior, old, registration, marker


def _source(snapshot, seed, stage, root, scope, pins):
    allowed(snapshot, stage)
    prior, old, registration, marker = scope
    if snapshot == "YEAR_END" and seed >= 4:
        require(marker is not None, "ALL_TWELVE_FITS_REQUIRED")
        item = marker["fits"][seed - 4]
        folder = Path(root) / "fits" / f"seed={seed}"
        m = pins.read(
            folder / "manifest.json", "manifest_sha", item["manifest_file_sha"]
        )
        path = pins.bind(folder / "model.txt", item["model_sha"])
        require(
            m["registration_file_sha"] == marker["registration_file_sha"]
            and m["model_sha"] == item["model_sha"]
            and m["schema_version"] == "jrdb-clr-yearend198-model-v1"
            and m["job"] == {"config": "FULL_SMALL", "fold": "h1_2026", "seed": seed}
            and all(m[k] == v for k, v in registration["inputs"].items()),
            "NEW_YEAR_END_MODEL_CHANGED",
        )
    elif snapshot == "YEAR_END":
        job = {"config": "FULL_SMALL", "fold": "h1_2026", "seed": seed}
        done = R195.completed_job(old, job, replay=False)
        require(done is not None, "OLD_YEAR_END_MODEL_MISSING")
        folder = Path(old["artifact_root"]) / done["output"]
        pins.bind(
            Path(old["artifact_root"]) / f"completed/{R195.job_id(job)}.json", old=True
        )
        m = pins.read(folder / "manifest.json", "manifest_sha", old=True)
        path = pins.bind(folder / "model.txt", m["model_sha"], old=True)
        reused = registration["reused"][seed - 1]
        require(
            reused["receipt_sha"] == done["receipt_sha"]
            and reused["manifest"]["file_sha"]
            == pins.files[str(folder / "manifest.json")]
            and reused["model"]["file_sha"] == m["model_sha"]
            and all(m[k] == v for k, v in registration["inputs"].items()),
            "REUSED_YEAR_END_CONTEXT_CHANGED",
        )
    elif snapshot == "JUNE" and seed <= 3:
        item = prior["reused_small"][seed - 1]
        require(
            item["job"] == {"config": "FULL_SMALL", "fold": "h2_2026", "seed": seed},
            "JUNE_FOREIGN_SEED_CHANGED",
        )
        pins.bind(item["receipt"]["path"], item["receipt"]["file_sha"], old=True)
        m = pins.read(
            item["manifest"]["path"],
            "manifest_sha",
            item["manifest"]["file_sha"],
            old=True,
        )
        path = pins.bind(item["model"]["path"], item["model"]["file_sha"], old=True)
    else:
        fold = "h2_2026" if snapshot == "JUNE" else "latest"
        job = {"config": "FULL_SMALL", "fold": fold, "seed": seed}
        done = R196.completed_job(prior, job, replay=False)
        require(done is not None, "PRIOR_SMALL_MODEL_MISSING")
        folder = Path(prior["artifact_root"]) / done["output"]
        pins.bind(
            Path(prior["artifact_root"]) / f"completed/{C.job_id(job)}.json", old=True
        )
        m = pins.read(folder / "manifest.json", "manifest_sha", old=True)
        path = pins.bind(folder / "model.txt", m["model_sha"], old=True)
    require(
        m["training_cutoff"] == CUTOFFS[snapshot]
        and m["train_from"] == "2007-01-01"
        and m["rounds"] == m["actual_iterations"] == 300
        and m["objective_profile"] == C.O.PROFILE
        and m["recipe"] == C.RECIPE
        and m["features"] == list(C.FEATURES)
        and m["numeric"] == list(C.NUMERIC)
        and m["categorical"] == list(C.CATEGORICAL)
        and m["params"] == {**C.RECIPE["params"], "seed": seed}
        and m["job"]["seed"] == seed
        and m["runtime"] == C.runtime(),
        "SMALL_NATIVE_PROFILE_CHANGED",
    )
    return (
        path,
        m,
        {
            "snapshot": snapshot,
            "seed": seed,
            "training_cutoff": CUTOFFS[snapshot],
            "model_path": str(path),
            "model_sha": pins.files[str(path)],
            "manifest_sha": m["manifest_sha"],
            "fitted_by_evaluator": False,
        },
    )


def _small(snapshot, stage, target, root, scope, pins):
    allowed(snapshot, stage)
    ordered = target.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    group = C.O.sizes_from_ids(ordered.race_id.to_numpy())
    parts = []
    audit = []
    for seed in SEEDS:
        path, m, ref = _source(snapshot, seed, stage, root, scope, pins)
        booster = lgb.Booster(model_file=str(path))
        require(
            booster.feature_name() == m["features"]
            and booster.num_feature() == 146
            and booster.current_iteration() == 300,
            "LOADED_NATIVE_PROFILE_CHANGED",
        )
        matrix = C.design_matrix(ordered, m)
        scores = booster.predict(
            matrix, raw_score=True, num_threads=1, num_iteration=300
        )
        p = C.O.probabilities(scores, group)
        require(
            np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            "NATIVE_PROBABILITY_INVALID",
        )
        frame = ordered[FIELDS].copy()
        frame["p_raw"], frame["seed"] = p, seed
        require(
            np.allclose(frame.groupby("race_id").p_raw.sum(), 1.0, atol=1e-12, rtol=0),
            "CONDITIONAL_RACE_MASS_CHANGED",
        )
        parts.append(frame)
        audit.append({**ref, "target_stage": stage, "native_target_replay": True})
    return E196.S.ensemble(parts, list(SEEDS)), audit


def _targets(prior, stage, pins):
    report_path = C.TRAIN / f"evaluation/{stage}/report.json"
    old = pins.read(report_path, "report_sha", old=True)
    require(
        old["status"] == "SCORED"
        and old["stage"] == stage
        and old["registration_sha"] == prior["registration_sha"],
        "PRIOR_REPORT_SCOPE_CHANGED",
    )
    values = {}
    for name in E196.NAMES:
        rel = f"evaluation/{stage}/{name}-ensemble.parquet"
        p = pins.bind(C.TRAIN / rel, old["ensembles"][rel], old=True)
        values[name] = E196.S.fields(pd.read_parquet(p))
    require(
        all(f[FIELDS].equals(values["FROZEN_112"][FIELDS]) for f in values.values()),
        "PRIOR_FIELDS_DIFFER",
    )
    return values


def parity(actual, expected):
    a, b = E196.S.fields(actual), E196.S.fields(expected)
    require(a[FIELDS].equals(b[FIELDS]), "NEGATIVE_CONTROL_FIELDS_DIFFER")
    error = float(np.max(np.abs(a.p_raw.to_numpy(float) - b.p_raw.to_numpy(float))))
    require(error <= 1e-12, "PRIOR_SMALL_NATIVE_PARITY_FAILED")
    return {
        "status": "PASS",
        "max_absolute_probability_difference": error,
        "source": "frozen196_FULL_SMALL_final_mean15",
    }


def read_only_precheck(root=BASE):
    """Metadata only; safe before training finishes, no matrices/model loads/fits."""
    pins = Pins()
    prior, old, registration, _ = _scope(root, pins, complete=False)
    for seed, item in enumerate(registration["reused"], 1):
        require(
            item["seed"] == seed and item["validation_max_absolute_error"] <= 1e-12,
            "REUSED_PREFIT_REPLAY_FAILED",
        )
        pins.read(
            item["manifest"]["path"],
            "manifest_sha",
            item["manifest"]["file_sha"],
            old=True,
        )
    pins.stable()
    return {
        "status": "PRECHECK_PASS",
        "registration_file_sha": pins.files[
            str(Path(root).absolute() / "registration.json")
        ],
        "planned_new_training_fits": 12,
        "evaluator_fits": 0,
        "native_model_loads": 0,
        "native_predictions": 0,
        "training_completion_required_for_evaluation": True,
        "legal_conditions": {"h2_2026": 6, "latest": 9},
        "input_files": pins.files,
    }


def evaluate(root=BASE):
    root = Path(root).absolute()
    pins = Pins()
    require(not (root / "report.json").exists(), "REPORT_ALREADY_EXISTS")
    scope = _scope(root, pins, complete=True)
    prior = scope[0]
    pins.bind(__file__)
    for p, h in prior["code_hashes"].items():
        pins.bind(p, h)
    rows = C.load_rows(prior)
    pins.bind(prior["dataset"]["path"], prior["dataset"]["file_sha"], old=True)
    dates = pd.to_datetime(rows.race_date)
    stages = {}
    native = []
    parities = {}
    for stage, snapshots in LEGAL.items():
        w = C.FOLDS[stage]
        target = rows.loc[dates.between(w["target_start"], w["target_end"])].copy()
        reference = _targets(prior, stage, pins)
        canonical = E196.S.fields(target.assign(p_raw=0.1))
        require(
            canonical[FIELDS].equals(reference["FROZEN_112"][FIELDS]),
            "CANONICAL_TARGET_FIELDS_OR_ODDS_DIFFER",
        )
        conditions = {}
        for snapshot in snapshots:
            small, audit = _small(snapshot, stage, target, root, scope, pins)
            native.extend(audit)
            final = E196.S.mix(reference["FROZEN_112"], small)
            if (snapshot, stage) in {("JUNE", "h2_2026"), ("NOV1", "latest")}:
                parities[f"{snapshot}/{stage}"] = parity(final, reference["FULL_SMALL"])
            require(
                mix_rate(reference["FROZEN_CLR"], final, 0.0).equals(
                    reference["FROZEN_CLR"]
                ),
                "ZERO_RATE_CONTROL_NOT_EXACT",
            )
            for rate in RATES:
                candidate = mix_rate(reference["FROZEN_CLR"], final, rate)
                q = E196.comparison(
                    candidate,
                    reference["FROZEN_CLR"],
                    reference["FROZEN_112"],
                    inferential=stage == "h2_2026",
                )
                conditions[f"{snapshot}_RATE{round(rate * 100)}"] = {
                    "snapshot": snapshot,
                    "small_training_cutoff": CUTOFFS[snapshot],
                    "small_rate_within_conditional_half": rate,
                    "old112_weight": 0.5,
                    "current_conditional_weight": 0.5 * (1.0 - rate),
                    "small_conditional_weight": 0.5 * rate,
                    "comparison": q,
                    "rate_is_training_data_fraction": False,
                    "period_deltas": period_deltas(
                        candidate, reference["FROZEN_CLR"], stage
                    ),
                    "ordered_keys_sha": C.keys_sha(candidate),
                    "probabilities_sha_float64_le": hashlib.sha256(
                        candidate.p_raw.to_numpy(dtype="<f8").tobytes()
                    ).hexdigest(),
                }
        stages[stage] = {
            "conditions": conditions,
            "condition_count": len(conditions),
            "control": E196.summarize(reference["FROZEN_CLR"]),
            "old112": E196.summarize(reference["FROZEN_112"]),
            "latest_quote_provisional": stage == "latest",
            "condition_intervals_are_descriptive": True,
            "period_unit": "month" if stage == "h2_2026" else "day",
        }
    require(
        len(native) == 75
        and len(stages["h2_2026"]["conditions"]) == 6
        and len(stages["latest"]["conditions"]) == 9,
        "EVALUATION_FAMILY_COUNT_CHANGED",
    )
    pins.stable()
    report = {
        "schema_version": "jrdb-clr-yearend198-report-v1",
        "status": "SCORED",
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "training_complete_file_sha": pins.files[str(root / "training-complete.json")],
        "training_registration_file_sha": pins.files[str(root / "registration.json")],
        "source196_registration_file_sha": PRIOR_FILE_SHA,
        "source196_operational_proof_file_sha": OP196_FILE_SHA,
        "seeds": list(SEEDS),
        "rates_within_conditional_block": list(RATES),
        "stages": stages,
        "native_parent_audit": native,
        "parity_checks": parities,
        "total_compared_conditions": 15,
        "new_fit_operations_by_evaluator": 0,
        "small_native_target_calls": 75,
        "fixed_control_native_target_calls_by_this_evaluator": 0,
        "fixed_control_replay_reused_from196": True,
        "old112_weight_always": 0.5,
        "post_blend_normalization": False,
        "historical_revised": True,
        "historical_point_in_time_proven": False,
        "unseen_holdout": False,
        "posthoc_followup": True,
        "prior_research_multiplicity_adjusted": False,
        "independent_confirmatory_improvement_claim": False,
        "automatic_adoption": False,
        "HTTP": 0,
        "database_connections": 0,
        "database_writes": 0,
        "physical_references": pins.files,
    }
    report["report_sha"] = identity_sha(report)
    ArtifactStore(root).write_json("report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--precheck", action="store_true")
    args = parser.parse_args()
    result = read_only_precheck(args.root) if args.precheck else evaluate(args.root)
    print(
        json.dumps(
            {
                "status": result["status"],
                "report_sha": result.get("report_sha"),
                "conditions": result.get("total_compared_conditions"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
