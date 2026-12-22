"""A distinct forward runtime contract referring to unchanged 179 training artifacts."""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from horseracing_training.jrdb_feature_cycle179.cli import (
    _code_hashes,
    _load_stage_report,
    _runtime,
)
from horseracing_training.jrdb_feature_cycle179.features import (
    GROUP_FEATURES,
    SCHEMA_SHA,
    _builder_sha,
)
from horseracing_training.jrdb_feature_cycle179.model import (
    BASELINE_CAT,
    BASELINE_FEATURES,
    load_model,
)
from horseracing_training.jrdb_feature_cycle179.records import (
    canonical_frame_sha,
    identity_sha,
)
from horseracing_training.jrdb_feature_cycle179.registration import load_registration
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from .common import ART, PREPARATION, ROOT, publish, read, require, sha
from .provision import PROFILE, readiness

GROUPS = ("T2", "M1")
RECIPE = "union-T2-M1"
MARKET = "training/src/horseracing_training/market_ev.py"
KEYS = ["race_id", "horse_id"]
DEFAULT_RUNTIME = PREPARATION / "runtime-v3/registration.json"


def source_semantics_equal(original, current):
    def without_persistence(source):
        tree = ast.parse(source)
        tree.body = [
            node
            for node in tree.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or node.name != "compute_and_persist"
        ]
        return ast.dump(tree, include_attributes=False)

    return without_persistence(original) == without_persistence(current)


def baseline_parity(production_rows, research_rows):
    columns = list(dict.fromkeys(KEYS + list(BASELINE_FEATURES)))
    require(
        set(columns).issubset(production_rows) and set(columns).issubset(research_rows),
        "BASELINE_COLUMNS_MISSING",
    )
    a, b = [
        x[columns].sort_values(KEYS, kind="stable").reset_index(drop=True)
        for x in (production_rows, research_rows)
    ]
    require(
        len(a) > 0 and not a.duplicated(KEYS).any() and a[KEYS].equals(b[KEYS]),
        "BASELINE_FIELD_DIFFERS",
    )
    require(a.isna().equals(b.isna()), "BASELINE_MISSING_MASK_DIFFERS")
    cats = [c for c in BASELINE_CAT if c in a]
    for col in cats:
        require(
            a[col].astype("string").equals(b[col].astype("string")),
            "BASELINE_CATEGORY_DIFFERS",
        )
    maximum = 0.0
    for col in set(BASELINE_FEATURES) - set(cats):
        left, right = [
            pd.to_numeric(x[col], errors="raise").to_numpy(float, na_value=np.nan)
            for x in (a, b)
        ]
        good = np.isfinite(left) & np.isfinite(right)
        require(
            not np.isinf(left).any() and not np.isinf(right).any(),
            "BASELINE_NUMERIC_NOT_FINITE",
        )
        require(
            np.array_equal(np.isfinite(left), np.isfinite(right)),
            "BASELINE_NUMERIC_DIFFERS",
        )
        diff = float(np.abs(left[good] - right[good]).max()) if good.any() else 0.0
        require(diff <= 1e-12, "BASELINE_NUMERIC_DIFFERS")
        maximum = max(maximum, diff)
    require(
        canonical_frame_sha(a) == canonical_frame_sha(b),
        "BASELINE_FRAME_IDENTITY_DIFFERS",
    )
    return {
        "rows": len(a),
        "input_sha": canonical_frame_sha(a),
        "production_rows_sha": canonical_frame_sha(a),
        "research_rows_sha": canonical_frame_sha(b),
        "numeric_max_abs_diff": maximum,
        "category_equal": True,
        "missing_mask_equal": True,
        "input_stage": "174_morning_77_before_market_replacement",
        "missing_rule": "unknown_is_na",
    }


def training_source(store, registration, relative, destination):
    expected = registration["code_hashes"][relative]
    current = ROOT / relative
    if sha(current) == expected:
        raw = current.read_bytes()
    else:
        require(relative == MARKET, "UNREVIEWED_TRAINING_SOURCE_DRIFT")
        raw = subprocess.check_output(["git", "show", "HEAD:" + relative], cwd=ROOT)
        import hashlib

        require(
            hashlib.sha256(raw).hexdigest() == expected, "REGISTERED_SOURCE_UNAVAILABLE"
        )
        require(
            source_semantics_equal(raw.decode(), current.read_text()),
            "LIVE_BASELINE_SEMANTICS_CHANGED",
        )
    path = destination / relative
    store.write_bytes(path, raw)
    require(sha(path) == expected, "SNAPSHOT_SOURCE_CHANGED")
    return path


def prepare_runtime(*, year=2026, output=DEFAULT_RUNTIME):
    require(year == 2026, "NO_REGISTERED_MODEL_FOR_YEAR")
    store = ArtifactStore(ART, owner_root=ROOT)
    training_path = ART / "operations/registration.json"
    reg = load_registration(store, training_path)
    require(reg["runtime"] == _runtime(), "TRAINING_RUNTIME_CHANGED")
    union = _load_stage_report(store, reg, "union")
    require(
        union["shadow_selection"].get("kind") == "union"
        and RECIPE in union["comparisons"],
        "REGISTERED_SELECTION_CHANGED",
    )
    terminal = ART / f"batches/{reg['batch_id']}/execution/cycle-complete.json"
    require(
        read(terminal)["status"] == "HISTORICAL_CYCLE_COMPLETE",
        "TRAINING_CYCLE_INCOMPLETE",
    )
    anchor_path = PREPARATION / "index-evidence/approval-anchor.json"
    anchor = read(anchor_path)
    review_path = Path(anchor["review_path"])
    require(sha(review_path) == anchor["trusted_review_sha"], "TRUSTED_REVIEW_CHANGED")
    review = read(review_path)
    require(
        review["status"] == "APPROVED" and review["independent"] is True,
        "INDEX_REVIEW_REQUIRED",
    )
    require(
        review["component_audit_sha"] == sha(anchor["component_path"])
        and review["revision_audit_sha"] == sha(anchor["revision_path"]),
        "INDEX_AUDITS_CHANGED",
    )
    prepared_role = readiness()
    require(prepared_role["status"] == "READY", "OBSERVER_NOT_READY")
    output = store.path(output)
    snapshot_root = output.parent / "training-source"
    snapshots = {
        name: str(training_source(store, reg, name, snapshot_root))
        for name in reg["code_hashes"]
    }
    model_paths = {}
    dirs = {"B179": [], RECIPE: []}
    batch = ART / "batches" / reg["batch_id"] / "fits"
    for recipe, groups in [("B179", []), (RECIPE, list(GROUPS))]:
        for seed in range(1, 16):
            receipt_path = batch / f"completed/{recipe}/year={year}/seed={seed}.json"
            receipt = read(receipt_path)
            require(
                receipt["job"]
                == {"recipe": recipe, "year": year, "seed": seed, "groups": groups},
                "SAVED_JOB_CHANGED",
            )
            require(
                receipt["job_identity"]
                == identity_sha({"job": receipt["job"], "outer": reg}),
                "SAVED_JOB_IDENTITY_CHANGED",
            )
            for item in receipt["artifacts"]:
                require(
                    sha(batch / item["path"]) == item["sha256"],
                    "MODEL_ARTIFACT_CHANGED",
                )
            directory = batch / receipt["output"]
            loaded = load_model(directory, year=year)
            require(
                loaded.manifest["identity"] == reg, "SAVED_TRAINING_IDENTITY_CHANGED"
            )
            dirs[recipe].append(str(directory))
            for path in (
                receipt_path,
                directory / "manifest.json",
                directory / "model.txt",
            ):
                model_paths[str(path)] = sha(path)
    v5 = ROOT / "artifacts/market_ev/mev-ens15-jrdb-v5"
    v5spec, members = (
        read(v5 / "ensemble.spec.json"),
        read(v5 / f"ensemble_{year}.json"),
    )
    require(
        v5spec["version"] == members["version"] == "mev-ens15-jrdb-v5"
        and members["year"] == year
        and [x["seed"] for x in members["members"]] == list(range(1, 16)),
        "V5_EXACT_YEAR_OR_SEEDS_CHANGED",
    )
    for path in (v5 / "ensemble.spec.json", v5 / f"ensemble_{year}.json"):
        model_paths[str(path)] = sha(path)
    for member in members["members"]:
        original_path = v5 / member["path"]
        require(
            not any(p.is_symlink() for p in (original_path, *original_path.parents)),
            "V5_MEMBER_SYMLINK_REFUSED",
        )
        path = original_path.resolve()
        require(
            path.is_relative_to(v5) and sha(path) == member["sha256"],
            "V5_MEMBER_CHANGED",
        )
        model_paths[str(path)] = member["sha256"]
    current_sources = {
        str(ROOT / path): sha(ROOT / path) for path in _code_hashes(ROOT)
    }
    for glob in [
        "scripts/jrdb179_forward/*.py",
        "live/src/horseracing_live/jrdb_shadow_*179.py",
        "db/src/horseracing_db/models/*.py",
        "scrape/src/horseracing_scrape/jrdb/layout/*.py",
    ]:
        for path in ROOT.glob(glob):
            current_sources[str(path)] = sha(path)
    for relative in [
        "live/src/horseracing_live/near_post.py",
        "training/src/horseracing_training/jrdb_native179.py",
        "scripts/jrdb179_adopt.py",
        "ops/src/horseracing_ops/runner.py",
        "training/src/horseracing_training/jrdb_production179.py",
        "eval/src/horseracing_eval/jrdb_adoption179.py",
        "api/src/horseracing_api/jrdb_adoption179.py",
        "api/src/horseracing_api/routers/market_ev.py",
        "api/src/horseracing_api/schemas.py",
        "api/src/horseracing_api/market_ev.py",
        "eval/src/horseracing_eval/attention_rules.py",
        "live/src/horseracing_live/cli.py",
        "live/src/horseracing_live/chaos_politeness.py",
        "scripts/near_post_ops.sh",
        "scrape/src/horseracing_scrape/jra/alias.py",
        "scrape/src/horseracing_scrape/jra/identity.py",
        "scrape/src/horseracing_scrape/jrdb/decode.py",
        "scrape/src/horseracing_scrape/jrdb/ids.py",
        "scrape/src/horseracing_scrape/jrdb/models.py",
        "scrape/src/horseracing_scrape/jrdb/profile.py",
        "scrape/src/horseracing_scrape/jrdb/policy.py",
        "scrape/src/horseracing_scrape/jrdb/blackout.py",
        "scrape/src/horseracing_scrape/jrdb/errors.py",
        "scrape/src/horseracing_scrape/netkeiba_policy.py",
        "scrape/src/horseracing_scrape/politeness.py",
        "db/src/horseracing_db/session.py",
        "db/src/horseracing_db/base.py",
        "db/src/horseracing_db/enums.py",
        "config/source-operations.json",
    ]:
        current_sources[str(ROOT / relative)] = sha(ROOT / relative)
    evidence = {
        str(path): sha(path)
        for path in [
            training_path,
            terminal,
            anchor_path,
            review_path,
            Path(anchor["component_path"]),
            Path(anchor["revision_path"]),
        ]
    }
    groups = tuple(GROUPS)
    body = {
        "kind": "JRDB179_FORWARD_RUNTIME_V1",
        "status": "PREPARED_WAITING_ORIGINAL_INPUT",
        "prepared_at": dt.datetime.now(dt.UTC),
        "training_registration_sha": reg["registration_sha"],
        "training_registration_path": str(training_path),
        "training_sources": reg["code_hashes"],
        "training_source_snapshots": snapshots,
        "forward_sources": current_sources,
        "evidence_files": evidence,
        "model_files": model_paths,
        "model_dirs": dirs,
        "year": year,
        "recipe": RECIPE,
        "groups": list(groups),
        "seeds": list(range(1, 16)),
        "v5_dir": str(v5),
        "v5_version": "mev-ens15-jrdb-v5",
        "runtime": _runtime(),
        "baseline_feature_contract_sha": read(reg["dataset_path"])[
            "baseline_feature_contract_sha"
        ],
        "index_proof_anchor": anchor,
        "observer_profile_path": str(PROFILE),
        "schema_sha": identity_sha(
            {
                "base_schema": SCHEMA_SHA,
                "groups": groups,
                "feature_order": tuple(
                    c for group in groups for c in GROUP_FEATURES[group]
                ),
            }
        ),
        "builder_sha": _builder_sha(),
        "used_market_functions_identical_to_training": True,
        "baseline_parity_scope": "SAME_FROZEN_174_INPUT_TO_BOTH_ARMS",
        "original_training_baseline_generation_sql_proven": False,
        "unused_persistence_function_not_executed": True,
        "native_forward_inference_contract": {
            "from": "2026-11-09",
            "through": "2026-12-31",
            "exact_year": 2026,
            "historical_research_upper_cutoff_unchanged": "2026-11-08",
            "past_training_only": True,
            "new_fits": 0,
        },
        "new_fits": 0,
        "may_start_horizon": False,
        "horizon_dates": [],
        "formal_display_eligibility": False,
    }
    body["operational_registration_sha"] = identity_sha(body)
    publish(output, body)
    return body


def verify_runtime(path=DEFAULT_RUNTIME):
    reg = read(path)
    require(
        reg["operational_registration_sha"]
        == identity_sha(
            {k: v for k, v in reg.items() if k != "operational_registration_sha"}
        ),
        "FORWARD_REGISTRATION_CHANGED",
    )
    require(
        reg["runtime"] == _runtime() and reg["formal_display_eligibility"] is False,
        "FORWARD_RUNTIME_OR_ELIGIBILITY_CHANGED",
    )
    for mapping in ("forward_sources", "evidence_files", "model_files"):
        for name, expected in reg[mapping].items():
            require(sha(name) == expected, "PINNED_FORWARD_SOURCE_OR_MODEL_CHANGED")
    for name, path in reg["training_source_snapshots"].items():
        require(
            sha(path) == reg["training_sources"][name],
            "TRAINING_SOURCE_SNAPSHOT_CHANGED",
        )
    require(
        sha(reg["index_proof_anchor"]["review_path"])
        == reg["index_proof_anchor"]["trusted_review_sha"],
        "INDEX_REVIEW_CHANGED",
    )
    return reg


def frozen_market(reg):
    path = Path(reg["training_source_snapshots"][MARKET])
    require(
        sha(path) == reg["training_sources"][MARKET], "FROZEN_MARKET_SOURCE_CHANGED"
    )
    name = (
        "horseracing_training._jrdb179_forward_"
        + reg["operational_registration_sha"][:12]
    )
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_predictors(reg):
    from horseracing_training.jrdb_native179 import NativeEnsemble179

    market = frozen_market(reg)
    v5 = market.EnsembleMarketEvModel.load(reg["v5_dir"], reg["v5_version"])
    members, _ = v5.load_members(Path(reg["v5_dir"]) / f"ensemble_{reg['year']}.json")
    native_options = {
        "year": reg["year"],
        "training_registration_sha": reg["training_registration_sha"],
        "expected_files": reg["model_files"],
    }
    b179 = NativeEnsemble179(reg["model_dirs"]["B179"], recipe="B179", **native_options)
    union = NativeEnsemble179(
        reg["model_dirs"][RECIPE], recipe=RECIPE, **native_options
    )
    return {
        "v5": lambda rows: np.mean(
            [x.predict(v5.design_matrix(rows), num_threads=1) for x in members], axis=0
        ),
        "b179": b179.predict,
        "candidate": union.predict,
    }
