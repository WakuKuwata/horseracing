"""197: seal inputs, code, recipe and the selection rule of one cycle before any fit of that cycle.

    live/.venv/bin/python -m scripts.jrdb_loop_probe197.register --cycle 1 --arms S,K,B,DL,NOSIRE

Each arm is sealed with its columns, feature files and builder code. An arm carried into a later
cycle must be identical to its first sealed definition; the core fit/evaluation code must not change
between the seal and the evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from horseracing_training.jrdb_feature_cycle179.model import FIXED_PARAMS

from . import common as C
from . import fit_binary as FB
from . import groups as G
from .evaluate import STAGES
from .fit import ROUNDS, arm_groups, schema

# cycle 3 exception contract: a binary harness and a blend evaluator next to the unchanged core
EXTRA_CORE = {
    3: ["scripts/jrdb_loop_probe197/fit_binary.py", "scripts/jrdb_loop_probe197/evaluate3.py"],
    4: ["scripts/jrdb_loop_probe197/evaluate4.py"],
}
REUSED = {3: ["S+K"], 4: ["S+K"]}  # conditional parents fitted in an earlier cycle and reused
RULES = {
    4: {
        "candidate": "0.5*saved native112 + 0.5*conditional S+K+SR",
        "proceed": "only if screen-eligible vs CLR control AND (S+K+SR)-(S+K) pooled < -1e-12 AND negative in >=2 of 3 years",
        "no_switch": "no fallback after a failed gate; this is the last cycle",
        "verdict_vs_control": "same as cycles 1-3",
        "increment": "confirmed only if (S+K+SR)-(S+K) day-paired 99% upper<0 in confirm pooled AND final, with the raw gate vs S+K",
        "exploratory": "all periods previously read; ordinary 99%; needs prospective confirmation",
    },
    3: {
        "blends": {
            "D1": "0.5*BIN_S+K + 0.5*conditional S+K",
            "D2": "0.5*BIN_S+K + 0.5*saved CLR146 parent (diagnostic)",
            "S+KX": "0.5*saved native112 + 0.5*conditional S+KX (diagnostic: dependence on the added odds ratio)",
        },
        "proceed": "only D1, only if screen-eligible vs CLR control AND D1-S+K pooled < -1e-12 AND negative in >=2 of 3 years",
        "no_switch": "no fallback to D2 / S+KX / runner-up after a failed gate",
        "verdict_vs_control": "same as cycles 1-2 (confirm pooled and final 99% upper<0, raw quality vs CLR control and saved native112)",
        "increment": "confirmed only if D1-S+K day-paired 99% upper<0 in confirm pooled AND final, and D1 passes the raw gate vs S+K",
        "raw_reference_112": "saved native112 stays the reference even though the candidate replaces the binary half",
        "exploratory": "all periods previously read; ordinary 99%; needs prospective confirmation",
    }
}


def is_binary(arm):
    return arm.startswith(FB.PREFIX)


def groups_of(arm):
    return FB.groups_of(arm) if is_binary(arm) else arm_groups(arm)

CORE = [
    "scripts/jrdb_loop_probe197/common.py",
    "scripts/jrdb_loop_probe197/fit.py",
    "scripts/jrdb_loop_probe197/evaluate.py",
    # imported, unchanged dependencies
    "scripts/jrdb_clr_probe192/runner.py",
    "scripts/jrdb_clr_probe192/features.py",
    "scripts/jrdb_clr_probe192/evaluate.py",
    "scripts/jrdb_race_probe190/objective.py",
    "scripts/jrdb_feature_probe181/evaluate.py",
    "scripts/jrdb_feature_probe182/evaluate.py",
    "scripts/jrdb_feature_probe185/evaluate.py",
    "training/src/horseracing_training/jrdb_feature_cycle179/model.py",
    "training/src/horseracing_training/source_exclusive180/runner.py",
]
RULE = {
    "candidate": "per seed 0.5*saved native112 + 0.5*new conditional parent, then seed mean; no renormalisation",
    "control": "saved 192 CONTROL_CLR (0.5*native112 + 0.5*CLR146), same years/seeds/fields",
    "screen": "pooled dNLL<0 and >=2 of 3 years negative and raw quality vs CLR and native112 in every year and pooled",
    "tie": "smallest pooled dNLL; within 1e-12 prefer S, K, B, then unions",
    "confirm_final": "improvement = 99% day-paired CI upper<0 in confirm pooled AND final, with raw quality; "
    "non-inferior = upper<+0.002 in both; ordinary 99%, not corrected for the search",
    "limits": {"cycles": 4, "parent_arms": 12, "fit_starts": 150, "max_fit_seconds": 600},
    "research_only": True,
}


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arm_snapshot(arm):
    numeric, categorical = FB.schema(arm) if is_binary(arm) else schema(arm)
    files, builders = {}, {}
    for group in groups_of(arm):
        spec = G.GROUPS[group]
        if spec["file"]:
            files[spec["file"]] = sha(C.ART / "features" / spec["file"])
        if spec.get("builder"):
            builders[spec["builder"]] = sha(C.ROOT / "scripts/jrdb_loop_probe197" / spec["builder"])
    out = {"numeric": numeric, "categorical": categorical, "files": files, "builders": builders}
    if is_binary(arm):
        out["objective"] = "binary (C112 recipe, native sigmoid probability)"
    return out


def reused_predictions(arms):
    files = [f for arm in arms for f in sorted((C.ART / f"fits/{arm}").glob("year=*/seed=*/predictions.parquet"))]
    return {str(f.relative_to(C.ART)): sha(f) for f in files}


def snapshot(arms, cycle=None):
    value = {
        "arms": {arm: arm_snapshot(arm) for arm in arms},
        "base_rows": sha(C.BASE_ROWS),
        "core": {path: sha(C.ROOT / path) for path in CORE},
        "recipe": {"params": dict(FIXED_PARAMS), "objective": "cond_logit190", "rounds": ROUNDS},
        "stages": STAGES,
        "rule": RULE,
    }
    if cycle in EXTRA_CORE:
        value["extra_core"] = {path: sha(C.ROOT / path) for path in EXTRA_CORE[cycle]}
        value["cycle_rule"] = RULES[cycle]
        value["reused_predictions"] = reused_predictions(REUSED[cycle])
    return value


def path(cycle):
    return C.ART / f"manifests/cycle{cycle}.json"


def parent_files():
    """Saved native112 and CONTROL_CLR predictions of every stage (inputs of every comparison)."""
    files = []
    for spec in STAGES.values():
        for year in spec["years"]:
            for seed in range(1, spec["seeds"] + 1):
                done = C.ROOT / f"artifacts/jrdb-feature-probe182/training/completed/C112/year={year}/seed={seed}.json"
                output = json.loads(done.read_text())["output"]
                files.append(C.ROOT / "artifacts/jrdb-feature-probe182/training" / output / "predictions.parquet")
                files.append(
                    C.ROOT / f"artifacts/jrdb-clr-probe192/training/virtual/CONTROL_CLR/year={year}/seed={seed}/predictions.parquet"
                )
    return {str(f.relative_to(C.ROOT)): sha(f) for f in files}


def verify_parents():
    target = C.ART / "manifests/parents.json"
    now = parent_files()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(now, indent=1))
    C.require(json.loads(target.read_text()) == now, "SAVED_PARENT_PREDICTIONS_CHANGED")


def verify_fit_order(arms):
    """A prediction older than one of its (sealed, unchanged) feature files was fitted on other inputs."""
    for arm in arms:
        inputs = [C.ART / "features" / G.GROUPS[g]["file"] for g in groups_of(arm) if G.GROUPS[g]["file"]]
        newest = max((f.stat().st_mtime for f in inputs), default=0.0)
        for prediction in (C.ART / f"fits/{arm}").glob("year=*/seed=*/predictions.parquet"):
            C.require(prediction.stat().st_mtime >= newest, f"FIT_OLDER_THAN_FEATURES:{arm}")


def _plain(value):
    return json.loads(json.dumps(value))


def verify(cycle, arms):
    """Refuse evaluation when inputs, code or columns differ from what was sealed before fitting."""
    sealed = json.loads(path(cycle).read_text())
    C.require(set(arms) <= set(sealed["arms"]), "ARM_NOT_SEALED")
    now = _plain(snapshot(arms, cycle))
    for arm in arms:
        C.require(now["arms"][arm] == sealed["arms"][arm], f"SEALED_ARM_CHANGED:{arm}")
    for key in ("base_rows", "core", "recipe", "stages", "rule", "extra_core", "cycle_rule", "reused_predictions"):
        C.require(now.get(key) == sealed.get(key), f"SEALED_{key.upper()}_CHANGED")
    verify_parents()
    verify_fit_order(arms)
    return sealed["manifest_sha"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--arms", required=True)
    args = parser.parse_args(argv)
    target = path(args.cycle)
    C.require(not target.exists(), "CYCLE_ALREADY_SEALED")
    value = _plain(snapshot(args.arms.split(","), args.cycle))
    for earlier in sorted(C.ART.glob("manifests/cycle*.json")):
        old = json.loads(earlier.read_text())
        for arm, definition in old["arms"].items():
            if arm in value["arms"]:
                C.require(value["arms"][arm] == definition, f"CARRIED_ARM_CHANGED:{arm}")
        for key in ("base_rows", "core", "recipe", "stages", "rule"):
            C.require(value[key] == old[key], f"EARLIER_{key.upper()}_CHANGED")
    value["cycle"] = args.cycle
    value["manifest_sha"] = hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    print(value["manifest_sha"])


if __name__ == "__main__":
    main()
