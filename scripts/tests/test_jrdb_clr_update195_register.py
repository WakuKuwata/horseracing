"""Routing and preservation tests: no fitting, models or services."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scripts.jrdb_clr_update195 import register as G


def reuse_fixture():
    def parents(family, cutoff, count):
        return [{"seed": s, "family": family, "training_cutoff": cutoff} for s in range(1, count+1)]
    a, b = parents("182_2025", "2024-12-31", 3), parents("190_2025", "2024-12-31", 3)
    c, d = parents("182_2026", "2025-12-31", 15), parents("190_2026", "2025-12-31", 15)
    e, f = parents("193_broad", "2026-06-30", 3), parents("193_latest", "2026-11-01", 15)
    return {"distinct_parents": 54, "descriptor_map": {str(i): p for i, p in enumerate(a+b+c+d+e+f)},
            "saved_parents": {"h1_2025": {"112": a, "business_clr": b, "standard_clr": b},
                              "h1_2026": {"112": c[:3], "business_clr": d[:3], "standard_clr": d[:3]},
                              "h2_2026": {"112": c[:3], "business_clr": d[:3], "standard_clr": e},
                              "latest": {"112": c, "business_clr": d, "standard_clr": f}}}


def test_supplemental15_reuses_only_registered_parents_and_preserves_input():
    proof = reuse_fixture()
    original = copy.deepcopy(proof)
    result = G.routed_parents(proof)
    assert proof == original
    assert result["h2_2026"]["112"] == proof["saved_parents"]["latest"]["112"]
    assert len(result["h2_2026"]["business_clr"]) == 15
    assert len(result["h2_2026"]["standard_clr"]) == 3


@pytest.mark.parametrize("mode", ["future", "invented", "wrong_prefix"])
def test_routing_refuses_future_unregistered_or_mismatched_parents(mode):
    proof = reuse_fixture()
    if mode == "future":
        proof["saved_parents"]["latest"]["112"][4]["training_cutoff"] = "2026-11-01"
    elif mode == "invented":
        proof["saved_parents"]["latest"]["business_clr"][-1] = {"seed": 15, "family": "new", "training_cutoff": "2025-12-31"}
    else:
        proof["saved_parents"]["h2_2026"]["112"] = [{"seed": 1}, {"seed": 2}, {"seed": 3}]
    with pytest.raises(ValueError):
        G.routed_parents(proof)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sealed_write(path, value, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {**value, field: identity_sha(value)}
    path.write_text(json.dumps(document, ensure_ascii=False) + "\n")
    return document


@pytest.fixture
def migration(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ROOT", tmp_path)
    base = tmp_path / "artifacts/jrdb-clr-update195"
    base.mkdir(parents=True)
    monkeypatch.setattr(G, "BASE", base)
    monkeypatch.setattr(G, "ArtifactStore", lambda p: ArtifactStore(p, owner_root=tmp_path))
    paths = [tmp_path / p for p in ("live/src/horseracing_live/source_exclusive180.py", "config/source-exclusive-model180.json", "config/jrdb-morning184.json")]
    protected, changes, snapshots = {}, {}, {}
    for i, p in enumerate(paths):
        p.parent.mkdir(parents=True, exist_ok=True)
        before, after = base/f"backup{i}", base/f"staged{i}"
        before.write_text(f"before{i}")
        after.write_text(f"after{i}")
        p.write_bytes(after.read_bytes())
        protected[str(p)] = sha(before)
        changes[str(p)] = {"before": {"path": str(before), "file_sha": sha(before)}, "after": {"path": str(after), "file_sha": sha(after)}}
        snapshots[str(p)] = {"snapshot_path": str(before), "snapshot_sha": sha(before)}
    untouched = base / "old-model.txt"
    untouched.write_text("frozen-model")
    protected[str(untouched)] = sha(untouched)
    oldpath = base / "before-research.json"
    old = sealed_write(oldpath, {"protected_files": protected, "count": 4, "historical_runtime_snapshots": snapshots}, "guard_sha")
    source = base / "registered-source.parquet"
    source.write_text("registered-old-input")
    supplement = base / "before-research-additional-inputs.json"
    sealed_write(supplement, {"parent_guard_file_sha": sha(oldpath), "parent_guard_sha": old["guard_sha"], "additional_files": {str(source): sha(source)}}, "supplement_sha")
    monkeypatch.setattr(G, "SOURCE_SUPPLEMENT_SHA", sha(supplement))
    planpath = base / "plan.json"
    plan = {"before_guard_file_sha": sha(oldpath), "existing_paths": changes}
    sealed_write(planpath, plan, "plan_sha")
    return base, planpath, plan, untouched, old


def test_new_guard_retains_old_snapshots_and_resolves_exact_three_changes(migration):
    base, planpath, plan, untouched, old = migration
    path = G.before_training_guard(planpath, [])
    result = G.R.sealed(G.R.read(path), "guard_sha")
    assert result["original_guard_sha"] == old["guard_sha"]
    assert set(result["authorized_mutations"]) == set(plan["existing_paths"])
    assert result["protected_files"][str(untouched)] == sha(untouched)
    assert all(G.R.file_sha(p) == h for p, h in result["protected_files"].items())
    assert path == base / "before-training.json"


@pytest.mark.parametrize("mode", ["fourth_path", "old_model", "partial_install"])
def test_training_guard_refuses_extra_or_partial_mutation(migration, mode):
    _, planpath, plan, untouched, _ = migration
    if mode == "fourth_path":
        plan["existing_paths"][str(untouched)] = next(iter(plan["existing_paths"].values()))
        sealed_write(planpath, plan, "plan_sha")
    elif mode == "old_model":
        untouched.write_text("changed-model")
    else:
        p, change = next(iter(plan["existing_paths"].items()))
        Path(p).write_bytes(Path(change["before"]["path"]).read_bytes())
    with pytest.raises(ValueError):
        G.before_training_guard(planpath, [])


def test_source_supplement_cannot_replace_old_model_protection(migration, monkeypatch):
    base, planpath, _, untouched, old = migration
    supplement = base / "before-research-additional-inputs.json"
    sealed_write(supplement, {"parent_guard_file_sha": sha(base / "before-research.json"),
                              "parent_guard_sha": old["guard_sha"],
                              "additional_files": {str(untouched): sha(untouched)}}, "supplement_sha")
    monkeypatch.setattr(G, "SOURCE_SUPPLEMENT_SHA", sha(supplement))
    with pytest.raises(ValueError, match="SOURCE_EDGE"):
        G.before_training_guard(planpath, [])
