"""195 selection-before-H2 and budget/production refusal tests, no actual fits."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from scripts.jrdb_clr_update195 import runner as R


def seal(value, key):
    return {**value, key: R.identity_sha(value)}


@pytest.fixture
def cycle_fixture(tmp_path, monkeypatch):
    import scripts.jrdb_clr_update195 as package

    E = types.ModuleType("scripts.jrdb_clr_update195.evaluate")
    monkeypatch.setitem(sys.modules, E.__name__, E)
    monkeypatch.setattr(package, "evaluate", E, raising=False)
    spec = importlib.util.spec_from_file_location(
        "scripts.jrdb_clr_update195._cycle_test_instance",
        Path(R.__file__).with_name("cycle.py"),
    )
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    manifest = tmp_path / "data.json"
    manifest.write_text("{}")
    reg = {
        "registration_sha": "reg",
        "dataset_manifest_path": str(manifest),
        "dataset_manifest_file_sha": R.file_sha(manifest),
        "artifact_root": str(tmp_path / "training"),
    }
    review = tmp_path / "review.json"
    review.write_text(
        json.dumps(
            seal(
                {
                    "status": "PASS",
                    "registration_sha": "reg",
                    "dataset_manifest_file_sha": reg["dataset_manifest_file_sha"],
                },
                "review_sha",
            )
        )
    )
    monkeypatch.setattr(R, "validate_registration", lambda _: reg)
    monkeypatch.setattr(C, "production_unchanged", lambda _: True)
    monkeypatch.setattr(C, "protected_research_unchanged", lambda _: True)
    state = {"selected": "FULL_STD", "frozen": False}
    events = []

    def train(path, stage):
        events.append(("train", stage, state["frozen"]))
        if stage != "early":
            assert state["frozen"]
        jobs = (
            18
            if stage == "early"
            else 9
            if stage == "h2"
            else 0
            if state["selected"] == "FULL_STD"
            else 15
        )
        return {"stage_sha": stage, "jobs": jobs, "budget": {}}

    def score(path, stage):
        events.append(("score", stage, state["frozen"]))
        return {
            "report_sha": stage,
            "overall_conclusion": {"status": "POINT_OR_RESEARCH_ONLY"},
        }

    def select(path):
        assert events[-1][:2] == ("score", "early")
        events.append(("select", "early", state["frozen"]))
        state["frozen"] = True

    def selected(reg):
        assert state["frozen"]
        return {"selected_config": state["selected"], "selection_sha": "fixedselection"}

    monkeypatch.setattr(R, "run_stage", train)
    monkeypatch.setattr(R, "load_selection", selected)
    E.evaluate_stage = score
    E.select_config = select

    def budget(*a):
        latest = 0 if state["selected"] == "FULL_STD" else 15
        n = 27 + latest
        return {
            "actual_starts": n,
            "actual_outer_starts": n,
            "actual_inner_starts": 0,
            "historical_starts": 27,
            "latest_starts": latest,
            "charged_starts": n + 6,
            "charged_worker_seconds": 5000.0,
            "failed_starts": 0,
        }

    monkeypatch.setattr(R, "budget", budget)
    return C, reg, review, state, events, budget


@pytest.mark.parametrize("selected", ["FULL_STD", "Y7_STD", "FULL_SMALL", "Y7_SMALL"])
def test_freeze_once_before_H2_and_only_selected_latest_budget(cycle_fixture, selected):
    C, reg, review, state, events, _ = cycle_fixture
    state["selected"] = selected
    result = C.run(Path("unused"), review)
    assert [e[:2] for e in events] == [
        ("train", "early"),
        ("score", "early"),
        ("select", "early"),
        ("train", "h2"),
        ("score", "h2"),
        ("train", "latest"),
        ("score", "latest"),
    ]
    assert sum(e[0] == "select" for e in events) == 1
    assert result["budget"]["actual_starts"] == (27 if selected == "FULL_STD" else 42)
    assert result["budget"]["charged_starts"] == (33 if selected == "FULL_STD" else 48)
    assert result["phases"]["latest"]["jobs"] == (0 if selected == "FULL_STD" else 15)
    assert (
        result["selected_config"] == selected and result["automatic_adoption"] is False
    )


def test_invalid_prefit_never_allocates_controller_or_fit(cycle_fixture):
    C, reg, review, _, events, _ = cycle_fixture
    v = json.loads(review.read_text())
    v["registration_sha"] = "different"
    v.pop("review_sha")
    review.write_text(json.dumps(seal(v, "review_sha")))
    with pytest.raises(R.ProbeRefused, match="INDEPENDENT_PREFIT_REVIEW_REQUIRED"):
        C.run(Path("unused"), review)
    assert events == [] and not (Path(reg["artifact_root"]) / "cycle-launches").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("actual_starts", 43),
        ("historical_starts", 28),
        ("latest_starts", 16),
        ("actual_inner_starts", 1),
        ("charged_starts", 49),
        ("charged_worker_seconds", 18001),
        ("failed_starts", 1),
    ],
)
def test_wrong_count_budget_or_failure_refuses_completion(
    cycle_fixture, monkeypatch, field, value
):
    C, reg, review, state, _, budget = cycle_fixture
    state["selected"] = "Y7_STD"
    good = budget()
    monkeypatch.setattr(R, "budget", lambda *a: {**good, field: value})
    with pytest.raises(R.ProbeRefused, match="CYCLE_BUDGET_INVALID"):
        C.run(Path("unused"), review)
    root = Path(reg["artifact_root"])
    assert not (root / "cycle-complete.json").exists()
    failure = json.loads((root / "cycle-failures/000001.json").read_text())
    assert failure["automatic_retry"] is False


def test_production_drift_after_work_preserves_failure_without_completion(
    cycle_fixture, monkeypatch
):
    C, reg, review, _, _, _ = cycle_fixture
    states = iter([True, False])
    monkeypatch.setattr(C, "production_unchanged", lambda _: next(states))
    with pytest.raises(R.ProbeRefused, match="PRODUCTION_SNAPSHOT_CHANGED"):
        C.run(Path("unused"), review)
    assert not (Path(reg["artifact_root"]) / "cycle-complete.json").exists()


def test_changed_before_guard_refuses_before_any_stage(cycle_fixture, monkeypatch):
    C, reg, review, _, events, _ = cycle_fixture
    monkeypatch.setattr(C, "protected_research_unchanged", lambda _: False)
    with pytest.raises(R.ProbeRefused, match="PROTECTED_RESEARCH_CHANGED"):
        C.run(Path("unused"), review)
    assert events == [] and not (Path(reg["artifact_root"]) / "cycle-launches").exists()
