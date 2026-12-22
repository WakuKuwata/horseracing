"""Pre-fit allocation and immutable transform registration; no training."""

import json
from pathlib import Path

import pytest

from scripts.jrdb_text_probe189 import cycle, register, runner


def test_exact_six_transform_years_required():
    with pytest.raises(runner.ProbeRefused, match="ALL_SIX"):
        register.transform_references("unused", {"2021": "unused"})


def test_transform_year_or_method_mismatch_refused(tmp_path, monkeypatch):
    paths = {}
    for year in range(2021, 2027):
        path = tmp_path / f"{year}.json"
        content = {"year": year, "methods": ["H32", "T32"], "manifest_sha": "placeholder"}
        content["manifest_sha"] = runner.identity_sha({k: v for k, v in content.items() if k != "manifest_sha"})
        path.write_text(json.dumps(content))
        paths[str(year)] = str(path)
    monkeypatch.setattr(register.transforms, "load_year", lambda *a, **k: pytest.fail("not reached"))
    with pytest.raises(runner.ProbeRefused, match="YEAR_METHODS"):
        register.transform_references("unused", paths)


def test_only_fixed_five_screen_arms_and_two_later_arms():
    screen = runner.stage_jobs({}, "screen")
    confirm = runner.stage_jobs({}, "confirm", ["META", "H32"])
    final = runner.stage_jobs({}, "final", ["META", "H32"])
    assert len(screen) == 45 and len(confirm) == 12 and len(final) == 30
    assert len(screen + confirm + final) == 87
    assert 87 + runner.SMOKE_RESERVED_STARTS == runner.LIMITS["max_starts"] == 93
    with pytest.raises(runner.ProbeRefused, match="SELECTED_ARM"):
        runner.stage_jobs({}, "confirm", ["H32"])


def test_cycle_no_selection_stops_after_screen(tmp_path, monkeypatch):
    reg = {"registration_sha": "registered", "dataset_manifest_file_sha": "dataset",
           "dataset_manifest_path": "input", "artifact_root": str(tmp_path)}
    review = {"status": "PASS", "registration_sha": "registered",
              "dataset_manifest_file_sha": "dataset"}
    calls = []
    monkeypatch.setattr(runner, "validate_registration", lambda _: reg)
    monkeypatch.setattr(runner, "read", lambda _: review)
    monkeypatch.setattr(runner, "sealed", lambda value, _: value)
    monkeypatch.setattr(runner, "file_sha", lambda _: "dataset")
    accounting = {"actual_starts": 45, "charged_starts": 51,
                  "charged_worker_seconds": 100, "failed_starts": 0}
    monkeypatch.setattr(runner, "budget", lambda *_: accounting)

    def train(_reg, stage, **kwargs):
        calls.append(stage)
        return {"stage_sha": "stage", "jobs": 45, "budget": accounting}

    monkeypatch.setattr(runner, "run_stage", train)
    monkeypatch.setattr(cycle.evaluate, "evaluate_stage", lambda *_: {"report_sha": "report"})
    monkeypatch.setattr(cycle.evaluate, "select_screen", lambda *_: {
        "status": "NO_SELECTION", "selected_arm": None
    })
    monkeypatch.setattr(cycle, "production_unchanged", lambda _: True)
    result = cycle.run(Path("registration"), Path("review"))
    assert calls == ["screen"]
    assert result["overall_conclusion"]["reason"] == "NO_DEVELOPMENT_CANDIDATE"
    assert (tmp_path / "cycle-complete.json").is_file()
    assert not list(tmp_path.glob("cycle-failures/*.json"))


def test_cycle_requires_independent_review_before_launch(tmp_path, monkeypatch):
    reg = {"registration_sha": "registered", "dataset_manifest_file_sha": "dataset",
           "artifact_root": str(tmp_path)}
    monkeypatch.setattr(runner, "validate_registration", lambda _: reg)
    monkeypatch.setattr(runner, "read", lambda _: {"status": "FAIL"})
    monkeypatch.setattr(runner, "sealed", lambda value, _: value)
    with pytest.raises(runner.ProbeRefused, match="INDEPENDENT_PREFIT"):
        cycle.run("registration", "review")
    assert not list(tmp_path.glob("cycle-launches/*.json"))
