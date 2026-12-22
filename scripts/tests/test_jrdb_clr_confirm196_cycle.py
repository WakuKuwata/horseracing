"""Cycle barriers and final accounting, using generated receipts and no fits."""

import json
from pathlib import Path
import pytest
from scripts.jrdb_clr_confirm196 import common as C
from scripts.jrdb_clr_confirm196 import cycle as CY
from scripts.jrdb_clr_confirm196 import evaluate as E
from scripts.jrdb_clr_confirm196 import runner as R


@pytest.fixture
def control(tmp_path, monkeypatch):
    reg = {
        "registration_sha": "generated-cycle",
        "artifact_root": str(tmp_path / "training"),
        "input_proof": {"file_sha": "input-sha"},
        "comparison_profile": C.COMPARISON_PROFILE,
    }
    rp = tmp_path / "registration.json"
    rp.write_text(json.dumps(reg))
    review = {
        "status": "PASS",
        "registration_sha": reg["registration_sha"],
        "registration_file_sha": C.sha(rp),
        "input_proof_file_sha": "input-sha",
    }
    vp = tmp_path / "prefit.json"

    def write_review(value):
        body = {k: v for k, v in value.items() if k != "review_sha"}
        vp.write_text(json.dumps({**body, "review_sha": C.identity_sha(body)}))

    write_review(review)
    monkeypatch.setattr(C, "validate_registration", lambda _: reg)
    calls = []
    monkeypatch.setattr(C, "check_guard", lambda _: calls.append(("guard", None)))
    monkeypatch.setattr(
        C, "production_matches", lambda _: calls.append(("production", None))
    )

    def train(_p, stage):
        calls.append(("train", stage))
        return {
            "jobs": 12 if stage == "h2_2026" else 15,
            "stage_sha": stage,
            "budget": {},
        }

    def score(_p, stage):
        calls.append(("score", stage))
        return {
            "report_sha": stage,
            "overall_conclusion": {
                "raw_quality_pass": False,
                "status": "NOT_SUPPORTED",
            },
        }

    monkeypatch.setattr(R, "run_stage", train)
    monkeypatch.setattr(E, "evaluate_stage", score)
    budget = {
        "actual_starts": 27,
        "charged_starts": 27,
        "h2_starts": 12,
        "latest_starts": 15,
        "failed_starts": 0,
        "smoke_reserved_starts": 0,
        "actual_synthetic_starts": 0,
        "charged_worker_seconds": 1500.0,
    }
    monkeypatch.setattr(R, "budget", lambda *a: budget)
    return reg, rp, vp, review, write_review, budget, calls


def test_both_15_seed_cohorts_continue_without_selection_or_early_result_pruning(
    control,
):
    reg, rp, vp, _, _, _, calls = control
    result = CY.run(rp, vp)
    assert [x for x in calls if x[0] in {"train", "score"}] == [
        ("train", "h2_2026"),
        ("score", "h2_2026"),
        ("train", "latest"),
        ("score", "latest"),
    ]
    assert (
        result["selection_performed"] is False and result["automatic_adoption"] is False
    )
    assert (
        result["new_candidate_parent_fits"] == 27
        and result["foreign_reused_candidate_parents"] == 3
    )
    assert result["budget"]["charged_starts"] == 27
    assert result["complete_sha"] == C.identity_sha(
        {k: v for k, v in result.items() if k != "complete_sha"}
    )
    assert len([x for x in calls if x[0] == "guard"]) == 2
    with pytest.raises(R.ProbeRefused, match="CYCLE_ALREADY_COMPLETE"):
        CY.run(rp, vp)
    assert (Path(reg["artifact_root"]) / "cycle-complete.json").exists()


@pytest.mark.parametrize(
    "field", ["registration_sha", "registration_file_sha", "input_proof_file_sha"]
)
def test_prefit_identity_and_physical_bytes_bound_before_controller(control, field):
    reg, rp, vp, review, write, _, calls = control
    write({**review, field: "different"})
    with pytest.raises(R.ProbeRefused, match="INDEPENDENT_PREFIT_REQUIRED"):
        CY.run(rp, vp)
    assert not calls and not (Path(reg["artifact_root"]) / "cycle-launches").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("actual_starts", 26),
        ("charged_starts", 33),
        ("h2_starts", 15),
        ("latest_starts", 0),
        ("failed_starts", 1),
        ("smoke_reserved_starts", 6),
        ("actual_synthetic_starts", 1),
        ("charged_worker_seconds", 18001),
    ],
)
def test_bad_terminal_accounting_is_preserved_as_failure(control, field, value):
    reg, rp, vp, _, _, budget, _ = control
    budget[field] = value
    with pytest.raises(R.ProbeRefused, match="CYCLE_BUDGET_INVALID"):
        CY.run(rp, vp)
    root = Path(reg["artifact_root"])
    assert not (root / "cycle-complete.json").exists()
    fail = C.read(root / "cycle-failures/000001.json")
    assert (
        fail["automatic_retry"] is False and fail["status"] == "STOPPED_REQUIRES_REVIEW"
    )


def test_old_guard_or_production_drift_refuses_completion(control, monkeypatch):
    reg, rp, vp, _, _, _, _ = control
    count = []

    def production(_):
        count.append(1)
        if len(count) == 2:
            raise ValueError("PRODUCTION_CODE_CHANGED")

    monkeypatch.setattr(C, "production_matches", production)
    with pytest.raises(ValueError, match="PRODUCTION_CODE_CHANGED"):
        CY.run(rp, vp)
    assert not (Path(reg["artifact_root"]) / "cycle-complete.json").exists()
    assert (
        C.read(Path(reg["artifact_root"]) / "cycle-failures/000001.json")[
            "automatic_retry"
        ]
        is False
    )
