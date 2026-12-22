"""188 raw mixtures, strict read-only cache checks, and non-ratcheting quality."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_text_probe189 import evaluate as E


def example(probabilities=(0.5, 0.2), year=2021):
    return pd.DataFrame(
        [
            {
                "race_id": f"{year}{r:08}",
                "horse_id": f"202000000{n}",
                "horse_number": n,
                "race_date": pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=r // 4),
                "won": int(n == 1),
                "finish_order": n,
                "result_status": "finished",
                "odds": 3.0,
                "field_size": 2,
                "p_raw": p,
            }
            for r in range(100)
            for n, p in enumerate(probabilities, 1)
        ]
    )


def test_current_B50_and_substituted_parents_remain_raw():
    result = E.weighted_raw(
        {"native112": example(), "P128": example((0.6, 0.3))}, E.CONTROL_DEFINITION
    )
    assert np.allclose(result.p_raw.to_numpy().reshape(-1, 2), (0.55, 0.25))
    assert result.groupby("race_id").p_raw.sum().iloc[0] != 1
    candidate = E.weighted_raw(
        {"native112": example(), "new_parent": example((0.8, 0.3))}, E.BLENDS["H32"]
    )
    assert np.allclose(candidate.p_raw.to_numpy().reshape(-1, 2), (0.65, 0.25))


@pytest.mark.parametrize("change", ["label", "price", "field", "missing", "date"])
def test_mixtures_require_complete_identical_fields(change):
    left, right = example(), example((0.6, 0.3))
    if change == "label":
        right.loc[:1, "won"] = [0, 1]
    elif change == "price":
        right.loc[0, "odds"] = 4
    elif change == "field":
        right.loc[0, "field_size"] = 3
    elif change == "date":
        right.loc[:1, "race_date"] += pd.Timedelta(days=1)
    else:
        right = right.iloc[1:]
    with pytest.raises(ValueError):
        E.weighted_raw({"native112": left, "P128": right}, E.CONTROL_DEFINITION)


def screen():
    def point(delta):
        return {
            "delta_nll": delta,
            "raw_quality_pass": True,
            "sufficient_population": True,
            "vs_meta": {"delta_nll": delta, "sufficient_population": True},
        }

    return {
        "arms": {
            a: {
                "by_year": {str(y): point(-0.001) for y in (2021, 2022, 2023)},
                "pooled": point(-0.001),
            }
            for a in E.ALL_ARMS
        }
    }


def test_four_text_arms_tie_order_and_no_confirm_selection():
    result = screen()
    assert len(result["arms"]) == 5 and E.choose_screen(result) == "H32"
    result["arms"]["E32"]["pooled"]["delta_nll"] = -0.002
    assert E.choose_screen(result) == "E32"
    result["arms"]["E32"]["by_year"]["2024"] = copy.deepcopy(result["arms"]["E32"]["pooled"])
    with pytest.raises(ValueError, match="SCREEN_YEARS"):
        E.choose_screen(result)
    assert E.GATE["confirm_selects_again"] is False


def test_bad_raw_quality_blocks_selection_even_if_best_nll():
    result = screen()
    result["arms"]["HE64"]["pooled"]["delta_nll"] = -0.1
    result["arms"]["HE64"]["by_year"]["2022"]["raw_quality_pass"] = False
    assert E.choose_screen(result) != "HE64"
    for value in result["arms"].values():
        value["pooled"]["delta_nll"] = 0
    assert E.choose_screen(result) is None


def test_original112_raw_gate_cannot_be_relaxed_by_worse_current_B50(monkeypatch):
    called = []

    def compare(candidate, reference, *, bootstrap):
        called.append(bootstrap)
        return {
            "raw_quality_pass": len(called) == 1,
            "improvement_supported": True,
            "noninferiority_pass": True,
            "status": "IMPROVEMENT",
        }

    monkeypatch.setattr(E.E185, "compare", compare)
    result = E.compare(None, None, None)
    assert called == [True, False]
    assert result["raw_quality_pass_vs_B50"] is True
    assert result["raw_quality_vs_native112"]["raw_quality_pass"] is False
    assert result["raw_quality_pass"] is False
    assert not result["improvement_supported"] and not result["noninferiority_pass"]


def contexts(tmp_path, year=2021):
    result = {}
    for which, arm, probs in (
        ("native112", "C112", (0.5, 0.2)),
        ("P128", "P128", (0.6, 0.3)),
        ("regularized", "L31", (0.8, 0.4)),
    ):
        root = tmp_path / which
        prediction = root / "fit/predictions.parquet"
        prediction.parent.mkdir(parents=True)
        example(probs, year).to_parquet(prediction, index=False)
        key = f"{arm}/year={year}/seed=1"
        receipt = root / f"completed/{key}.json"
        receipt.parent.mkdir(parents=True)
        done = {"output": "fit", "receipt_sha": which + "-receipt"}
        receipt.write_text(json.dumps(done))
        module = SimpleNamespace(
            job_id=lambda job: f"{job['arm']}/year={job['year']}/seed={job['seed']}",
            completed_job=lambda reg, job, replay, done=done: done,
        )
        result[which] = (
            {"artifact_root": str(root), "registration_sha": which},
            {"receipts": {key: E.R.file_sha(receipt)}},
            module,
        )
    return result


def registration(tmp_path):
    return {
        "artifact_root": str(tmp_path / "new"),
        "registration_sha": "188",
        "blend_definitions": E.BLENDS,
        "control_definition": E.CONTROL_DEFINITION,
    }


def test_virtual_receipt_is_readonly_when_requested_and_has_no_fake_model(tmp_path):
    parents, reg = contexts(tmp_path), registration(tmp_path)
    with pytest.raises(E.R.ProbeRefused, match="VIRTUAL_PREDICTION_MISSING"):
        E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents, create=False)
    assert not list(Path(reg["artifact_root"]).rglob("receipt.json"))
    first, receipt = E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents)
    second, again = E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents, create=False)
    assert first.equals(second) and receipt == again
    path = Path(reg["artifact_root"]) / "virtual/CONTROL_B50/year=2021/seed=1/receipt.json"
    proof = json.loads(path.read_bytes())
    assert proof["new_fits"] == 0 and proof["model_artifact_present"] is False
    assert not list(Path(reg["artifact_root"]).rglob("model.txt"))
    assert proof["definition"] == E.CONTROL_DEFINITION
    changed = first.copy()
    changed.loc[0, "p_raw"] += 0.01
    changed.to_parquet(path.with_name("predictions.parquet"), index=False)
    with pytest.raises(E.R.ProbeRefused, match="VIRTUAL_PREDICTION_CHANGED"):
        E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents, create=False)


def test_saved_parent_receipt_tampering_refuses_virtual_blend(tmp_path):
    parents, reg = contexts(tmp_path), registration(tmp_path)
    path = tmp_path / "P128/completed/P128/year=2021/seed=1.json"
    path.write_text("{}")
    with pytest.raises(E.R.ProbeRefused, match="PARENT_RECEIPT_CHANGED"):
        E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents)


@pytest.mark.parametrize(
    "year,seed", [(True, 1), (2020, 1), (2027, 1), (2021, True), (2021, 4), (2026, 16)]
)
def test_virtual_job_bounds_refuse_before_any_parent_io(tmp_path, year, seed):
    with pytest.raises(E.R.ProbeRefused, match="VIRTUAL_JOB_NOT_REGISTERED"):
        E.virtual_prediction(registration(tmp_path), "CONTROL_B50", year, seed, {})


def test_readonly_virtual_never_constructs_a_writing_store(tmp_path, monkeypatch):
    parents, reg = contexts(tmp_path), registration(tmp_path)
    first, _ = E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents)
    monkeypatch.setattr(E, "ArtifactStore", lambda *_: pytest.fail("writing store constructed"))
    second, _ = E.virtual_prediction(reg, "CONTROL_B50", 2021, 1, parents, create=False)
    assert first.equals(second)


def test_text_selection_requires_metadata_increment():
    report = screen()
    report["arms"]["META"]["pooled"]["delta_nll"] = -100
    for arm in E.R.TEXT_ARMS:
        report["arms"][arm]["pooled"]["vs_meta"]["delta_nll"] = 0
    assert E.choose_screen(report) is None
    report["arms"]["E32"]["pooled"]["vs_meta"]["delta_nll"] = -0.001
    assert E.choose_screen(report) == "E32"
    report["arms"]["E32"]["by_year"]["2021"]["vs_meta"]["delta_nll"] = 0
    report["arms"]["E32"]["by_year"]["2022"]["vs_meta"]["delta_nll"] = 0
    assert E.choose_screen(report) is None


def test_metadata_raw_ceiling_does_not_ratchet(monkeypatch):
    monkeypatch.setattr(
        E.E185,
        "compare",
        lambda *a, **k: {
            "raw_quality_pass": False,
            "sufficient_population": True,
            "ci_high": -0.0001,
            "ci_low": -0.001,
            "improvement_supported": False,
            "noninferiority_pass": False,
            "diagnostic_95": {"noninferiority_pass": False},
        },
    )
    result = E.compare_metadata(
        None, None, {"raw_quality_pass": True, "sufficient_population": True}
    )
    assert result["improvement_supported"] and result["noninferiority_pass"]
    assert not result["diagnostic_raw_quality_pass_vs_META"]
    result = E.compare_metadata(
        None, None, {"raw_quality_pass": False, "sufficient_population": True}
    )
    assert not result["improvement_supported"] and not result["noninferiority_pass"]


def test_point_only_does_not_invent_metadata_interval():
    result = E.compare_metadata(
        example(),
        example(),
        {"raw_quality_pass": True, "sufficient_population": True},
        bootstrap=False,
    )
    assert result["ci_high"] is None
    assert not result["improvement_supported"] and not result["noninferiority_pass"]


@pytest.mark.parametrize("offset,passed", [(0, False), (-1e-12, False), (-2e-12, True)])
def test_metadata_noninferiority_boundary_matches_original(monkeypatch, offset, passed):
    monkeypatch.setattr(
        E.E185,
        "compare",
        lambda *a, **k: {
            "raw_quality_pass": True,
            "sufficient_population": True,
            "ci_high": E.GATE["nll_noninferiority_margin"] + offset,
            "ci_low": -0.001,
            "improvement_supported": False,
            "noninferiority_pass": False,
        },
    )
    result = E.compare_metadata(
        None, None, {"raw_quality_pass": True, "sufficient_population": True}
    )
    assert result["noninferiority_pass"] is passed
