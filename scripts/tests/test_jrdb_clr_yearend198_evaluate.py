"""Generated prediction/metadata checks only; evaluator never trains."""

import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.jrdb_clr_yearend198 import evaluate as E


def frame(days=("2026-07-11", "2026-08-01"), winner=0.55, loser=0.45):
    rows = []
    for i, day in enumerate(days):
        for number in (1, 2):
            rows.append(
                {
                    "race_id": f"{i:012d}",
                    "horse_id": f"{i * 2 + number:010d}",
                    "horse_number": number,
                    "race_date": day,
                    "won": int(number == 1),
                    "finish_order": number,
                    "result_status": "finished",
                    "odds": 3.0,
                    "field_size": 2,
                    "p_raw": winner if number == 1 else loser,
                }
            )
    return E.E196.S.fields(pd.DataFrame(rows))


@pytest.mark.parametrize("rate", [0.0, 0.25, 0.5, 1.0])
def test_conditional_block_mix_keeps_old112_half_and_raw_mass(rate):
    old = frame(winner=0.4, loser=0.3)
    current = frame(winner=0.55, loser=0.45)
    small = frame(winner=0.7, loser=0.3)
    control = E.E196.S.mix(old, current)
    full = E.E196.S.mix(old, small)
    actual = E.mix_rate(control, full, rate)
    expected = 0.5 * old.p_raw.to_numpy() + 0.5 * (
        (1 - rate) * current.p_raw.to_numpy() + rate * small.p_raw.to_numpy()
    )
    assert np.allclose(actual.p_raw, expected, rtol=0, atol=1e-15)
    assert actual[E.FIELDS].equals(control[E.FIELDS])
    assert np.allclose(
        actual.groupby("race_id").p_raw.sum(),
        control.groupby("race_id").p_raw.sum(),
        atol=1e-12,
        rtol=0,
    )
    if rate == 0:
        assert actual.equals(control)
    if rate == 1:
        assert actual.equals(full)


@pytest.mark.parametrize("change", ["odds", "field_size", "raw_mass", "invalid_rate"])
def test_mix_rejects_field_or_mass_change(change):
    a, b = frame(), frame()
    rate = 0.25
    if change == "odds":
        b.loc[0, "odds"] = 5.0
    elif change == "field_size":
        b.loc[0, "field_size"] = 3
    elif change == "raw_mass":
        b.loc[0, "p_raw"] = 0.99
    else:
        rate = 0.75
    with pytest.raises(ValueError):
        E.mix_rate(a, b, rate)


def test_no_nov1_snapshot_on_H2_before_any_native_load(monkeypatch):
    monkeypatch.setattr(
        E.lgb, "Booster", lambda **kw: pytest.fail("future model loaded")
    )
    monkeypatch.setattr(E, "_source", lambda *a: pytest.fail("future source read"))
    with pytest.raises(ValueError, match="FUTURE_SNAPSHOT_NOT_ADMISSIBLE"):
        E._small("NOV1", "h2_2026", frame(), Path("."), None, None)
    assert [len(E.LEGAL[s]) * len(E.RATES) for s in E.LEGAL] == [6, 9]


def test_period_deltas_use_same_race_winner_nll():
    control, candidate = frame(), frame(winner=0.6, loser=0.4)
    monthly = E.period_deltas(candidate, control, "h2_2026")
    assert [q["period"] for q in monthly] == ["2026-07", "2026-08"]
    expected = -np.log(0.6) + np.log(0.55)
    assert all(
        q["races"] == 1 and abs(q["delta_nll"] - expected) < 1e-15 for q in monthly
    )
    daily = E.period_deltas(
        frame(("2026-11-14", "2026-11-15"), winner=0.6, loser=0.4),
        frame(("2026-11-14", "2026-11-15")),
        "latest",
    )
    assert [q["period"] for q in daily] == ["2026-11-14", "2026-11-15"]


def test_endpoint_native_parity_and_prob_drift():
    f = frame()
    assert E.parity(f, f)["max_absolute_probability_difference"] == 0
    altered = f.copy()
    altered.loc[0, "p_raw"] += 1e-6
    with pytest.raises(ValueError, match="PRIOR_SMALL_NATIVE_PARITY_FAILED"):
        E.parity(altered, f)


def write(path, value, seal=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if seal:
        value = {k: v for k, v in value.items() if k != seal}
        value = {**value, seal: E.identity_sha(value)}
    path.write_text(json.dumps(value, sort_keys=True))
    return value


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def metadata(tmp_path, monkeypatch):
    root = tmp_path / "198"
    priorpath = tmp_path / "196-registration.json"
    oppath = tmp_path / "196-op.json"
    oldpath = tmp_path / "195-registration.json"
    trainer = tmp_path / "train.py"
    trainer.write_text("generated")
    write(oldpath, {"generated": True}, "registration_sha")
    oldref = {"path": str(oldpath), "file_sha": sha(oldpath)}
    prior = write(
        priorpath,
        {"parent_registration": oldref, "dataset": {"file_sha": "d" * 64}},
        "registration_sha",
    )
    inputs = {
        "training_cutoff": "2025-12-31",
        "train_from": "2007-01-01",
        "training_rows": 857267,
        "rounds": 300,
        "recipe": copy.deepcopy(E.C.RECIPE),
        "features": list(E.C.FEATURES),
        "numeric": list(E.C.NUMERIC),
        "categorical": list(E.C.CATEGORICAL),
        "objective_profile": E.C.O.PROFILE,
        "runtime": E.C.runtime(),
        "rows_file_sha": "d" * 64,
    }
    reused = []
    oldfiles = {str(oldpath): sha(oldpath)}
    for seed in (1, 2, 3):
        p = tmp_path / f"old-{seed}.json"
        write(p, {"generated": seed}, "manifest_sha")
        oldfiles[str(p)] = sha(p)
        reused.append(
            {
                "seed": seed,
                "validation_max_absolute_error": 0.0,
                "manifest": {"path": str(p), "file_sha": sha(p)},
            }
        )
    write(
        oppath,
        {
            "status": "OPERATIONAL_TERMINAL_PASS",
            "registration_sha": prior["registration_sha"],
            "physical_references": oldfiles,
        },
        "review_sha",
    )
    record = {
        "source195": oldref,
        "source196": {"path": str(priorpath), "file_sha": sha(priorpath)},
        "new_seeds": list(range(4, 16)),
        "automatic_adoption": False,
        "inputs": inputs,
        "reused": reused,
        "trainer": {"path": str(trainer), "file_sha": sha(trainer)},
    }
    regpath = root / "registration.json"
    write(regpath, record)
    models = []
    for seed in range(4, 16):
        output = root / f"fits/seed={seed}"
        output.mkdir(parents=True)
        (output / "model.txt").write_text(f"generated native {seed}")
        m = write(
            output / "manifest.json",
            {
                **inputs,
                "schema_version": "jrdb-clr-yearend198-model-v1",
                "job": {"config": "FULL_SMALL", "fold": "h1_2026", "seed": seed},
                "registration_file_sha": sha(regpath),
                "params": {**E.C.RECIPE["params"], "seed": seed},
                "actual_iterations": 300,
                "model_sha": sha(output / "model.txt"),
            },
            "manifest_sha",
        )
        models.append(
            {
                "seed": seed,
                "model_sha": m["model_sha"],
                "manifest_file_sha": sha(output / "manifest.json"),
            }
        )
    marker = write(
        root / "training-complete.json",
        {"status": "COMPLETE", "registration_file_sha": sha(regpath), "fits": models},
        "complete_sha",
    )
    monkeypatch.setattr(E, "PRIOR", priorpath)
    monkeypatch.setattr(E, "PRIOR_FILE_SHA", sha(priorpath))
    monkeypatch.setattr(E, "OP196", oppath)
    monkeypatch.setattr(E, "OP196_FILE_SHA", sha(oppath))
    return root, record, marker


def test_metadata_precheck_needs_no_marker_or_native_model_load(metadata, monkeypatch):
    root, _, _ = metadata
    (root / "training-complete.json").unlink()
    monkeypatch.setattr(
        E.lgb, "Booster", lambda **kw: pytest.fail("precheck loaded native model")
    )
    result = E.read_only_precheck(root)
    assert (
        result["status"] == "PRECHECK_PASS"
        and result["native_model_loads"] == result["evaluator_fits"] == 0
    )
    assert result["planned_new_training_fits"] == 12 and result["legal_conditions"] == {
        "h2_2026": 6,
        "latest": 9,
    }


def test_complete_marker_and_new_model_immutable_source_binding(metadata):
    root, _, _ = metadata
    pins = E.Pins()
    scope = E._scope(root, pins, complete=True)
    p, m, ref = E._source("YEAR_END", 4, "h2_2026", root, scope, pins)
    assert m["training_cutoff"] == "2025-12-31" and ref["fitted_by_evaluator"] is False
    assert p == root / "fits/seed=4/model.txt"
    p.write_text("changed")
    with pytest.raises(ValueError, match="INPUT_CHANGED_DURING_EVALUATION"):
        E._source("YEAR_END", 4, "latest", root, scope, pins)


@pytest.mark.parametrize("kind", ["missing", "duplicate", "wrong_registration"])
def test_incomplete_or_wrong_marker_refuses_before_native(metadata, monkeypatch, kind):
    root, _, marker = metadata
    monkeypatch.setattr(
        E.lgb, "Booster", lambda **kw: pytest.fail("incomplete evaluation native load")
    )
    p = root / "training-complete.json"
    if kind == "missing":
        marker["fits"] = marker["fits"][:-1]
    elif kind == "duplicate":
        marker["fits"][-1]["seed"] = 4
    else:
        marker["registration_file_sha"] = "a" * 64
    write(p, marker, "complete_sha")
    with pytest.raises(ValueError, match="ALL_TWELVE_FITS_REQUIRED"):
        E._scope(root, E.Pins(), complete=True)


def test_latest_outputs_no_interval_or_noninferiority():
    a = frame(("2026-11-14", "2026-11-15"))
    q = E.E196.comparison(a, a, a, inferential=False)
    assert (
        q["nominal_99_ci"]
        is q["sensitivity_9975_ci"]
        is q["noninferiority_pass"]
        is None
    )
    assert (
        q["posthoc_followup"] is True and q["independent_confirmatory_claim"] is False
    )
