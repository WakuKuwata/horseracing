"""219 第 2 段 b の年次版の一覧(scripts/rollover219/annual/manifest.py)の検査。合成の run で確かめる。"""

from __future__ import annotations

import json

import pytest

from scripts.rollover219.annual import manifest as M


def fake_run(root, year=2027, *, with_predictions=False):
    run = root / "run"
    for group, count in M.EXPECTED.items():
        for seed in range(1, count + 1):
            folder = run / group / f"seed={seed}"
            folder.mkdir(parents=True)
            (folder / "model.txt").write_text(f"{group}-{seed}")
            record = {
                "serving_year": year,
                "model_vintage": year,
                "data_through": f"{year - 1}-11-08",
                "training_last_race_date": f"{year - 1}-11-08",
                "seed": seed,
                "training_rows": 10,
            }
            (folder / "annual.json").write_text(json.dumps(record))
            if with_predictions:
                (folder / "predictions.parquet").write_text("p")
    (run / "S+K" / "category-maps.json").write_text("{}")
    activation = root / "activation.json"
    activation.write_text(
        json.dumps(
            {k: {"k": k} for k in M.REUSED_KEYS} | {"quality_file_sha": "0" * 64}
        )
    )
    evidence = root / "g1.json"
    evidence.write_text("{}")
    return run, activation, {"g1": evidence}


def test_build_then_check_passes(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    out, doc = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    checked, problems = M.check(out)
    assert (
        problems == []
        and checked["status"] == "PENDING_G3"
        and checked["quality_claimed_for_serving_year"] is False
    )
    assert {g: len(s) for g, s in checked["models"].items()} == M.EXPECTED


def test_changed_model_file_is_refused(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    out, _ = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    (run / "S+K" / "seed=3" / "model.txt").write_text("other")
    _, problems = M.check(out)
    assert problems == ["ANNUAL_FILE_CHANGED:S+K/seed=3/model.txt"]


def test_edited_manifest_breaks_the_seal(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    out, doc = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    doc["status"] = "COMPLETE"
    out.write_text(json.dumps(doc))
    _, problems = M.check(out)
    assert "ANNUAL_MANIFEST_SEAL" in problems


def test_changed_evidence_is_refused(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    out, _ = M.build(run, year=2027, evidence=evidence, activation_path=activation)
    evidence["g1"].write_text('{"x": 1}')
    _, problems = M.check(out)
    assert any(p.startswith("ANNUAL_REF_CHANGED") for p in problems)


def test_a_future_year_cannot_carry_target_predictions(tmp_path):
    run, activation, evidence = fake_run(tmp_path, with_predictions=True)
    with pytest.raises(SystemExit):
        M.build(run, year=2027, evidence=evidence, activation_path=activation)


def test_wrong_year_or_missing_seed_is_refused(tmp_path):
    run, activation, evidence = fake_run(tmp_path, year=2026)
    with pytest.raises(SystemExit):
        M.build(run, year=2027, evidence=evidence, activation_path=activation)


def test_second_build_does_not_overwrite(tmp_path):
    run, activation, evidence = fake_run(tmp_path)
    M.build(run, year=2027, evidence=evidence, activation_path=activation)
    with pytest.raises(SystemExit):
        M.build(run, year=2027, evidence=evidence, activation_path=activation)
