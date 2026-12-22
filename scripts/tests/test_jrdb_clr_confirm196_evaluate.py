"""Probability semantics, posthoc inference and tampered stage/report refusal; no native fits."""
import copy

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_confirm196 import common as C, evaluate as E, runner as R


def frame(races=120, days=20, winner_p=.65):
    start = pd.Timestamp("2026-11-14" if days == 2 else "2026-07-11")
    rows = []
    for r in range(races):
        for n in (1, 2):
            rows.append({"race_id": f"202605{r//12+1:02d}01{r%12+1:02d}",
                         "horse_id": str(2023000000+r*10+n), "horse_number": n,
                         "race_date": start+pd.Timedelta(days=min(days-1, r*days//races)),
                         "won": int(n == 1), "finish_order": n, "result_status": "finished",
                         "odds": 1.5 if n == 1 else 3.0, "field_size": 2,
                         "p_raw": winner_p if n == 1 else 1-winner_p})
    return pd.DataFrame(rows)


def test_identity_is_noninferior_not_improved_or_confirmatory():
    f = frame()
    q = E.comparison(f, f, f, inferential=True)
    assert q["noninferiority_pass"] is True
    assert q["nominal_improvement_supported"] is False
    assert q["nominal_99_ci"]["ci_low"] == q["nominal_99_ci"]["ci_high"] == 0
    assert q["sensitivity_9975_ci"]["confidence"] == .9975
    assert q["posthoc_followup"] is True
    assert q["independent_confirmatory_claim"] is q["prior_research_multiplicity_adjusted"] is False


@pytest.mark.parametrize("races,days,inferential", [(69, 2, True), (120, 20, False)])
def test_small_or_point_only_samples_are_unjudged(races, days, inferential):
    f = frame(races, days)
    q = E.comparison(f, f, f, inferential=inferential)
    assert all(q[k] is None for k in ("nominal_99_ci", "sensitivity_9975_ci", "noninferiority_pass", "nominal_improvement_supported"))


def test_known_improvement_keeps_posthoc_label():
    q = E.comparison(frame(winner_p=.70), frame(), frame(), inferential=True)
    assert q["delta_nll"] == pytest.approx(-np.log(.70/.65), abs=1e-12)
    assert q["nominal_improvement_supported"] is True
    assert q["independent_confirmatory_claim"] is False
    assert q["status"] == "POSTHOC_NOMINAL_IMPROVEMENT"


def test_nll_normalization_cannot_rescue_bad_raw_probabilities():
    base = frame()
    scaled = base.assign(p_raw=base.p_raw*.3)
    q = E.comparison(scaled, base, base, inferential=True)
    assert q["delta_nll"] == pytest.approx(0, abs=1e-12)
    assert q["candidate"]["mean_sum_p"] == pytest.approx(.3)
    assert q["candidate"]["logloss"] > q["control"]["logloss"]
    assert q["raw_quality_pass"] is q["noninferiority_pass"] is False


@pytest.mark.parametrize("damage", ["odds", "date", "horse", "field", "nan", "range"])
def test_pairing_and_complete_fields_are_required(damage):
    base, changed = frame(), frame()
    if damage == "field":
        changed = changed.iloc[1:]
    else:
        column, value = {"odds": ("odds", 1.7), "date": ("race_date", pd.Timestamp("2026-07-12")),
                         "horse": ("horse_id", "different"), "nan": ("p_raw", np.nan),
                         "range": ("p_raw", 1.1)}[damage]
        changed.loc[0, column] = value
    with pytest.raises(ValueError):
        E.comparison(changed, base, base, inferential=True)


def fixture_report(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "TRAIN", tmp_path.resolve())
    monkeypatch.setattr(R, "completed_job", lambda reg, job, replay=False: {"receipt_sha": f"r{job['seed']}"})
    stage, reg = "h2_2026", {"registration_sha": "unit", "fixed_parents": {"h2_2026": {"112": [], "business_clr": []}}}
    store = C.ArtifactStore(C.TRAIN)
    closure = {"status": "STAGE_COMPLETE", "stage": stage, "registration_sha": "unit", "jobs": 12,
               "receipts": [f"r{s}" for s in range(4, 16)], "logical_parent_jobs": 15, "foreign_reused_jobs": 3}
    C.write_sealed(store, f"stages/{stage}.json", closure, "stage_sha")
    f, files = frame(), {}
    monkeypatch.setattr(E, "_verify_control_replay", lambda *args: None)
    monkeypatch.setattr(E, "_small", lambda *args: (E.S.fields(f), []))
    for name in E.NAMES:
        rel = f"evaluation/{stage}/{name}-ensemble.parquet"
        store.write_parquet(rel, f)
        files[rel] = C.sha(C.TRAIN/rel)
    q = E.comparison(f, f, f, inferential=True)
    r = {"status": "SCORED", "stage": stage, "registration_sha": "unit",
         "stage_file_sha": C.sha(C.TRAIN/f"stages/{stage}.json"),
         "comparison_profile": C.COMPARISON_PROFILE, "evaluation_gate": C.GATE,
         "ensembles": files, "summaries": {name: E.summarize(f) for name in E.NAMES},
         "comparison": q, "overall_conclusion": E.conclusion(q), "automatic_adoption": False,
         "small_parent_audit": [], "native_parent_audit": [],
         "posthoc_followup": True, "unseen_holdout": False,
         "latest_input_and_score_provisional": False}
    path = f"evaluation/{stage}/report.json"
    C.write_sealed(store, path, r, "report_sha")
    return reg, stage, store, path, r


def test_saved_report_real_arithmetic_roundtrip(tmp_path, monkeypatch):
    reg, stage, *_ = fixture_report(tmp_path, monkeypatch)
    assert E.read_report(reg, stage)["comparison"]["noninferiority_pass"] is True


@pytest.mark.parametrize("damage", ["metric", "conclusion", "foreign", "receipt", "file_set", "small_audit", "native_audit", "posthoc", "vector"])
def test_resealed_reports_do_not_bypass_validation(tmp_path, monkeypatch, damage):
    reg, stage, store, path, original = fixture_report(tmp_path, monkeypatch)
    r = copy.deepcopy(original)
    if damage in {"foreign", "receipt"}:
        p = C.TRAIN/f"stages/{stage}.json"
        closure = C.read(p)
        closure.pop("stage_sha")
        if damage == "foreign":
            closure["foreign_reused_jobs"] = 0
        else:
            closure["receipts"][0] = "other"
        p.unlink()
        C.write_sealed(store, f"stages/{stage}.json", closure, "stage_sha")
        r["stage_file_sha"] = C.sha(p)
    elif damage == "metric":
        r["comparison"]["delta_nll"] = -.1
    elif damage == "conclusion":
        r["overall_conclusion"]["nominal_improvement_supported"] = True
    elif damage == "small_audit":
        r["small_parent_audit"] = [{"foreign_reused": False}]
    elif damage == "native_audit":
        r["native_parent_audit"] = [{"native_target_replay": False}]
    elif damage == "posthoc":
        r["posthoc_followup"] = False
    elif damage == "vector":
        f = frame(winner_p=.70)
        relative = f"evaluation/{stage}/FULL_SMALL-ensemble.parquet"
        p = C.TRAIN/relative
        p.unlink()
        store.write_parquet(relative, f)
        r["ensembles"][relative] = C.sha(p)
        r["summaries"]["FULL_SMALL"] = E.summarize(f)
        r["comparison"] = E.comparison(f, frame(), frame(), inferential=True)
        r["overall_conclusion"] = E.conclusion(r["comparison"])
    else:
        r["ensembles"].pop(next(iter(r["ensembles"])))
    (C.TRAIN/path).unlink()
    C.write_sealed(store, path, r, "report_sha")
    with pytest.raises(ValueError):
        E.read_report(reg, stage)


@pytest.mark.parametrize("seed", [0, 16, True, "1"])
def test_job_bounds_prevent_unregistered_training(seed):
    with pytest.raises(ValueError, match="JOB_NOT_REGISTERED"):
        C.validate_job({"config": "FULL_SMALL", "fold": "h2_2026", "seed": seed})


def test_exact_new_jobs_exclude_foreign_reuse():
    h2, latest = C.new_jobs({}, "h2_2026"), C.new_jobs({}, "latest")
    assert [j["seed"] for j in h2] == list(range(4, 16))
    assert [j["seed"] for j in latest] == list(range(1, 16))
    assert len(h2)+len(latest) == C.LIMITS["max_starts"] == 27


@pytest.mark.parametrize("damage", [None, "bytes", "prediction", "missing_pin"])
def test_control15_must_reproduce_guarded_195_predictions(tmp_path, monkeypatch, damage):
    root = tmp_path.resolve()
    monkeypatch.setattr(C, "ROOT", root)
    store, files = C.ArtifactStore(root), {}
    f = frame()
    for name in ("FROZEN_112", "FROZEN_CLR"):
        rel = f"artifacts/jrdb-clr-update195/training/evaluation/h2/h2_2026/{name}_15-ensemble.parquet"
        store.write_parquet(rel, f)
        files[str(root/rel)] = C.sha(root/rel)
    if damage == "missing_pin":
        files.pop(next(iter(files)))
    guard = C.write_sealed(store, "guard.json", {"protected_files": files}, "guard_sha")
    reg = {"guard": {**C.descriptor(root/"guard.json"), "guard_sha": guard["guard_sha"]}}
    outputs = {name: f.copy() for name in E.NAMES}
    if damage == "bytes":
        p = next(iter(files))
        frame(winner_p=.66).to_parquet(p)
    if damage == "prediction":
        outputs["FROZEN_CLR"] = frame(winner_p=.66)
    if damage is None:
        E._verify_control_replay(reg, "h2_2026", outputs)
    else:
        with pytest.raises(ValueError):
            E._verify_control_replay(reg, "h2_2026", outputs)
