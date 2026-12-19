"""36 frozen synthetic boosters; no real fitting, service, or user database."""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from horseracing_live import source_exclusive180 as L

from horseracing_training.jrdb_feature_cycle179.records import canonical_json, identity_sha
from horseracing_training.source_exclusive180 import production as P
from horseracing_training.source_exclusive180.dataset import NativeDataset, native_frame_sha

DAY = dt.date(2026, 11, 21)
CUTOFF = dt.datetime(2026, 11, 21, 9, 57, tzinfo=L.JST)
RID = "202605050101"
ROOT = Path(__file__).resolve().parents[3]
POLICY = json.loads((ROOT / "config/source-exclusive180.json").read_bytes())


class FakeBooster:
    def __init__(self, raw):
        self.value = json.loads(raw)

    def feature_name(self):
        return self.value["features"]

    def num_feature(self):
        return len(self.feature_name())

    def current_iteration(self):
        return self.value["iterations"]

    def predict(self, matrix, *, num_threads):
        assert num_threads == 1 and matrix.shape[1] == self.num_feature()
        return np.full(len(matrix), self.value["probability"])


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value))
    return P.file_sha(path)


@pytest.fixture(autouse=True)
def no_external_or_fit(monkeypatch):
    import httpx
    import psycopg

    def forbidden(*a, **k):
        pytest.fail("DB, HTTP, fit or legacy fallback invoked")

    monkeypatch.setattr(psycopg, "connect", forbidden)
    monkeypatch.setattr(httpx.Client, "request", forbidden)
    monkeypatch.setattr(P.lgb, "train", forbidden)


@pytest.fixture
def projection():
    history_row = {c: None for c in L.RAW_COLUMNS}
    history_row.update(
        race_id="202605040101",
        horse_id="2023100001",
        horse_number=1,
        race_date=pd.Timestamp("2026-11-08"),
        running_style="2",
        sire_line="1104",
        damsire_line="1102",
        jockey_id="jrdb:jockey:00123",
        trainer_id="jrdb:trainer:00456",
        odds=4.0,
        frame=1,
        race_class="1勝",
        distance=1600,
        track_type="芝",
        venue_code="05",
        race_number=1,
        result_status="finished",
        finish_order=1,
    )
    raw = pd.DataFrame([history_row])
    history = NativeDataset(
        raw,
        pd.DataFrame(),
        pd.DataFrame(),
        {
            "source_contract_version": L.VERSION,
            "source_contract_sha": L.CONTRACT_SHA,
            "status": "DATA_READY",
            "identity_bytes_verified": True,
            "legacy_id_fallback": False,
            "raw_rows_sha": native_frame_sha(raw),
        },
    )
    native = []
    for n in (1, 2):
        row = {c: None for c in L.JRDB_COLUMNS}
        row.update(
            race_id=RID,
            horse_id=f"202310000{n}",
            horse_number=n,
            race_date=DAY.isoformat(),
            frame=1,
            sex="牡",
            age=3,
            jockey_weight=55.0,
            venue_code="05",
            race_number=1,
            distance=1600,
            track_type="芝",
            race_class="1勝",
            sire_line="1104",
            damsire_line="1102",
            jockey_id="jrdb:jockey:00123",
            trainer_id="jrdb:trainer:00456",
            post_time="2026-11-21T10:00:00+09:00",
            entry_status="started",
        )
        native.append(row)
    entry = {
        "source_contract_version": L.VERSION,
        "source_contract_sha": L.CONTRACT_SHA,
        "status": "STAGED",
        "decode_profile": "jrdb_canonical",
        "legacy_mapping_dependency": False,
        "horse_master_used_as_identity_only": True,
        "day": DAY.isoformat(),
        "entries": 2,
        "races": 1,
        "raw_sha256": {"BAC": "a" * 64, "KYI": "b" * 64, "UKC": "c" * 64},
        "observed_at": "2026-11-20T20:00:00+09:00",
        "native_rows": native,
    }
    official = []
    for kind in ("header", "odds", "changes"):
        receipt = {
            "source_contract_version": L.VERSION,
            "source_contract_sha": L.CONTRACT_SHA,
            "source": "jra_official",
            "race_id": RID,
            "race_date": DAY.isoformat(),
            "kind": kind,
            "source_url": "https://www.jra.go.jp/JRADB/accessD.html",
            "body_sha256": "d" * 64,
            "observed_at": (CUTOFF - dt.timedelta(seconds=10)).isoformat(),
            "rows": [],
        }
        if kind == "odds":
            receipt["official_at"] = (CUTOFF - dt.timedelta(seconds=15)).isoformat()
        if kind == "changes":
            receipt["person_changes_state"] = "none"
        for n in (1, 2):
            values = {
                "header": {
                    "post_time": "2026-11-21T10:00:00+09:00",
                    "going": "良",
                    "weather": "晴",
                },
                "odds": {"odds": 2.0 + n},
                "changes": {"entry_status": "started"},
            }[kind]
            receipt["rows"].append(
                {"horse_id": f"202310000{n}", "horse_number": n, "values": values}
            )
        official.append(receipt)
    return L.build_native_live_projection(
        history,
        entry_receipt=entry,
        expected_entry_receipt_sha=identity_sha(entry),
        official_receipts=official,
        expected_official_receipt_shas=[identity_sha(r) for r in official],
        expected_history_sha=history.audit["raw_rows_sha"],
        day=DAY,
        cutoff=CUTOFF,
        policy=POLICY,
    )


@pytest.fixture
def frozen(tmp_path, monkeypatch, projection):
    reg = {
        "source_contract_version": P.VERSION,
        "source_contract_sha": P.CONTRACT_SHA,
        "artifact_root": str(tmp_path / "fits"),
        "rows_file_sha": "e" * 64,
        "runtime": {"test": "frozen"},
    }
    reg["registration_sha"] = identity_sha(reg)
    regpath = tmp_path / "registration.json"
    regfilesha = save(regpath, reg)
    called = []

    def validate(path):
        assert Path(path) == regpath
        called.append("registration")
        return copy.deepcopy(reg)

    monkeypatch.setattr(P.runner, "validate_registration", validate)
    pins = {}
    index = 0
    for head, count in P.SEEDS.items():
        pins[head] = []
        for seed in range(1, count + 1):
            index += 1
            job = {"year": 2026, "head": head, "seed": seed}
            output = Path(f"attempts/{index}/fit")
            directory = Path(reg["artifact_root"]) / output
            numeric, cats = P.runner.features_for(head)
            features = numeric + cats
            values = {
                "features": features,
                "iterations": 300,
                "probability": {"win77": 0.2, "win100": 0.3, "top2": 0.4, "top3": 0.6}[head]
                + seed / 10000,
            }
            modelsha = save(directory / "model.txt", values)
            predsha = save(
                directory / "predictions.parquet", {"synthetic": "not read by inference"}
            )
            manifest = {
                "schema_version": "source-exclusive180-model-v1",
                "training_rows": 50000,
                "target_rows": 100,
                "native_roundtrip_max_abs_diff": 0.0,
                "source_contract_version": P.VERSION,
                "source_contract_sha": P.CONTRACT_SHA,
                "legacy_mapping_dependency": False,
                "job": job,
                "head": head,
                "year": 2026,
                "seed": seed,
                "registration_sha": reg["registration_sha"],
                "features": features,
                "numeric": numeric,
                "categorical": cats,
                "training_cutoff": "2025-12-31",
                "rounds": 300,
                "smoke": False,
                "runtime": reg["runtime"],
                "params": {**P.runner.FIXED_PARAMS, "seed": seed},
                "model_sha": modelsha,
                "prediction_file_sha": predsha,
                "actual_iterations": 300,
                "cat_maps": {c: {} for c in cats},
                "observed_categories": {c: {} for c in cats},
            }
            manifest["fit_identity"] = identity_sha(
                {
                    "job": job,
                    "registration_sha": reg["registration_sha"],
                    "source_contract_sha": P.CONTRACT_SHA,
                    "rows_file_sha": reg["rows_file_sha"],
                    "smoke": False,
                }
            )
            spec = {
                "features": features,
                "cat_maps": manifest["cat_maps"],
                "head": head,
                "year": 2026,
                "seed": seed,
                "training_cutoff": "2025-12-31",
                "source_contract_sha": P.CONTRACT_SHA,
            }
            manifest["feature_spec_sha"] = save(directory / "feature_spec.json", spec)
            manifest["manifest_sha"] = identity_sha(manifest)
            manifestfilesha = save(directory / "manifest.json", manifest)
            files = {
                str(output / name): P.file_sha(directory / name) for name in P.runner.FIT_FILES
            }
            done = {
                "status": "COMPLETED",
                "job": job,
                "registration_sha": reg["registration_sha"],
                "output": str(output),
                "files": files,
                "model_sha": modelsha,
                "manifest_sha": manifestfilesha,
            }
            done["receipt_sha"] = identity_sha(done)
            pins[head].append(done["receipt_sha"])
            save(
                Path(reg["artifact_root"]) / "completed" / f"{head}/year=2026/seed={seed}.json",
                done,
            )
    quality = {
        "source_contract_version": P.VERSION,
        "source_contract_sha": P.CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "status": "PASS",
        "registration_sha": reg["registration_sha"],
        "heads": {h: "PASS" for h in P.SEEDS},
    }
    qualitypath = tmp_path / "quality.json"
    qualitysha = save(qualitypath, quality)
    activation = {
        "source_contract_version": P.VERSION,
        "source_contract_sha": P.CONTRACT_SHA,
        "legacy_mapping_dependency": False,
        "legacy_model_fallback_allowed": False,
        "status": "ACTIVE",
        "model_year": 2026,
        "serving_from": "2026-11-09",
        "serving_through": "2026-12-31",
        "registration_sha": reg["registration_sha"],
        "quality_file_sha": qualitysha,
        "completed_receipt_shas": pins,
        "history_raw_rows_sha": projection.audit["history_raw_rows_sha"],
        "code_hashes": {p: P.file_sha(p) for p in P.required_code_paths()},
    }
    return {
        "registration_path": regpath,
        "expected_registration_file_sha": regfilesha,
        "quality_path": qualitypath,
        "expected_quality_file_sha": qualitysha,
        "activation": activation,
        "expected_activation_sha": identity_sha(activation),
        "booster_factory": FakeBooster,
        "_reg": reg,
        "_called": called,
    }


def load(frozen):
    return P.load_native_production(**{k: v for k, v in frozen.items() if not k.startswith("_")})


def predict(model, projection, **kwargs):
    return P.predict_native(
        model, projection, clock=lambda: CUTOFF + dt.timedelta(seconds=1), **kwargs
    )


def resign_activation(frozen):
    frozen["expected_activation_sha"] = identity_sha(frozen["activation"])


def change_quality(frozen, head, status):
    path = frozen["quality_path"]
    quality = json.loads(path.read_bytes())
    quality["heads"][head] = status
    frozen["expected_quality_file_sha"] = save(path, quality)
    frozen["activation"]["quality_file_sha"] = frozen["expected_quality_file_sha"]
    resign_activation(frozen)


def test_exact_36_seeds_predict_after_historical_evaluation_limit_without_legacy(
    frozen, projection
):
    model = load(frozen)
    assert frozen["_called"] == ["registration"]
    assert {h: len(s) for h, s in model.heads.items()} == P.SEEDS
    result = predict(model, projection)
    assert result.audit["head"] == "win77" and not result.audit["legacy_model_fallback"]
    assert np.allclose(result.frame.p_raw, 0.2008)
    assert np.allclose(result.frame.p_top2_raw, 0.4002)
    assert np.allclose(result.frame.p_top3_raw, 0.6002)
    assert not np.isclose(result.frame.p_raw.sum(), 1.0)
    assert (
        result.audit["new_fits"]
        == result.audit["requests_sent"]
        == result.audit["business_rows_written"]
        == 0
    )


def test_features_preserve_lags_and_mask_missing_native_person(projection):
    frame = P.build_native_live_features(projection)
    assert frame.loc[frame.horse_number.eq(1), "career_starts"].iloc[0] == 1
    assert frame.loc[frame.horse_number.eq(1), "prev_running_style"].iloc[0] == "2"
    assert set(P.BASELINE_FEATURES) <= set(frame)


@pytest.mark.parametrize("head", ["top2", "top3"])
def test_failed_quality_head_is_hidden_and_never_replaced(frozen, projection, head):
    change_quality(frozen, head, "FAIL")
    result = predict(load(frozen), projection)
    assert result.frame[f"p_{head}_raw"].isna().all()
    assert result.audit["hidden_heads"][head] == "QUALITY_NOT_PASS"


def test_t2m1_proof_missing_with_only_win100_qualified_is_unavailable(frozen, projection):
    change_quality(frozen, "win77", "FAIL")
    with pytest.raises(P.NativeUnavailable, match="NO_AVAILABLE_QUALIFIED_NATIVE_WIN_HEAD"):
        predict(load(frozen), projection)


def test_both_native_win_quality_fail_is_unavailable(frozen):
    change_quality(frozen, "win77", "FAIL")
    change_quality(frozen, "win100", "INSUFFICIENT")
    with pytest.raises(P.NativeUnavailable, match="NO_QUALIFIED_NATIVE_WIN_HEAD"):
        load(frozen)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("activation", "ACTIVATION_CHANGED"),
        ("history", "NATIVE_HISTORY_ACTIVATION_DIFFERS"),
        ("missing_seed", "ACTIVATION_SEED_RECEIPTS_INCOMPLETE"),
        ("source", "NATIVE_SOURCE_CONTRACT_REQUIRED"),
        ("year", "NATIVE_ACTIVATION_NOT_COMPATIBLE"),
    ],
)
def test_activation_source_year_history_and_seed_set_are_bound(frozen, projection, change, reason):
    if change == "activation":
        frozen["activation"]["model_year"] = 2027
    elif change == "history":
        frozen["activation"]["history_raw_rows_sha"] = "0" * 64
    elif change == "missing_seed":
        frozen["activation"]["completed_receipt_shas"]["win77"].pop()
    elif change == "source":
        frozen["activation"]["source_contract_sha"] = "0" * 64
    elif change == "year":
        frozen["activation"]["model_year"] = 2027
    if change != "activation":
        resign_activation(frozen)
    with pytest.raises(P.NativeUnavailable, match=reason):
        model = load(frozen)
        predict(model, projection)


def test_corrupt_frozen_model_is_not_replaced_by_other_native_or_legacy_head(frozen):
    path = Path(frozen["_reg"]["artifact_root"]) / "attempts/1/fit/model.txt"
    path.write_text("changed")
    with pytest.raises(P.NativeUnavailable, match="COMPLETED_ARTIFACT_CHANGED"):
        load(frozen)


def test_inference_source_pin_cannot_change(frozen):
    first = next(iter(frozen["activation"]["code_hashes"]))
    frozen["activation"]["code_hashes"][first] = "0" * 64
    resign_activation(frozen)
    with pytest.raises(P.NativeUnavailable, match="NATIVE_INFERENCE_SOURCE_CHANGED"):
        load(frozen)


def test_place_raw_order_is_hidden_without_clipping_or_normalization(frozen, projection):
    model = load(frozen)
    for item in model.heads["top2"]:
        item.booster.value["probability"] = 0.1
    result = predict(model, projection)
    assert result.frame[["p_top2_raw", "p_top3_raw"]].isna().all().all()
    assert np.allclose(result.frame.p_raw, 0.2008)
    assert result.audit["hidden_heads"][RID] == "RAW_HEAD_ORDER_INVALID"


def test_projection_and_loaded_quality_cannot_be_mutated(frozen, projection):
    model = load(frozen)
    model.quality["heads"]["win77"] = "FAIL"
    with pytest.raises(P.NativeUnavailable, match="LOADED_QUALITY_CHANGED"):
        predict(model, projection)


def test_unverified_additions_select_only_qualified_native77(frozen, projection):
    result = predict(load(frozen), projection, additions={"freeze": "unverified"})
    assert result.audit["head"] == "win77"
    assert result.audit["additional_input"] == "NO_VERIFIED_T2M1_MORNING_SEAL"


def test_verified_extra_frame_uses_all_15_native100_seeds(frozen, projection, monkeypatch):
    model = load(frozen)
    extra = projection.current_rows[P.KEYS].copy()
    for group in ("T2", "M1"):
        for column in P.GROUP_FEATURES[group]:
            extra[column] = None
    monkeypatch.setattr(P, "_additions", lambda *a: (extra, "VERIFIED_T2M1"))
    result = predict(model, projection)
    assert result.audit["head"] == "win100" and np.allclose(result.frame.p_raw, 0.3008)


def test_real_strict_morning_seal_binds_native_field_and_selected_kyi(frozen, projection):
    from horseracing_live.jrdb_shadow_index179 import IndexProofDecision, strict_morning_seal

    from horseracing_training.jrdb_feature_cycle179 import features as F

    frame = projection.current_rows[P.KEYS + ["race_date"]].copy()
    frame["race_date"] = DAY.isoformat()
    extra = [c for g in ("T2", "M1") for c in P.GROUP_FEATURES[g]]
    for c in extra:
        frame[c] = None
    cutoff = F.morning_cutoff(DAY)
    started = cutoff - dt.timedelta(minutes=10)
    completed = cutoff - dt.timedelta(minutes=1)
    builder = F._builder_sha()
    schema = identity_sha(
        {"base_schema": F.SCHEMA_SHA, "groups": ("T2", "M1"), "feature_order": tuple(extra)}
    )
    audit = {"missing_source_id": False, "used_observation_ids": ["synthetic"]}
    source_sha = identity_sha(audit["used_observation_ids"])
    semantic = identity_sha(
        F._freeze_semantic_payload(DAY, cutoff, schema, "point_in_time", frame, builder, source_sha)
    )
    freeze = F.MorningFreeze(
        DAY,
        cutoff,
        completed,
        "point_in_time",
        frame,
        semantic,
        schema,
        audit,
        started,
        True,
        builder,
        source_sha,
    )
    F.validate_morning_freeze(freeze)
    review = "f" * 64
    decisions = []
    for row in frame.itertuples():
        observation = {
            "race_id": row.race_id,
            "horse_id": row.horse_id,
            "horse_number": row.horse_number,
            "race_date": DAY.isoformat(),
            "selected_kyi_member_sha": projection.audit["entry_raw_sha256"]["KYI"],
        }
        ready = cutoff - dt.timedelta(minutes=2)
        proof = identity_sha(
            {"observation": observation, "independent_review_sha": review, "authorized_at": ready}
        )
        decisions.append(IndexProofDecision("AUTHORIZED", "ok", observation, proof, ready, review))
    seal = strict_morning_seal(
        day=DAY,
        started_at=started,
        completed_at=completed,
        frame_sha=native_frame_sha(frame),
        trusted_review_sha=review,
        authorization_decisions=decisions,
    )
    assert seal.status == "SEALED"
    frozen["activation"].update(
        additional_schema_sha=schema, additional_builder_sha=builder, trusted_t2_review_sha=review
    )
    resign_activation(frozen)
    model = load(frozen)
    additions = {"freeze": freeze, "seal": seal.manifest, "authorization_decisions": decisions}
    result = predict(model, projection, additions=additions)
    assert result.audit["head"] == "win100"
    assert np.allclose(result.frame.p_raw, 0.3008)
    additions["seal"] = {**seal.manifest, "frame_sha": "0" * 64}
    assert predict(model, projection, additions=additions).audit["head"] == "win77"


def test_prediction_can_complete_over_30_seconds_after_quote_before_post(frozen, projection):
    model = load(frozen)
    completed = CUTOFF + dt.timedelta(seconds=90)
    calls = iter((CUTOFF, completed))
    result = P.predict_native(model, projection, clock=lambda: next(calls))
    assert dt.datetime.fromisoformat(result.audit["completed_at"]) == completed


def test_prediction_completing_at_post_is_unavailable(frozen, projection):
    model = load(frozen)
    post = dt.datetime.fromisoformat(projection.audit["post_times"][RID])
    calls = iter((CUTOFF, post))
    with pytest.raises(P.NativeUnavailable, match="NATIVE_PREDICTION_OUTSIDE_RACE_WINDOW"):
        P.predict_native(model, projection, clock=lambda: next(calls))


def test_loaded_seed_manifest_and_native_projection_mutations_refuse(frozen, projection):
    model = load(frozen)
    model.heads["win77"][0].manifest["training_cutoff"] = "2026-12-31"
    with pytest.raises(P.NativeUnavailable, match="LOADED_NATIVE_MANIFEST_CHANGED"):
        predict(model, projection)
    model = load(frozen)
    projection.current_rows.iloc[0, projection.current_rows.columns.get_loc("odds")] = 99.0
    with pytest.raises(P.NativeUnavailable, match="NATIVE_LIVE_PROJECTION_NOT_VERIFIED"):
        predict(model, projection)


# --- 210: user-authorized display of a top2 head whose registered quality gate says FAIL ---


def authorize_top2(frozen, tmp_path, *, effective_from=DAY, pin=True):
    from horseracing_eval import head_display210 as D

    evidence = tmp_path / "top2-display-evidence.json"
    evidence.write_text("{}")
    quality = json.loads(frozen["quality_path"].read_bytes())
    frozen["activation"][D.KEY] = D.build(
        frozen["activation"], quality, authorized_on=dt.date(2026, 11, 20),
        effective_from=effective_from, evidence_path=evidence,
    )
    if pin:
        frozen["activation"]["code_hashes"][str(Path(D.__file__).resolve())] = P.file_sha(D.__file__)
    resign_activation(frozen)
    return frozen["activation"][D.KEY]


def test_user_authorized_failed_top2_is_computed_and_recorded(frozen, projection, tmp_path):
    change_quality(frozen, "top2", "FAIL")
    before = predict(load(frozen), projection)
    record = authorize_top2(frozen, tmp_path)
    after = predict(load(frozen), projection)
    assert before.frame.p_top2_raw.isna().all() and "head_display" not in before.audit
    assert np.allclose(after.frame.p_top2_raw, 0.4002)
    for column in ("p_raw", "p_top3_raw"):
        assert after.frame[column].to_numpy().tobytes() == before.frame[column].to_numpy().tobytes()
    assert after.audit["hidden_heads"] == {}
    assert after.audit["head_display"] == {
        "top2": {
            "basis": "USER_CHOSE_DISPLAY_WHILE_REGISTERED_QUALITY_GATE_FAILS",
            "authorization_sha": record["authorization_sha"],
        }
    }
    assert load(frozen).quality["heads"]["top2"] == "FAIL"


@pytest.mark.parametrize("authorized", [False, True])
def test_authorized_top2_is_computed_after_the_last_clock_read(
    frozen, projection, tmp_path, monkeypatch, authorized
):
    """Its inference time must not reach any clock-dependent win choice (T-60 head, blend weight)."""
    change_quality(frozen, "top2", "FAIL")
    if authorized:
        authorize_top2(frozen, tmp_path)
    model = load(frozen)
    events, mean = [], P._mean

    def recording_mean(seeds, rows):
        events.append("top2" if seeds is model.heads["top2"] else "other")
        return mean(seeds, rows)

    def clock():
        events.append("clock")
        return dt.datetime.fromisoformat(projection.audit["cutoff"]) + dt.timedelta(seconds=1)

    monkeypatch.setattr(P, "_mean", recording_mean)
    result = P.predict_native(model, projection, clock=clock)
    last_clock = len(events) - 1 - events[::-1].index("clock")
    assert events.count("top2") == int(authorized)
    assert "top2" not in events[: last_clock + 1]
    # Everything up to the last clock read is the same sequence with or without the authorization.
    assert events[: last_clock + 1] == [e for e in events if e != "top2"][: last_clock + 1]
    assert result.frame.p_top2_raw.notna().all() == authorized


def test_authorization_does_not_release_another_failed_head(frozen, projection, tmp_path):
    change_quality(frozen, "top2", "FAIL")
    change_quality(frozen, "top3", "FAIL")
    authorize_top2(frozen, tmp_path)
    result = predict(load(frozen), projection)
    assert result.frame.p_top3_raw.isna().all() and result.frame.p_top2_raw.notna().all()
    assert result.audit["hidden_heads"] == {"top3": "QUALITY_NOT_PASS"}


def test_authorization_before_its_effective_day_keeps_top2_hidden(frozen, projection, tmp_path):
    change_quality(frozen, "top2", "FAIL")
    authorize_top2(frozen, tmp_path, effective_from=DAY + dt.timedelta(days=1))
    result = predict(load(frozen), projection)
    assert result.frame.p_top2_raw.isna().all()
    assert result.audit["hidden_heads"] == {"top2": "QUALITY_NOT_PASS"}
    assert "head_display" not in result.audit


def test_authorization_aimed_at_another_quality_file_keeps_top2_hidden(frozen, projection, tmp_path):
    change_quality(frozen, "top2", "FAIL")
    authorize_top2(frozen, tmp_path)
    change_quality(frozen, "win100", "FAIL")  # a different quality file than the one authorized
    result = predict(load(frozen), projection)
    assert result.frame.p_top2_raw.isna().all()
    assert result.audit["hidden_heads"] == {"top2": "QUALITY_NOT_PASS"}


def test_authorization_needs_its_contract_module_pinned(frozen, tmp_path):
    change_quality(frozen, "top2", "FAIL")
    authorize_top2(frozen, tmp_path, pin=False)
    with pytest.raises(P.NativeUnavailable, match="NATIVE_INFERENCE_SOURCE_PINS_MISSING"):
        load(frozen)


@pytest.mark.parametrize("top2", [0.1, 0.9])  # below the win value, above top3
def test_authorized_top2_breaking_the_order_is_withheld_alone(frozen, projection, tmp_path, top2):
    """The head that passed its gate keeps exactly the value it showed without the authorization."""
    change_quality(frozen, "top2", "FAIL")
    before = predict(load(frozen), projection)
    authorize_top2(frozen, tmp_path)
    model = load(frozen)
    for item in model.heads["top2"]:
        item.booster.value["probability"] = top2
    result = predict(model, projection)
    assert result.frame.p_top2_raw.isna().all()
    for column in ("p_raw", "p_top3_raw"):
        assert result.frame[column].to_numpy().tobytes() == before.frame[column].to_numpy().tobytes()
    assert before.frame.p_top3_raw.notna().all()
    assert result.audit["hidden_heads"] == {RID: "AUTHORIZED_HEAD_ORDER_INVALID"}
    assert set(result.audit["head_display"]) == {"top2"}


def test_authorized_top2_does_not_rescue_a_passed_head_that_breaks_the_order(
    frozen, projection, tmp_path
):
    change_quality(frozen, "top2", "FAIL")
    authorize_top2(frozen, tmp_path)
    model = load(frozen)
    for item in model.heads["top3"]:
        item.booster.value["probability"] = 0.1  # top3 below the win value: the old rule applies
    result = predict(model, projection)
    assert result.frame[["p_top2_raw", "p_top3_raw"]].isna().all().all()
    assert np.allclose(result.frame.p_raw, 0.2008)
    assert result.audit["hidden_heads"][RID] == "RAW_HEAD_ORDER_INVALID"
