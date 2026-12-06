"""The adopted series is whole-race, input-bound, and never relabels the V5 fallback."""

import ast
import copy
import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from horseracing_eval import jrdb_adoption179 as C

from horseracing_api.jrdb_adoption179 import select_rows
from horseracing_api.market_ev import build_market_ev, build_market_ev_day

DAY = dt.date(2026, 11, 21)
RID = "202605050101"
OP = "a" * 64
NOW = dt.datetime(2026, 11, 21, 1, tzinfo=dt.UTC)
EARLY = "2026-11-20T23:50:00+00:00"


def write(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))
    return path


def sign(body, key):
    body[key] = C.digest({k: v for k, v in body.items() if k != key})
    return body


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    activation_path = tmp_path / "config/jrdb-production179.json"
    monkeypatch.setattr(C, "DEFAULT_ACTIVATION", activation_path)
    root = tmp_path / "artifacts/jrdb-feature-cycle179"
    runtime = write(root / "runtime.json", {"operational_registration_sha": OP})
    model = write(root / "ensemble_2026.json", {"year": 2026, "version": C.VERSION})
    activation = sign(
        {
            "schema_version": 1,
            "enabled": True,
            "version": C.VERSION,
            "fallback_version": C.FALLBACK_VERSION,
            "authorization": {"basis": "USER_EXPLICIT_EXCEPTION"},
            "runtime_path": str(runtime),
            "runtime_file_sha": C._sha(runtime),
            "runtime_registration_sha": OP,
            "model_manifest_path": str(model),
            "model_manifest_sha": C._sha(model),
        },
        "activation_sha",
    )
    write(activation_path, activation)
    rows = [
        SimpleNamespace(
            race_id=RID,
            horse_id=f"H{n}",
            horse_number=n,
            model_version=C.VERSION,
            run_id="candidate-run",
            computed_at=NOW,
            win_prob=Decimal(str(p)),
            odds_used=Decimal(str(odds)),
            expected_return=Decimal(str(p)) * Decimal(str(odds)),
            booster="ensemble_2026.json",
            booster_sha256=activation["model_manifest_sha"],
            odds_observed_at=NOW,
            result_pending_at_compute=True,
            logic_version="jrdb179",
        )
        for n, p, odds in ((1, 0.3, 3), (2, 0.2, 6))
    ]
    fallback = copy.deepcopy(rows)
    for row in fallback:
        row.model_version = C.FALLBACK_VERSION
        row.run_id = "baseline-run"
    bridge = write(
        root / "identity.json", {"bridge_sha": "bridge-proof", "model_field": C.field_keys(rows)}
    )
    manifest = {
        "status": "SEALED_ORIGINAL_INPUT",
        "day": DAY.isoformat(),
        "operational_registration_sha": OP,
        "observed_base_at": EARLY,
        "input_artifacts_durable_at": EARLY,
        "identity_bridges": {
            RID: {"path": str(bridge), "file_sha": C._sha(bridge), "bridge_sha": "bridge-proof"}
        },
    }
    for name in ("base", "core_freeze", "strict_seal", "index_authorizations", "capture", "decode"):
        path = write(root / f"{name}.json", {"fixture": name})
        manifest[name + "_path"] = str(path)
        manifest[name + "_file_sha"] = C._sha(path)
    path = write(root / "input/qualified-input.json", sign(manifest, "input_seal_sha"))
    witness = write(
        path.parent / "completion-witness.json",
        {
            "input_seal_sha": manifest["input_seal_sha"],
            "input_manifest_file_sha": C._sha(path),
            "input_manifest_durable_at": EARLY,
            "operational_registration_sha": OP,
        },
    )
    receipt = sign(
        {
            "schema_version": 1,
            "race_date": DAY.isoformat(),
            "activation_sha": activation["activation_sha"],
            "runtime_registration_sha": OP,
            "input_manifest": str(path),
            "input_manifest_file_sha": C._sha(path),
            "input_seal_sha": manifest["input_seal_sha"],
            "completion_witness_sha": C._sha(witness),
            "binding": C.binding(rows),
            "baseline_binding": C.binding(fallback),
            "field_keys": C.field_keys(rows),
        },
        "receipt_sha",
    )
    write(C.receipt_path(RID), receipt)
    return SimpleNamespace(
        root=root,
        rows=rows,
        fallback=fallback,
        activation=activation,
        activation_path=activation_path,
        receipt=receipt,
        manifest=manifest,
        input_path=path,
        witness=witness,
        current={r.horse_id: r.odds_used for r in rows},
    )


def test_validated_input_selects_actual_candidate_and_no_old_mix_or_heads(bundle):
    assert C.load_activation() == bundle.activation
    assert C.validate_receipt(bundle.rows, bundle.activation, bundle.fallback)
    selected, info = select_rows(bundle.rows, bundle.fallback, bundle.current, bundle.activation)
    assert selected == bundle.rows
    assert info["status"] == "adopted" and info["effective_model_version"] == C.VERSION
    response = build_market_ev(RID, selected, bundle.current, race_date=DAY)
    assert response.model_version == C.VERSION
    assert response.mix.status == "unavailable" and response.mix.reason == "model_mismatch"
    assert all(h.top2_prob is None and h.top3_prob is None for h in response.horses)
    assert [h.expected_return for h in response.horses] == [0.9, 1.2]


@pytest.mark.parametrize(
    "change",
    [
        "run",
        "probability",
        "odds",
        "model",
        "field",
        "booster",
        "return",
        "observed",
        "pending",
        "logic",
    ],
)
def test_changed_current_candidate_falls_back_without_relabel(bundle, change):
    rows = copy.deepcopy(bundle.rows)
    if change == "run":
        rows[0].run_id = "other"
    elif change == "probability":
        rows[0].win_prob = Decimal(".5")
    elif change == "odds":
        rows[0].odds_used = Decimal("4")
    elif change == "model":
        rows[0].model_version = C.FALLBACK_VERSION
    elif change == "field":
        rows.pop()
    elif change == "booster":
        rows[0].booster_sha256 = "b" * 64
    elif change == "observed":
        rows[0].odds_observed_at += dt.timedelta(seconds=1)
    elif change == "pending":
        rows[0].result_pending_at_compute = False
    elif change == "logic":
        rows[0].logic_version = "other-model-logic"
    else:
        rows[0].expected_return = Decimal("123")
    selected, info = select_rows(rows, bundle.fallback, bundle.current, bundle.activation)
    assert selected == bundle.fallback
    assert info["status"] == "fallback" and info["effective_model_version"] == C.FALLBACK_VERSION


def test_new_baseline_run_invalidates_old_candidate(bundle):
    baseline = copy.deepcopy(bundle.fallback)
    for row in baseline:
        row.run_id = "newer-baseline"
    assert not C.validate_receipt(bundle.rows, bundle.activation, baseline)
    selected, info = select_rows(bundle.rows, baseline, bundle.current, bundle.activation)
    assert selected == baseline and info["status"] == "fallback"


@pytest.mark.parametrize("change", ["seal", "witness", "bridge", "source"])
def test_changed_sealed_source_cannot_serve_candidate(bundle, change):
    paths = {
        "seal": bundle.input_path,
        "witness": bundle.witness,
        "bridge": Path(bundle.manifest["identity_bridges"][RID]["path"]),
        "source": Path(bundle.manifest["capture_path"]),
    }
    paths[change].write_text('{"changed":true}')
    assert not C.validate_receipt(bundle.rows, bundle.activation, bundle.fallback)


def test_even_resigned_late_witness_is_refused(bundle):
    witness = json.loads(bundle.witness.read_text())
    witness["input_manifest_durable_at"] = "2026-11-21T00:00:01+00:00"
    write(bundle.witness, witness)
    receipt = bundle.receipt
    receipt["completion_witness_sha"] = C._sha(bundle.witness)
    write(C.receipt_path(RID), sign(receipt, "receipt_sha"))
    assert not C.validate_receipt(bundle.rows, bundle.activation, bundle.fallback)


def test_current_started_field_change_refuses_candidate(bundle):
    current = {**bundle.current, "H3": Decimal("5")}
    selected, info = select_rows(bundle.rows, bundle.fallback, current, bundle.activation)
    assert selected == bundle.fallback and info["status"] == "fallback"


@pytest.mark.parametrize(
    "change", ["disabled", "runtime", "manifest", "authorization", "null_authorization", "digest"]
)
def test_invalid_activation_keeps_v5(bundle, change):
    activation = dict(bundle.activation)
    if change == "disabled":
        activation["enabled"] = False
    elif change == "runtime":
        Path(activation["runtime_path"]).write_text('{"changed":true}')
    elif change == "manifest":
        Path(activation["model_manifest_path"]).write_text('{"changed":true}')
    elif change == "authorization":
        activation["authorization"] = {"basis": "automatic"}
    elif change == "null_authorization":
        activation["authorization"] = None
    else:
        activation["activation_sha"] = "0" * 64
    write(bundle.activation_path, activation)
    assert C.load_activation() is None
    selected, info = select_rows(bundle.rows, bundle.fallback, bundle.current, C.load_activation())
    assert selected == bundle.fallback and info is None


def test_symlink_receipt_is_refused(bundle):
    path = C.receipt_path(RID)
    saved = path.with_suffix(".saved")
    path.rename(saved)
    path.symlink_to(saved)
    assert not C.validate_receipt(bundle.rows, bundle.activation, bundle.fallback)


def test_adopted_day_has_preferred_header_and_actual_item_model(bundle):
    race = SimpleNamespace(
        race_id=RID, race_date=DAY, venue_code="05", race_number=1, post_time=NOW
    )
    _, info = select_rows([], bundle.fallback, bundle.current, bundle.activation)
    response = build_market_ev_day(
        date=DAY,
        races=[race],
        rows_by_race={RID: bundle.fallback},
        started_odds_by_race={RID: bundle.current},
        race_ids_with_results=set(),
        preferred_model_version=C.VERSION,
        adoption_by_race={RID: info},
    )
    assert response.model_version == C.VERSION
    assert response.items[0].model_version == C.FALLBACK_VERSION
    assert response.items[0].adoption.status == "fallback"
    assert response.n_computed == response.n_available == 1


def test_api_contract_has_no_ml_or_training_imports():
    for path in (
        Path(C.__file__),
        Path(__file__).parents[2] / "src/horseracing_api/jrdb_adoption179.py",
    ):
        tree = ast.parse(path.read_text())
        imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        assert not any(
            name.startswith(
                ("horseracing_training", "horseracing_live", "pandas", "numpy", "lightgbm")
            )
            for name in imports
        )


def route_fixture(bundle, monkeypatch):
    from horseracing_api.routers import market_ev as router

    race = SimpleNamespace(
        race_id=RID,
        race_date=DAY,
        venue_code="05",
        race_number=1,
        post_time=NOW + dt.timedelta(minutes=3),
    )
    monkeypatch.setattr(C, "load_activation", lambda: bundle.activation)
    monkeypatch.setattr(router, "get_race", lambda session, rid: race)
    monkeypatch.setattr(
        router,
        "market_ev_rows",
        lambda session, rid, *, model_version: (
            bundle.rows if model_version == C.VERSION else bundle.fallback
        ),
    )
    monkeypatch.setattr(router, "started_win_odds_by_horse", lambda session, rid: bundle.current)
    monkeypatch.setattr(
        router.independent_heads,
        "read_record",
        lambda *args: router.independent_heads.unavailable("model_mismatch"),
    )
    monkeypatch.setattr(router, "races_on_date", lambda session, day: [race])
    monkeypatch.setattr(
        router,
        "market_ev_rows_for_races",
        lambda session, ids, *, model_version: (
            bundle.rows if model_version == C.VERSION else bundle.fallback
        ),
    )
    monkeypatch.setattr(
        router, "started_win_odds_by_race", lambda session, ids: {RID: bundle.current}
    )
    monkeypatch.setattr(router, "race_ids_with_results", lambda session, ids: set())
    return router


def test_race_and_day_routes_use_identical_effective_series(bundle, monkeypatch):
    router = route_fixture(bundle, monkeypatch)
    race = router.race_market_ev(RID, session=object())
    day = router.market_ev_day(DAY, session=object())
    assert race.model_version == day.items[0].model_version == C.VERSION
    assert race.adoption.status == day.items[0].adoption.status == "adopted"
    assert race.independent_heads.status == "unavailable"
    assert race.mix.status == "unavailable"


def test_stale_baseline_routes_return_v5_with_visible_fallback_reason(bundle, monkeypatch):
    router = route_fixture(bundle, monkeypatch)
    for row in bundle.fallback:
        row.run_id = "baseline-updated"
    race = router.race_market_ev(RID, session=object())
    day = router.market_ev_day(DAY, session=object())
    assert race.model_version == day.items[0].model_version == C.FALLBACK_VERSION
    assert race.adoption.status == day.items[0].adoption.status == "fallback"
    assert race.adoption.reason == "qualified_input_unavailable"


def test_inactive_route_response_has_no_new_null_metadata(bundle, monkeypatch):
    router = route_fixture(bundle, monkeypatch)
    monkeypatch.setattr(C, "load_activation", lambda: None)
    race = router.race_market_ev(RID, session=object())
    day = router.market_ev_day(DAY, session=object())
    assert "adoption" not in race.model_dump(mode="json")
    assert "adoption" not in day.items[0].model_dump(mode="json")
    assert "model_version" not in day.items[0].model_dump(mode="json")
    assert race.model_version == day.model_version == C.FALLBACK_VERSION


def test_old_prospective_statistics_keep_their_v5_series(bundle, monkeypatch):
    from horseracing_api.routers import market_ev as router

    versions = []
    monkeypatch.setattr(
        router,
        "market_ev_rows_since",
        lambda session, **kwargs: versions.append(kwargs["model_version"]) or [],
    )
    for name in ("entries_for_races", "race_results_for_races", "official_win_payouts_for_races"):
        monkeypatch.setattr(router, name, lambda *args: [])
    response = router.market_ev_prospective(session=object())
    assert versions == [C.FALLBACK_VERSION]
    assert response.model_version == C.FALLBACK_VERSION
