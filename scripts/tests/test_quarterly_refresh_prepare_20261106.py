"""Immutable parent evidence, exact copy bits and quarter routing graph checks."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "roi_explore/quarterly_refresh_20261106/prepare.py"
spec = importlib.util.spec_from_file_location("quarterly_refresh_prepare_test", PATH)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def rows():
    result = []
    for index, day in enumerate(("2018-12-31", "2019-01-01", "2019-03-31", "2019-04-01", "2019-07-01", "2019-10-01", "2020-01-01")):
        for horse in range(2):
            result.append({"race_id": f"{index+1:012}", "horse_id": f"h{index}_{horse}", "horse_number": horse+1,
                "race_date": day, "year": int(day[:4]), "won": horse == 0, "odds": 2.+horse, "field_size": 2})
    return pd.DataFrame(result)


def test_each_long_row_routes_once_to_own_quarter_and_q1_reuses_annual():
    data = rows()
    route = P.routing_long(data)
    pd.testing.assert_frame_equal(route[P.KEYS + ["race_date", "year"]], data.iloc[2:][P.KEYS + ["race_date", "year"]].reset_index(drop=True))
    assert not route.duplicated(P.KEYS).any()
    assert route.model_cutoff.tolist() == ["2019-01-01"] * 4 + ["2019-04-01"] * 2 + ["2019-07-01"] * 2 + ["2019-10-01"] * 2 + ["2020-01-01"] * 2
    assert route.loc[route.reuse_annual, "schedule_role"].eq(P.ANNUAL_ROLE).all()
    assert route.loc[~route.reuse_annual, "schedule_role"].eq(P.MAIN_ROLE).all()


def test_frozen_july_replay_does_not_switch_to_october_model():
    data = rows().iloc[-4:].reset_index(drop=True)
    data["race_date"], data["year"] = ["2026-08-02"] * 2 + ["2026-10-31"] * 2, 2026
    route = P.routing_replay(data)
    assert route.model_cutoff.eq("2026-07-01").all()
    assert route.schedule_role.eq(P.REPLAY_ROLE).all()
    assert not route.reuse_annual.any()
    pd.testing.assert_frame_equal(route[P.KEYS + ["race_date", "year"]], data[P.KEYS + ["race_date", "year"]])
    with pytest.raises(ValueError, match="predates"):
        P.routing_replay(data.assign(race_date="2026-06-30"))


def test_route_roundtrip_graph_sha_and_create_exclusive(tmp_path):
    graph = P.routing_long(rows())
    path = tmp_path / "route.parquet"
    P.save(path, graph)
    P.assert_original_unchanged(graph, pd.read_parquet(path))
    digest = P.sha(path)
    assert digest == P.sha(path)
    with pytest.raises(FileExistsError):
        P.save(path, graph)
    P.write(tmp_path / "manifest.json", {path.name: digest})
    assert P.read(tmp_path / "manifest.json") == {path.name: digest}
    with pytest.raises(FileExistsError):
        P.write(tmp_path / "manifest.json", {})


def test_schedule_has_strict_train_date_and_target_own_quarter(monkeypatch):
    monkeypatch.setattr(P.M, "ANNUAL_CUTOFFS", ("2019-01-01",))
    monkeypatch.setattr(P.M, "MAIN_CUTOFFS", ("2019-04-01",))
    monkeypatch.setattr(P.M, "REPLAY_CUTOFF", "2019-07-01")
    monkeypatch.setattr(P.M, "CUTOFFS", ("2019-04-01", "2019-07-01"))
    frame = rows()
    schedule = P.cutoff_schedule(frame, {"judged389": frame.iloc[-4:-2], "nearpost21": frame.iloc[-2:]})
    april = schedule["cutoffs"]["2019-04-01"]
    assert april["train"]["max_date"] == "2019-03-31"
    assert april["target"]["min_date"] == april["target"]["max_date"] == "2019-04-01"
    assert april["train"]["rows"] == 6 and april["target"]["rows"] == 2
    assert schedule["cutoffs"]["2019-01-01"]["reuse_annual"]
    assert schedule["cutoffs"]["2019-07-01"]["target"]["rows"] == 4
    assert not schedule["october2026_update_verified"]


def parent_fixture(tmp_path, monkeypatch):
    parent = tmp_path / "V"
    parent.mkdir()
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "V", parent)
    monkeypatch.setattr(P.M, "ROOT", tmp_path)
    (tmp_path / "source.py").write_text("source")
    (tmp_path / "output.dat").write_text("output")
    (parent / "frozen.py").write_text("frozen")
    (parent / "prepared.parquet").write_text("immutable")
    P.write(parent / "protocol.json", {"input_and_source_sha256": {"source.py": P.sha(tmp_path / "source.py")}})
    P.write(parent / "protocol-sha256.json", {"sha256": P.sha(parent / "protocol.json")})
    P.write(parent / "completion-output-sha256.json", {"output.dat": P.sha(tmp_path / "output.dat")})
    P.write(parent / "frozen-source-sha256.json", {"frozen.py": P.sha(parent / "frozen.py")})
    P.write(parent / "input-summary.json", {"status": "PASS", "observations": 747430,
        "cohorts": {key: {"rows": rows, "races": races} for key, (_, rows, races) in P.COHORTS.items()},
        "prepared_sha256": {"prepared.parquet": P.sha(parent / "prepared.parquet")}})
    P.write(parent / "completion-validation.json", {"status": "PASS", "independent_preflight": "PASS", "independent_full": "PASS",
        "saved_body_selfcheck": "PASS", "protocol_sha256": P.sha(parent / "protocol.json"),
        "can_adopt": False, "eligible_for_verdict": False, "saved_control_bodies": 48})
    return parent


@pytest.mark.parametrize("change", ["source", "output", "frozen", "prepared", "independent", "controlcount"])
def test_parent_evidence_rejects_changed_material_source_or_receipt(tmp_path, monkeypatch, change):
    parent = parent_fixture(tmp_path, monkeypatch)
    assert P.parent_evidence()
    if change in ("source", "output"):
        (tmp_path / ("source.py" if change == "source" else "output.dat")).write_text("changed")
    elif change in ("frozen", "prepared"):
        (parent / ("frozen.py" if change == "frozen" else "prepared.parquet")).write_text("changed")
    else:
        path = parent / "completion-validation.json"
        document = P.read(path)
        document["independent_full" if change == "independent" else "saved_control_bodies"] = "FAIL" if change == "independent" else 47
        path.unlink()
        P.write(path, document)
    with pytest.raises(ValueError, match="changed|differs"):
        P.parent_evidence()


def test_manifest_cannot_escape_root_or_accept_bad_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(P.M, "ROOT", tmp_path)
    path = tmp_path / "fixed.txt"
    path.write_text("fixed")
    P.verify_mapping({path.name: P.sha(path)}, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        P.verify_mapping({path.name: "0" * 64}, tmp_path)
    with pytest.raises(ValueError, match="changed"):
        P.verify_mapping({"../escape.txt": "0" * 64}, tmp_path)


def test_numeric_bit_check_detects_signed_zero_drift():
    with pytest.raises(ValueError, match="bits"):
        P.assert_original_unchanged(pd.DataFrame({"value": [-0., np.nan]}), pd.DataFrame({"value": [0., np.nan]}))


def test_replay_validates_official_winner_and_preserves_placeholder_won():
    data = rows().iloc[:2].copy()
    data["won"] = False
    data["y_win"], data["payout_yen"] = [1, 0], [250., 0.]
    before = data.copy()
    P.validate_replay(data)
    P.assert_original_unchanged(before, data)
    with pytest.raises(ValueError, match="teacher"):
        P.validate_replay(data.assign(y_win=[0, 1]))
    with pytest.raises(ValueError, match="teacher"):
        P.validate_replay(data.assign(payout_yen=[np.nan, 0.]))
    with pytest.raises(ValueError, match="field_size"):
        P.validate_replay(data.iloc[:1])
