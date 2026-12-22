"""Artifact loader parity and stale-writer publication protection."""

import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import independent_heads as contract

from horseracing_training import independent_heads as heads


def test_stale_writer_cannot_replace_newer_cache(tmp_path, monkeypatch):
    expected = {"race_id": "202611150511", "winner_model_version": "v5", "token": "old"}
    current = {**expected, "token": "new"}
    path = tmp_path / "202611150511.json"
    contract.atomic_write(path, {"new": True})
    monkeypatch.setattr(heads, "_stored_rows", lambda *_: [object()])
    monkeypatch.setattr(contract, "binding", lambda _: current)
    assert not heads.publish_record(None, {"old": True}, expected, cache=tmp_path)
    assert path.read_text().strip() == '{"new":true}'
    current["token"] = "old"
    assert heads.publish_record(None, {"old": True}, expected, cache=tmp_path)
    assert path.read_text().strip() == '{"old":true}'


def test_native_heads_exactly_reproduce_frozen_research_predictions():
    root = contract.ROOT / "artifacts/roi-place-separate-20261115"
    source = root / "prepared-nearpost21.parquet"
    if not source.exists():
        pytest.skip("local frozen training artifacts unavailable")
    frame = pd.read_parquet(source)
    model = heads.DisplayHeadsModel()
    actual = model.predict(frame)
    expected = pd.read_parquet(root / "nearpost21-predictions.parquet")
    joined = actual.merge(
        expected, on=["race_id", "horse_id", "horse_number"], validate="one_to_one"
    )
    assert len(joined) == 265
    for head in ("top2", "top3"):
        assert np.array_equal(joined[head + "_prob"], joined["candidate_" + head])
    # A cache hit rechecks bytes; corrupt identity is rejected even after model loading.
    model.activation["years"]["2026"]["top2"]["members"][0]["model_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checksum"):
        model.predict(frame.iloc[:1])


def test_unsupported_year_never_uses_latest_model():
    model = heads.DisplayHeadsModel()
    with pytest.raises(ValueError, match="unsupported_year"):
        model._load(2027, "top2")


def test_backfill_requires_explicit_bounded_races_and_no_database_mutation():
    session = SimpleNamespace()  # Any DB access would fail; validation precedes reads.
    for race_ids in ([], ["bad"], ["202611150511"] * 37):
        with pytest.raises(ValueError, match="explicit"):
            heads.backfill_existing(session, race_ids)
    result = heads.backfill_existing(session, ["202611150511"])
    assert result["written"] == result["winner_rows_rewritten"] == 0
    assert result["skipped"] == [
        {"race_id": "202611150511", "reason": "original_features_unavailable"}
    ]


def test_feature_identity_tracks_all_77_shared_inputs_but_not_labels():
    columns = [f"f{i}" for i in range(77)]
    row = {column: 1.25 for column in columns}
    frame = pd.DataFrame(
        [
            {
                **row,
                "race_id": "202611150511",
                "horse_id": "H1",
                "horse_number": 1,
                "race_date": "2026-11-15",
                "y_top2": 0,
            }
        ]
    )
    original = heads.feature_digest(frame, columns)
    frame.loc[0, "y_top2"] = 1
    assert heads.feature_digest(frame, columns) == original
    frame.loc[0, "f76"] = np.nextafter(1.25, 2.0)
    assert heads.feature_digest(frame, columns) != original


def test_same_compute_publication_roundtrip_and_unsupported_race_isolated(tmp_path, monkeypatch):
    root = contract.ROOT / "artifacts/roi-place-separate-20261115"
    if not (root / "prepared-nearpost21.parquet").exists():
        pytest.skip("local frozen training artifacts unavailable")
    frame = pd.read_parquet(root / "prepared-nearpost21.parquet")
    frame = frame.loc[frame.race_id.eq(frame.race_id.iloc[0])].copy()
    frozen = pd.read_parquet(root / "nearpost21-predictions.parquet")
    frozen = frozen.loc[frozen.race_id.eq(frame.race_id.iloc[0])]
    winner_prob = dict(zip(frozen.horse_id, frozen.p_win, strict=True))
    model = heads.DisplayHeadsModel()
    version = model.activation["winner_model_version"]
    current = {
        str(frame.race_id.iloc[0]): [
            SimpleNamespace(
                race_id=str(row.race_id),
                horse_id=str(row.horse_id),
                horse_number=int(row.horse_number),
                model_version=version,
                run_id="current-run",
                computed_at=dt.datetime(2026, 11, 15, tzinfo=dt.UTC),
                win_prob=winner_prob[row.horse_id],
                odds_used=float(row.odds),
                booster="ensemble_2026.json",
                booster_sha256="a" * 64,
            )
            for row in frame.itertuples()
        ]
    }
    future = frame.copy()
    future["race_id"] = "202711150511"
    future["race_date"] = "2027-11-15"
    current["202711150511"] = [
        SimpleNamespace(**{**vars(row), "race_id": "202711150511"})
        for row in next(iter(current.values()))
    ]
    monkeypatch.setattr(heads, "_stored_rows", lambda session, race, version: current[race])
    shared = pd.concat([frame, future], ignore_index=True)
    result = heads.publish_for_computation(
        None,
        shared,
        shared[["race_id", "horse_id"]],
        model_version=version,
        run_id="current-run",
        cache=tmp_path,
    )
    assert result["written"] == 1
    assert result["skipped"] == [{"race_id": "202711150511", "reason": "unsupported_year"}]
    race = str(frame.race_id.iloc[0])
    day = pd.Timestamp(frame.race_date.iloc[0]).date()
    read = contract.read_record(race, current[race], day, cache=tmp_path)
    assert read["info"]["status"] in {"available", "partial"}
    assert len(read["horses"]) == len(frame)
    assert not (tmp_path / "202711150511.json").exists()
