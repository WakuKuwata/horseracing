"""The actual manual CLI stages, with a synthetic dataset and fake fit backend.

No network, database connection, production artifact or real booster is used.
Coverage/period gates are exercised separately: this tiny frozen registration
tests orchestration, prediction accounting and exploratory union semantics.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from horseracing_training.jrdb_feature_cycle179 import cli, model, runner
from horseracing_training.jrdb_feature_cycle179.features import GROUP_FEATURES
from horseracing_training.jrdb_feature_cycle179.records import canonical_frame_sha, identity_sha
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore


def test_actual_cli_screen_confirm_union_and_score_with_no_real_fits(tmp_path, monkeypatch, capsys):
    store = ArtifactStore(tmp_path / "artifacts")
    rows = pd.DataFrame({column: [1.0] * 8 for column in model.BASELINE_NUM})
    for column in model.BASELINE_CAT:
        rows[column] = "known"
    rows["race_id"] = (
        ["201805010101"] * 2 + ["201905010101"] * 2 + ["201905010102"] * 2 + ["201905010201"] * 2
    )
    rows["horse_id"] = list("ABCDEFGH")
    rows["horse_number"] = [1, 2] * 4
    rows["race_date"] = ["2018-01-01"] * 2 + ["2019-01-05"] * 4 + ["2019-01-06"] * 2
    rows["year"] = [2018] * 2 + [2019] * 6
    rows["field_size"] = 2
    rows["odds"] = 3.0
    rows["track_type"] = "芝"
    for group in ("T1", "E1"):
        for column in GROUP_FEATURES[group]:
            rows[column] = 1.0
    labels = rows[["race_id", "horse_id", "horse_number", "race_date", "year"]].copy()
    labels["won"] = [1.0, 0.0] * 4
    labels["complete_results"] = True
    labels["eligible_nll"] = True
    labels["official_payout_yen"] = [200.0, None] * 4
    store.write_parquet("rows.parquet", rows)
    store.write_parquet("labels.parquet", labels)
    dataset = {
        "status": "READY",
        "mode": "historical_revised",
        "years": [2019],
        "ready_groups": ["T1", "E1"],
        "rows_path": "rows.parquet",
        "labels_path": "labels.parquet",
        "rows_sha": canonical_frame_sha(rows),
        "labels_sha": canonical_frame_sha(labels),
        "baseline_feature_contract_sha": "b" * 64,
    }
    store.write_json("dataset.json", dataset)
    store.write_json("definition.json", {})
    monkeypatch.setattr(cli, "_code_hashes", lambda owner: {"synthetic-source": "a" * 64})
    monkeypatch.setattr(cli, "_runtime", lambda: {"test": "no-real-booster"})
    calls = []

    def fake_fit(arguments, **limits):
        calls.append((arguments["recipe"], arguments["year"], arguments["seed"]))
        target = arguments["target"]
        win_p = {"B179": 0.45, "T1": 0.55, "E1": 0.53, "union-T1-E1": 0.57}[arguments["recipe"]]
        prediction = target[["race_id", "horse_id", "horse_number", "race_date", "year"]].copy()
        offsets = target.race_id.map(
            {rid: i * 0.01 for i, rid in enumerate(sorted(target.race_id.unique()))}
        )
        prediction["p_raw"] = [
            win_p + off if won else 0.75 - win_p - off
            for won, off in zip(target.won, offsets, strict=True)
        ]
        fitted = ArtifactStore(Path(arguments["output"]))
        fitted.write_parquet("predictions.parquet", prediction)
        manifest = {
            "synthetic": True,
            "recipe": arguments["recipe"],
            "year": arguments["year"],
            "seed": arguments["seed"],
        }
        fitted.write_json("manifest.json", manifest)
        fitted.write_bytes("model.txt", b"synthetic-not-a-booster")
        return {"manifest_sha": identity_sha(manifest)}

    monkeypatch.setattr(runner, "run_isolated_fit", fake_fit)

    def invoke(command, *args):
        status = cli.main(
            [command, "--artifact-root", str(store.root), *map(str, args)], owner_root=tmp_path
        )
        printed = capsys.readouterr().out.strip().splitlines()
        result = json.loads(printed[-1])
        assert status == 0, result
        return result

    reg = invoke(
        "register",
        "--dataset",
        store.root / "dataset.json",
        "--definition",
        store.root / "definition.json",
        "--out",
        store.root / "registration.json",
    )
    registration = store.root / "registration.json"
    invoke("run", "--registration", registration, "--stage", "screen")
    screen = invoke("score", "--registration", registration, "--stage", "screen")
    assert screen["selection"]["selected"] == ["T1", "E1"]
    invoke("run", "--registration", registration, "--stage", "confirm", "--resume")
    confirm = invoke("score", "--registration", registration, "--stage", "confirm")
    assert confirm["shadow_selection"]["recipe"] == "T1"
    invoke("run", "--registration", registration, "--stage", "union", "--resume")
    union = invoke("score", "--registration", registration, "--stage", "union")
    assert union["interpretation"] == "EXPLORATORY_ONLY"
    assert union["formal_display_eligibility"] is False
    assert len(calls) == len(set(calls)) == 60
    assert set(confirm["comparisons"]) == {"T1", "E1"}
    assert store.path(f"batches/{reg['batch_id']}/fits/completed").exists()
