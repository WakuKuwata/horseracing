"""Blends remain raw predictions and selection uses development only."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_feature_probe186 import evaluate as E


def example(probabilities=(0.5, 0.2)):
    return pd.DataFrame(
        [
            {
                "race_id": f"2021{r:08}",
                "horse_id": f"202000000{n}",
                "horse_number": n,
                "race_date": pd.Timestamp("2021-01-01") + pd.Timedelta(days=r // 4),
                "won": int(n == 1),
                "finish_order": n,
                "result_status": "finished",
                "odds": 3.0,
                "field_size": 2,
                "p_raw": p,
            }
            for r in range(100)
            for n, p in enumerate(probabilities, start=1)
        ]
    )


@pytest.mark.parametrize(
    "arm,expected", [("B25", (0.525, 0.225)), ("B50", (0.55, 0.25))]
)
def test_fixed_blends_do_not_normalize_or_fit(arm, expected):
    got = E.mix_raw(example(), example((0.6, 0.3)), E.BLENDS[arm])
    assert np.allclose(got.p_raw.to_numpy().reshape(-1, 2), expected)
    assert got.groupby("race_id").p_raw.sum().iloc[0] != 1


@pytest.mark.parametrize("change", ["label", "price", "field", "missing", "date"])
def test_blending_refuses_parent_field_changes(change):
    a, b = example(), example((0.6, 0.3))
    if change == "label":
        b.loc[:1, "won"] = [0, 1]
    elif change == "price":
        b.loc[0, "odds"] = 4
    elif change == "field":
        b.loc[0, "field_size"] = 3
    elif change == "date":
        b.loc[:1, "race_date"] += pd.Timedelta(days=1)
    else:
        b = b.iloc[1:]
    with pytest.raises(ValueError):
        E.mix_raw(a, b, E.BLENDS["B25"])


def screen():
    def point(delta):
        return {
            "delta_nll": delta,
            "raw_quality_pass": True,
            "sufficient_population": True,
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


def test_all_eight_patterns_are_scored_and_tie_order_is_fixed():
    r = screen()
    assert len(r["arms"]) == 8 and E.choose_screen(r) == "L31"
    r["arms"]["B25"]["pooled"]["delta_nll"] = -0.002
    assert E.choose_screen(r) == "B25"


def test_bad_raw_quality_blocks_best_nll_and_no_candidate_is_allowed():
    r = screen()
    r["arms"]["PF"]["pooled"]["delta_nll"] = -0.1
    r["arms"]["PF"]["by_year"]["2022"]["raw_quality_pass"] = False
    assert E.choose_screen(r) != "PF"
    for v in r["arms"].values():
        v["pooled"]["delta_nll"] = 0
    assert E.choose_screen(r) is None


def test_confirmation_cannot_become_a_second_selection_period():
    r = screen()
    r["arms"]["F"]["by_year"]["2024"] = copy.deepcopy(r["arms"]["F"]["pooled"])
    with pytest.raises(ValueError, match="SCREEN_YEARS"):
        E.choose_screen(r)
    assert E.GATE["confirm_selects_again"] is False
    assert E.compare is E.E185.compare


def virtual_context(tmp_path):
    contexts = {}
    for name, arm, probs in [
        ("native112", "C112", (0.5, 0.2)),
        ("P128", "P128", (0.6, 0.3)),
    ]:
        root = tmp_path / name
        prediction = root / "fit/predictions.parquet"
        prediction.parent.mkdir(parents=True)
        example(probs).to_parquet(prediction, index=False)
        key = f"{arm}/year=2021/seed=1"
        path = root / ("completed/" + key + ".json")
        path.parent.mkdir(parents=True)
        done = {"output": "fit", "receipt_sha": name + "-receipt"}
        path.write_text(json.dumps(done))
        module = SimpleNamespace(
            job_id=lambda job: f"{job['arm']}/year={job['year']}/seed={job['seed']}",
            completed_job=lambda reg, job, replay, done=done: done,
        )
        contexts[name] = (
            {"artifact_root": str(root), "registration_sha": name},
            {"receipts": {key: E.R.file_sha(path)}},
            module,
            arm,
        )
    return contexts


def test_virtual_artifact_has_no_fake_model_and_cache_is_verified(tmp_path):
    contexts = virtual_context(tmp_path)
    reg = {
        "artifact_root": str(tmp_path / "new"),
        "registration_sha": "experiment",
        "blend_definitions": E.BLENDS,
    }
    first, audit = E.virtual_prediction(reg, "B25", 2021, 1, contexts)
    again, audit2 = E.virtual_prediction(reg, "B25", 2021, 1, contexts)
    assert first.equals(again) and audit == audit2
    directory = tmp_path / "new/virtual/B25/year=2021/seed=1"
    receipt = json.loads((directory / "receipt.json").read_text())
    assert receipt["new_fits"] == 0 and receipt["model_artifact_present"] is False
    assert not list((tmp_path / "new").rglob("model.txt"))
    changed = first.copy()
    changed.loc[0, "p_raw"] += 0.01
    changed.to_parquet(directory / "predictions.parquet", index=False)
    with pytest.raises(ValueError, match="VIRTUAL_PREDICTION_CHANGED"):
        E.virtual_prediction(reg, "B25", 2021, 1, contexts)


def test_virtual_artifact_cannot_change_parent_receipt(tmp_path):
    contexts = virtual_context(tmp_path)
    reg = {
        "artifact_root": str(tmp_path / "new"),
        "registration_sha": "experiment",
        "blend_definitions": E.BLENDS,
    }
    _, meta, module, arm = contexts["P128"]
    path = tmp_path / "P128/completed/P128/year=2021/seed=1.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="PARENT_RECEIPT_CHANGED"):
        E.virtual_prediction(reg, "B50", 2021, 1, contexts)
