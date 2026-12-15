import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from horseracing_eval import jrdb_production201 as E
from horseracing_eval.source_exclusive180 import SourceNotReady
from scripts.jrdb_production201 import model as M


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return M.ref(path)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    numeric, cats = [f"n{i}" for i in range(208)], [f"c{i}" for i in range(26)]
    features = numeric + cats
    raw = b"parameters:\n[num_leaves: 63]\n[min_data_in_leaf: 1000]\n[lambda_l2: 10]\n[num_threads: 1]\n"
    originals = []
    for seed in range(1, 16):
        p = root / f"native{seed}.txt"
        p.write_bytes(raw)
        originals.append(
            {
                "seed": seed,
                "model": M.ref(p),
                "source_manifest": put(root / f"source{seed}.json", {"seed": seed}),
                "source_predictions": put(root / f"pred{seed}.json", {"seed": seed}),
            }
        )
    pool = {
        "raw_pass_vs_clr": True,
        "raw_pass_vs_112": True,
        "ci99": [-0.01, -0.001],
        "noninferior": True,
        "nll": 1.9,
    }
    evidence = {
        f"{stage}-S+K.json": put(
            root / f"{stage}.json",
            {"manifest_sha": "b" * 64, "arms": {"S+K": {"pooled": pool}}},
        )
        for stage in ("confirm", "final")
    }
    old_shas = ["a" * 64] * 15
    old = put(root / "112.json", M.seal({"model_shas": old_shas}, "promotion_sha"))
    parent = {"promotion_path": old["path"], "promotion_file_sha": old["file_sha"]}
    index = {
        "numeric": numeric,
        "categorical": cats,
        "models": originals,
        "baseline_registration_sha": "c" * 64,
        "parent112_adoption": parent,
        "parent112_model_shas": old_shas,
        "research_manifest_sha": "b" * 64,
        "evidence": evidence,
    }
    index_ref = put(root / "index.json", M.seal(index, "index_sha"))
    monkeypatch.setattr(E, "SOURCE_INDEX_PATH", Path(index_ref["path"]))
    monkeypatch.setattr(E, "SOURCE_INDEX_SHA", index_ref["file_sha"])
    maps = M.seal(
        {
            "train_from": "2007-01-01",
            "training_cutoff": "2025-12-31",
            "training_rows": 857267,
            "numeric": numeric,
            "categorical": cats,
            "cat_maps": {c: {"known": 0} for c in cats},
            "observed_categories": {c: {"known": "known"} for c in cats},
            "source_index_sha": index_ref["file_sha"],
            "reconstructed_from_training_only": True,
        },
        "maps_sha",
    )
    maps_ref = put(root / "maps.json", maps)
    models, manifests = [], []
    for original in originals:
        manifest = M.seal(
            {
                "seed": original["seed"],
                "head": "winSK",
                "arm": "S+K",
                "year": 2026,
                "rounds": 300,
                "actual_iterations": 300,
                "model_sha": original["model"]["file_sha"],
                "numeric": numeric,
                "categorical": cats,
                "features": features,
                "cat_maps": maps["cat_maps"],
                "observed_categories": maps["observed_categories"],
                "maps_sha": maps["maps_sha"],
                "completion_evidence_sha": "d" * 64,
            },
            "manifest_sha",
        )
        models.append(
            {
                **original,
                "manifest": put(root / f"manifest{original['seed']}.json", manifest),
                "completion_evidence_sha": "d" * 64,
            }
        )
        manifests.append(manifest["manifest_sha"])
    p = M.seal(
        {
            "schema_version": "jrdb-sk-promotion201-v1",
            "status": "PROMOTED",
            "head": "winSK",
            "model_version": E.MODEL_VERSION,
            "user_authorization": E.AUTHORIZATION,
            "weights": E.WEIGHTS,
            "effective_from": "2026-11-21",
            "effective_through": "2026-12-31",
            "authorized_jst_date": "2026-11-19",
            "source_contract_sha": E.CONTRACT_SHA,
            "source_contract_version": E.VERSION,
            "baseline_registration_sha": index["baseline_registration_sha"],
            "parent112_adoption": parent,
            "parent112_model_shas": old_shas,
            "feature_numeric": numeric,
            "feature_categorical": cats,
            "features": features,
            "model_schema_sha": E.digest({"numeric": numeric, "categorical": cats}),
            "source_index": index_ref,
            "research_manifest_sha": index["research_manifest_sha"],
            "automatic_adoption": False,
            "new_fits": 0,
            "historical_point_in_time_proven": False,
            "prospective_improvement_proven": False,
            "statistical_superiority_claimed": False,
            "probability_renormalization": False,
            "category_maps": maps_ref,
            "maps_sha": maps["maps_sha"],
            "models": models,
            "model_manifest_shas": manifests,
            "model_shas": [r["model"]["file_sha"] for r in originals],
            "evidence": evidence,
            "historical_quality": {
                "status": "PASS_RETROSPECTIVE",
                "all_periods_previously_read": True,
                "multiplicity_adjusted": False,
                "archived_input_odds": "FINAL_MARKET_ODDS",
                "confirm": pool,
                "final": pool,
            },
            "code_hashes": {p: M.sha(p) for p in M.required_code_paths()},
        },
        "promotion_sha",
    )
    path = root / "promotion.json"
    promotion = put(path, p)
    descriptor = {
        "promotion_path": promotion["path"],
        "promotion_file_sha": promotion["file_sha"],
    }
    activation = {
        "registration_sha": index["baseline_registration_sha"],
        "jrdb112_adoption": parent,
        "jrdb_sk_adoption": descriptor,
    }
    return descriptor, activation, p


def fake_factory(features, output=None):
    class Fake:
        def feature_name(self):
            return features

        def num_feature(self):
            return len(features)

        def current_iteration(self):
            return 300

        def predict(self, x, **kwargs):
            assert kwargs == {"raw_score": True, "num_iteration": 300, "num_threads": 1}
            if output is not None:
                output.append(x)
            return x[:, 0].astype(float)

    return lambda _: Fake()


def rows(p):
    result = pd.DataFrame({name: [0.0, 0.0, 0.0, 0.0] for name in p["feature_numeric"]})
    for name in p["feature_categorical"]:
        result[name] = ["known", "unknown", None, "known"]
    result["race_id"] = ["202601010102", "202601010101", "202601010102", "202601010101"]
    result["horse_id"] = ["2020000001", "2020000002", "2020000003", "2020000004"]
    result["field_size"] = 2
    result["n0"] = [1000.0, 0.0, -1000.0, 0.0]
    return result


def test_load_fixed_fifteen_and_preserve_registered_manifest_seals(registered):
    descriptor, _, p = registered
    seeds = M.load_head(descriptor, fake_factory(p["features"]))
    assert len(seeds) == 15
    assert [s.manifest["manifest_sha"] for s in seeds] == p["model_manifest_shas"]
    assert [s.manifest["model_sha"] for s in seeds] == p["model_shas"]


def test_one_softmax_per_race_restore_row_order_and_unknown_category(registered):
    descriptor, _, p = registered
    matrices = []
    seeds = M.load_head(descriptor, fake_factory(p["features"], matrices))
    probability = M.mean_prediction(seeds, rows(p))
    np.testing.assert_allclose(probability, [1.0, 0.5, 0.0, 0.5])
    assert np.isnan(matrices[0][1, 208]) and np.isnan(matrices[0][2, 208])
    assert matrices[0].dtype == np.float32


@pytest.mark.parametrize(
    "day,available",
    [
        (dt.date(2026, 11, 20), False),
        (dt.date(2026, 11, 21), True),
        (dt.date(2027, 1, 1), False),
    ],
)
def test_effective_window_preserves_old_receipt_resolution(registered, day, available):
    _, activation, _ = registered
    assert (E.validate_adoption(activation, day=day) is not None) is available


def test_parent112_binding_checked_even_before_effective_date(registered):
    _, activation, _ = registered
    activation["jrdb112_adoption"] = {
        "promotion_path": "/wrong",
        "promotion_file_sha": "e" * 64,
    }
    with pytest.raises(SourceNotReady, match="PARENT_CHANGED"):
        E.validate_adoption(activation, day=dt.date(2026, 11, 20))


@pytest.mark.parametrize(
    "mutation", ["missing_seed", "bad_field", "bad_manifest_seal", "nonfinite_score"]
)
def test_scoring_refuses_incomplete_or_changed_inputs(registered, mutation):
    descriptor, _, p = registered
    seeds = M.load_head(descriptor, fake_factory(p["features"]))
    target = rows(p)
    if mutation == "missing_seed":
        seeds = seeds[:-1]
    elif mutation == "bad_field":
        target.loc[0, "field_size"] = 3
    elif mutation == "bad_manifest_seal":
        seeds[0].manifest["head"] = "changed"
    else:
        target.loc[0, "n0"] = np.nan
    with pytest.raises(M.NativeUnavailable):
        M.mean_prediction(seeds, target)


def test_native_file_tampering_refused_before_factory(registered):
    descriptor, _, p = registered
    Path(p["models"][0]["model"]["path"]).write_bytes(b"tampered")
    with pytest.raises(M.NativeUnavailable, match="SOURCE_CHANGED"):
        M.load_head(
            descriptor, lambda _: pytest.fail("must not load changed native bytes")
        )
