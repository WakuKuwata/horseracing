"""Finite saved-parent mapping, nullable eligibility and own vocabulary tests."""

import pandas as pd
import pytest

from scripts.jrdb_clr_update195 import reuse as R


def field():
    return pd.DataFrame(
        {
            "race_id": ["202605010101"] * 2,
            "horse_id": ["2023000001", "2023000002"],
            "horse_number": [1, 2],
            "race_date": pd.array(["2025-01-11"] * 2, dtype="string"),
            "result_status": ["finished", "finished"],
            "finish_order": pd.array([1, 2], dtype="Int64"),
            "won": [True, False],
            "complete_results": [True, True],
            "race_ok": [True, True],
            "field_size": [2, 2],
        }
    )


def test_nullable_finished_rank_na_is_rejected_without_skipna():
    frame = field()
    assert len(R.eligible(frame)) == 2
    frame.loc[1, "finish_order"] = pd.NA
    assert R.eligible(frame).empty
    frame.loc[1, "result_status"] = "stopped"
    assert len(R.eligible(frame)) == 2
    assert R.group_profile(R.eligible(frame))["rows"] == 2


def test_maps_are_train_only_first_seen_strings_and_exclude_missing():
    maps, observed = R.train_maps(
        pd.DataFrame({"a": [None, "重", "稍", "重", "良"]}), ["a"]
    )
    assert maps == {"a": {"重": 0, "稍": 1, "良": 2}}
    assert observed == {"a": {"重": "重", "稍": "稍", "良": "良"}}


def test_54_distinct_descriptors_and_all_four_fold_mappings_are_fixed():
    jobs = R.jobs()
    descriptors = {
        f"{study}:{rid}": {"study": study, "job": job} for study, rid, job in jobs
    }
    assert len(jobs) == len(descriptors) == 54
    result = R.saved_parents(descriptors)
    assert set(result) == {"h1_2025", "h1_2026", "h2_2026", "latest"}
    for fold, item in result.items():
        count = 15 if fold == "latest" else 3
        assert set(item) == {"112", "business_clr", "standard_clr"}
        assert all(
            [d["job"]["seed"] for d in ds] == list(range(1, count + 1))
            for ds in item.values()
        )
    assert result["h1_2025"]["standard_clr"] == result["h1_2025"]["business_clr"]
    assert result["h1_2026"]["standard_clr"] == result["h1_2026"]["business_clr"]
    assert all(d["job"]["cohort"] == "broad" for d in result["h2_2026"]["standard_clr"])
    assert all(d["job"]["cohort"] == "latest" for d in result["latest"]["standard_clr"])


@pytest.mark.parametrize("change", [None, "trees", "feature_order"])
def test_native_text_profile_checks_do_not_load_booster(tmp_path, change):
    features = ["x", "going"]
    text = "num_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=1\nfeature_names=x going\n"
    text += "".join(f"Tree={i}\n" for i in range(299 if change == "trees" else 300))
    if change == "feature_order":
        text = text.replace("feature_names=x going", "feature_names=going x")
    path = tmp_path / "native.txt"
    path.write_text(text)
    if change:
        with pytest.raises(ValueError, match="NATIVE_PROFILE_CHANGED"):
            R.native_header(path, features)
    else:
        assert R.native_header(path, features) == {
            "trees": 300,
            "features": 2,
            "Booster_loaded": False,
        }
