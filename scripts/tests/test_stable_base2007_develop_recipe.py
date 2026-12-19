import numpy as np
import pytest

from scripts.stable_base2007 import build, develop, develop_recipe


def test_control_changes_nothing_and_variants_change_one_kind_of_thing():
    assert develop_recipe.VARIANTS["control"] == {}
    allowed = {"recipe", "history_from", "objective", "half_life", "params", "seeds", "weights"}
    recipe_keys = {"trees", "num_leaves", "learning_rate", "min_data_in_leaf", "lambda_l2"}
    for name, variant in develop_recipe.VARIANTS.items():
        assert set(variant) <= allowed, name
        assert set(variant.get("recipe", {})) <= recipe_keys, name
        assert variant.get("history_from", "2008-01-01") >= "2007-01-01", name
        # the same-race odds never enter through a recipe variant
        assert not any("odds" in key for key in variant.get("params", {})), name


def test_params_are_restored_after_the_block_even_on_error():
    params = develop_recipe.flat.refinement.rank.PARAMS
    before = dict(params)
    with pytest.raises(RuntimeError), develop_recipe._params({"seed": 1, "feature_fraction": 0.7}):
        assert params["seed"] == 1 and params["feature_fraction"] == 0.7
        raise RuntimeError
    assert params == before


def test_mean_averages_raw_scores():
    class Model:
        def __init__(self, value):
            self.value = value

        def predict(self, matrix, **kwargs):
            assert kwargs == {"raw_score": True}
            return np.full(len(matrix), self.value)

    got = develop_recipe._Mean([Model(1.0), Model(3.0)]).predict(np.zeros((4, 2)), raw_score=True)
    assert got.tolist() == [2.0] * 4


def test_run_refuses_the_evaluation_window_and_unknown_variants(tmp_path):
    with pytest.raises(build.BuildError):
        develop_recipe.run("control", tmp_path / "a", anchors=(develop.DEV_FROM.replace(year=2018),))
    with pytest.raises(build.BuildError):
        develop_recipe.run("no_such_variant", tmp_path / "b")
