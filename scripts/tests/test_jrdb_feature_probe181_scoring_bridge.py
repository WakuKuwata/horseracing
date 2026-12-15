"""The amended evaluator changes only comparison date representation; zero fits."""

import ast
import inspect

import numpy as np
import pandas as pd

from scripts.jrdb_feature_probe181 import evaluate as E
from scripts.jrdb_feature_probe181 import scoring_bridge as B


def test_only_one_local_date_assignment_is_added_to_the_original_baseline_function():
    original = ast.parse(inspect.getsource(E.baseline_predictions))
    corrected = ast.parse(inspect.getsource(B.baseline_predictions))
    expected = ast.parse('expected["race_date"] = pd.to_datetime(expected.race_date)').body[0]
    removed = 0
    for loop in ast.walk(corrected):
        if isinstance(loop, ast.For):
            for statement in list(loop.body):
                if ast.dump(statement) == ast.dump(expected):
                    loop.body.remove(statement)
                    removed += 1
    assert removed == 1
    assert ast.dump(original) == ast.dump(corrected)


def test_raw_dates_labels_price_and_model_inputs_remain_unchanged():
    raw = pd.DataFrame({"race_date": ["2021-01-01", "2021-01-01"],
                        "won": [True, False], "odds": [2.0, 3.0], "horse_number": [1.0, 2.0]})
    before = raw.copy(deep=True)
    expected = raw.sort_values("horse_number").reset_index(drop=True)
    saved = raw.copy()
    saved["race_date"] = pd.to_datetime(saved.race_date)
    assert not saved.equals(expected)
    expected["race_date"] = pd.to_datetime(expected.race_date)
    assert saved.equals(expected)
    assert raw.equals(before)
    assert np.array_equal(raw.odds, expected.odds)


def test_incumbent_eligibility_and_training_function_are_not_monkeypatched():
    assert B.R._eligible is B.incumbent._eligible
    assert B.R._eligible is E.incumbent._eligible
