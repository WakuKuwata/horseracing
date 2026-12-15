"""Old feature cells cannot change and missing prefit review cannot start a fit."""
import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_clr_probe192 import register as G
from scripts.jrdb_clr_probe192 import smoke as S


@pytest.mark.parametrize("change", ["value", "dtype", "old_order", "row_order", "extra_order"])
def test_new_feature_comparison_refuses_changed_old_cells_before_any_fit(monkeypatch, change):
    parent = pd.DataFrame({f"old{i}": [1., 2.] for i in range(190)})
    frame = parent.copy()
    for name in G.features.W_NUM + G.features.OPP_NUM:
        frame[name] = np.nan
    if change == "value":
        frame.loc[0, "old0"] = 3.
    elif change == "dtype":
        frame["old0"] = frame.old0.astype("int64")
    elif change == "old_order":
        columns = list(frame)
        columns[0], columns[1] = columns[1], columns[0]
        frame = frame[columns]
    elif change == "row_order":
        frame = frame.iloc[::-1].reset_index(drop=True)
    else:
        frame = frame[list(parent) + list(reversed(G.features.W_NUM + G.features.OPP_NUM))]
    monkeypatch.setattr(G, "_eligible", lambda *_: pytest.fail("old cell mutation must refuse before eligibility"))
    with pytest.raises(ValueError, match="EXISTING190_CELLS_CHANGED"):
        G.validate_population(frame, parent)


def test_even_synthetic_fit_requires_bound_independent_prefit_pass(monkeypatch):
    reg = {"registration_sha": "a" * 64, "dataset_manifest_file_sha": "b" * 64}
    review = {"status": "FAIL", **reg}
    review["review_sha"] = S.R.identity_sha(review)
    monkeypatch.setattr(S.R, "validate_registration", lambda *_: reg)
    monkeypatch.setattr(S.R, "read", lambda *_: review)
    monkeypatch.setattr(S.lgb, "train", lambda *_a, **_k: pytest.fail("unreviewed training"))
    with pytest.raises(ValueError, match="INDEPENDENT_PREFIT_REVIEW_REQUIRED"):
        S.run("synthetic-registration", "synthetic-review")
