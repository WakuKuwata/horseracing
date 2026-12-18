import datetime as dt
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from horseracing_eval import stable_forecast as routes

from scripts.stable_base2007 import x27_release as x
from scripts.stable_rollover221 import turf_extension

STAGED = x.ROOT / "artifacts/stable-base2007/x27/x27-staging-v4"
X26 = x.ROOT / "artifacts/stable-rollover221/x26-staging-v1"


def _sk():
    return pd.DataFrame({"race_id": ["r1", "r1"], "horse_id": ["a", "b"], "jrdb197_k_x": [1.0, np.nan]})


def test_join_sk_keeps_rows_order_and_index():
    frame = pd.DataFrame({"race_id": ["r1", "r1", "r1"], "horse_id": ["b", "c", "a"], "v": [1, 2, 3]},
                         index=[7, 8, 9])
    out = x.join_sk(frame, _sk())
    assert list(out.index) == [7, 8, 9] and list(out.horse_id) == ["b", "c", "a"]
    assert np.isnan(out.jrdb197_k_x.iloc[0]) and np.isnan(out.jrdb197_k_x.iloc[1]) and out.jrdb197_k_x.iloc[2] == 1.0
    with pytest.raises(Exception):
        x.join_sk(out, _sk())


def test_patched_swaps_only_the_turf_trunk_files_and_adds_sk():
    seen = {}

    def original(card, sizes, paths):
        seen.update(card=card, paths=paths)
        return "ok"

    paths = {"v4_trunk_2007/all_rival_and_pace/model.txt": "old", "common-upper-layers.json": "layers"}
    card = pd.DataFrame({"race_id": ["r1"], "horse_id": ["a"]})
    calls = []
    with patch.object(turf_extension, "_forecasts", original):
        with x.patched(_sk(), {"v4_trunk_2007/all_rival_and_pace/model.txt": "new"}, {}, calls):
            assert turf_extension._forecasts(card, None, paths) == "ok"
        assert turf_extension._forecasts is original
    assert seen["paths"] == {"v4_trunk_2007/all_rival_and_pace/model.txt": "new", "common-upper-layers.json": "layers"}
    assert seen["card"].jrdb197_k_x.tolist() == [1.0] and [k["part"] for k in calls] == ["turf"]


@pytest.mark.skipif(not STAGED.exists(), reason="staged X27 not built")
def test_load_refuses_a_changed_tree(tmp_path):
    parent = routes.turf_clock_profile_activation(x.ROOT, now=dt.datetime.now(routes.JST))
    record = x.c.sealed(x.c.read(STAGED / "manifest.json"), "release_sha")
    x.load(x.ROOT, record, parent, folder=STAGED, x26_folder=X26)
    copy = tmp_path / "x27"
    shutil.copytree(STAGED, copy)
    tree = copy / "dirt/control/model.txt"
    tree.write_bytes(tree.read_bytes() + b"\n")
    with pytest.raises(Exception):
        x.load(x.ROOT, record, parent, folder=copy, x26_folder=X26)
