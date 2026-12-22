import importlib.util
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[1] / "roi_explore/pl_judged_replay_20261102.py"
spec = importlib.util.spec_from_file_location("pl_judged_replay", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_softmax_normalizes_full_fields_and_stabilizes_large_logits():
    p = m.softmax(np.array([1000., 1001., -999., -999.]), ["a", "a", "b", "b"])
    np.testing.assert_allclose([p[:2].sum(), p[2:].sum()], 1, atol=1e-14)
    np.testing.assert_allclose(p[2:], [.5, .5])


def test_softmax_preserves_row_order_and_ignores_race_name():
    raw, ids = np.array([2., 4., 3., 5.]), np.array(["a", "a", "b", "b"])
    before = m.softmax(raw, ids)
    order = np.array([2, 0, 3, 1])
    after = m.softmax(raw[order], ids[order])
    np.testing.assert_allclose(after, before[order], atol=1e-14)
