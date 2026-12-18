import json

import numpy as np
import pandas as pd
import pytest

from scripts.stable_base2007 import build, stage2
from scripts.tests.test_stable_base2007_develop import _rows


def _tape(rows, tilt=0.0, seed=0):
    rng = np.random.default_rng(seed)
    w = np.full(len(rows), 0.25)
    out = rows[["race_date", "race_id", "horse_id", "horse_number", "win", "top2", "top3"]].assign(
        half=np.where(rows.race_date < "2024-01-22", "2026-01-01", "2026-07-01"), track="turf")
    for arm, shift in (("now", 0.0), ("cand", tilt)):
        p = np.clip(w + shift * (rows.win.to_numpy() - 0.25) + rng.normal(0, 0.01, len(rows)), 0.01, 0.99)
        out = out.assign(**{f"{arm}_win_probability": p, f"{arm}_top2_probability": np.clip(2 * p, 0, 1),
                            f"{arm}_top3_probability": np.clip(3 * p, 0, 1)})
    return out


def test_extended_spec_appends_sk_once():
    spec = {"numeric": ["a", "b"], "categorical": ["c"]}
    out = stage2.extended(spec)
    assert out["numeric"][:2] == ["a", "b"] and len(out["numeric"]) == 2 + 87 and out["categorical"] == ["c"]
    with pytest.raises(build.BuildError):
        stage2.extended(out)


def test_no_harm_rule():
    ok = {m: {"ci95": [-0.1, 0.1]} for m in stage2.ta.METRICS}
    assert stage2.no_harm(ok) == "NO_HARM"
    assert stage2.no_harm({**ok, "top3_bce": {"ci95": [0.01, 0.2]}}) == "HARM"


def test_compare_sign_and_halves():
    rows = _rows(days=8)
    better = stage2.compare(_tape(rows, tilt=0.3))
    assert better["winner_nll"]["delta"] < 0


def test_score_refuses_unfrozen_protocol(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"schema": stage2.SCHEMA, "frozen": False}))
    with pytest.raises(build.BuildError, match="NOT_FROZEN"):
        stage2.score(path, tmp_path, tmp_path, tmp_path / "out")


def test_with_sk_keeps_rows_in_order():
    keys = pd.DataFrame({"race_id": ["200701010101", "nonexistent"], "horse_id": ["x", "y"]})
    out = stage2.with_sk(keys)
    assert out[["race_id", "horse_id"]].equals(keys) and len(out.columns) == 2 + 87
    assert out.iloc[:, 2:].isna().all().all()
