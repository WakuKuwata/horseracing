import datetime as dt

import numpy as np
import pandas as pd
import pytest

from scripts import validation_ledger as vl
from scripts.stable_base2007 import build, candidates, develop


def _rows(days=4, races=3, size=4, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for d in range(days):
        day = (dt.date(2024, 1, 6) + dt.timedelta(days=7 * d)).isoformat()
        for r in range(races):
            race = f"2024{d:02d}{r:02d}0101"
            order = rng.permutation(size) + 1
            for h in range(size):
                out.append({"race_date": day, "race_id": race, "horse_id": f"h{d}{r}{h}", "horse_number": h + 1,
                            "finish_order": order[h], "track_code": 1 + r % 2})
    rows = pd.DataFrame(out)
    rows["win"], rows["top2"], rows["top3"] = [(rows.finish_order <= k).astype(int) for k in (1, 2, 3)]
    return rows


def _probs(rows, tilt=0.0):
    w = np.full(len(rows), 0.25) + tilt * (rows.win.to_numpy() - 0.25)
    return rows[develop.flat.KEYS].assign(win_probability=w, top2_probability=np.clip(2 * w, 0, 1),
                                          top3_probability=np.clip(3 * w, 0, 1))


def test_compare_identical_predictions_is_zero():
    rows = _rows()
    halves = {"2024-01-01": _probs(rows)}
    out = develop.compare(rows, halves, {"2024-01-01": _probs(rows)})
    assert all(v["delta"] == 0 for v in out["pooled"].values())
    assert out["verdict_development_only"] == "INCONCLUSIVE"
    assert set(out) == {"pooled", "verdict_development_only", "turf", "dirt", "by_half"}


def test_compare_better_candidate_is_negative():
    rows = _rows(days=12)
    out = develop.compare(rows, {"2024-01-01": _probs(rows)}, {"2024-01-01": _probs(rows, tilt=0.2)})
    assert out["pooled"]["winner_nll"]["delta"] < 0


def test_compare_rejects_key_mismatch():
    rows = _rows()
    other = _probs(rows).iloc[::-1].reset_index(drop=True)
    with pytest.raises(build.BuildError):
        develop.compare(rows, {"2024-01-01": _probs(rows)}, {"2024-01-01": other})


def test_run_refuses_anchors_in_the_evaluation_window(tmp_path):
    with pytest.raises(build.BuildError):
        develop.run(tmp_path, "noise_control", tmp_path / "out", anchors=(dt.date(2018, 7, 1),))
    with pytest.raises(build.BuildError):
        develop._STATE.update(rows=None, contract=None)
        develop._anchor(dt.date(2016, 1, 1))


def test_noise_control_is_deterministic_and_keeps_keys():
    rows = _rows()
    a, b = candidates._noise(rows), candidates._noise(rows.copy())
    assert a[develop.flat.KEYS].equals(rows[develop.flat.KEYS])
    assert a.noise_control.equals(b.noise_control) and a.noise_control.between(0, 1).all()


def test_ledger_note_only_for_development(tmp_path):
    path = tmp_path / "ledger.json"
    vl.write({"schema": vl.SCHEMA, "entries": [], "reservations": []}, path)
    entry = {
        "id": "d", "recorded": "2026-12-17", "family": "stable-flat", "surfaces": ["turf", "dirt"],
        "role": "selection", "question": "q", "periods": [{"from": "2019-01-01", "until": "2026-11-02"}],
        "comparisons": 1, "protocol": None, "frozen_before_scoring": False,
        "result": {"verdict": "INCONCLUSIVE", "label": None, "metrics": {"m": [0.0, -1.0, 1.0]}},
        "decision": None, "source": "x", "approximate": False, "note": None,
    }
    vl.note(entry, path)
    assert vl.read(path)["entries"][0]["id"] == "d"
    with pytest.raises(vl.LedgerError):
        vl.note({**entry, "id": "e", "role": "decision"}, path)
    with pytest.raises(vl.LedgerError):
        vl.note({**entry, "id": "f", "frozen_before_scoring": True}, path)


def test_dirt_peer_only_on_dirt_and_keeps_rows():
    rows = _rows().assign(age=3, sex_code=1)
    rows.loc[::3, "age"], rows.loc[::4, "sex_code"] = 4, 2
    out = candidates._dirt_peer(rows)
    assert out[develop.flat.KEYS].equals(rows[develop.flat.KEYS])
    turf = out.track_code.eq(1)
    assert out.loc[turf, list(candidates.DIRT_PEER)].isna().all().all()
    assert out.loc[~turf, list(candidates.DIRT_PEER)].notna().all().all()


def test_candidate_columns_are_unique_and_named():
    seen = {}
    for name, candidate in candidates.CANDIDATES.items():
        assert len(set(candidate.columns)) == len(candidate.columns), name
        assert candidate.first_year <= 2013 or name.endswith("_control"), name
        seen[name] = candidate.columns
    assert "jrdb197_k_log_odds_over_kijun" not in seen["jrdb_sk"]
    assert set(seen["jrdb_sk"]) == set(seen["jrdb_s"]) | set(seen["jrdb_k"])
