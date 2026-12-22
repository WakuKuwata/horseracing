"""Independent serving parity with frozen OOT predictions, using only immutable inputs."""

import numpy as np
import pandas as pd
import pytest

from scripts.jrdb_morning184 import common as c

DATA = c.ROOT / "artifacts/jrdb-morning-dataset"
HISTORY = DATA / "rolling-dirt-second-v1/replay/history.parquet"
PROJECTION = DATA / "rolling-recheck-v1/age/test.parquet"
TARGET = DATA / "rolling-dirt-direct-v1/predictions.parquet"
FIT = DATA / "dirt-exact-release-20261222/fit/fit.json"
KEY = ["race_date", "race_id", "horse_id", "horse_number"]


def cols(tag):
    return [tag + "_" + e for e in ("win", "top2", "place")]


@pytest.mark.skipif(
    not all(path.is_file() for path in (HISTORY, PROJECTION, TARGET, FIT)),
    reason="Requires the private July 2026 direct and rolling predictions",
)
def test_july_release_matches_historical_projection():
    from scripts.dirt_exact import model

    fit = c.sealed(c.read(FIT), "fit_sha")
    assert fit["anchor"] == "2026-07-01"
    assert c.sealed(c.read(TARGET.parent / "fits.json"), "fit_sha")[
        "sha"
    ] == c.file_sha(TARGET)
    assert c.sealed(c.read(HISTORY.parent / "history.json"), "history_sha")[
        "sha"
    ] == c.file_sha(HISTORY)
    period = [("race_date", ">=", fit["anchor"])]
    data = pd.read_parquet(PROJECTION, filters=period)
    history = pd.read_parquet(HISTORY, filters=period)
    shared = [name for name in history if name in data]
    left = data.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        left[shared], history[shared], check_dtype=False, check_exact=True
    )
    p = left.join(history.drop(columns=shared))
    expected = pd.read_parquet(
        TARGET, columns=KEY + cols("direct_fixed_10"), filters=period
    )
    p = p.merge(expected, on=KEY, validate="one_to_one")
    assert p.race_id.nunique() == 478 and len(p) == 6494
    inputs = (
        p[p.field_size.ge(8)].sort_values(KEY, ascending=False).reset_index(drop=True)
    )
    x = inputs.drop(
        columns=[
            "win",
            "top2",
            "place",
            "top3",
            "finish_order",
            "place_training_eligible",
            *cols("v32"),
            *cols("v30"),
            *cols("direct_fixed_10"),
            *cols("raw"),
        ]
    )
    v30 = inputs[cols("v30")].to_numpy(float)
    v32 = inputs[cols("v32")].to_numpy(float)
    target = inputs[cols("direct_fixed_10")].to_numpy(float)

    def calculate(frame):
        return model.correct(frame, v30.copy(), v32.copy(), fit)

    pred = calculate(x)
    assert np.isfinite(pred).all() and (np.diff(pred, axis=1) >= 0).all()
    np.testing.assert_array_equal(pred[:, 0], v32[:, 0])
    np.testing.assert_allclose(pred, target, atol=1e-10, rtol=0)
    print(
        "independent serving parity",
        x.race_id.nunique(),
        len(x),
        np.abs(pred - target).max(),
    )
    for value in (1.1, 999.9):
        polluted = x.assign(
            **dict.fromkeys(
                (
                    "win_odds",
                    "place_odds",
                    "odds10_win",
                    "odds10_place",
                    "jra_win_odds",
                    "jra_place_odds",
                    "jra_place_odds_low",
                    "jra_place_odds_high",
                ),
                value,
            )
        )
        np.testing.assert_array_equal(calculate(polluted), pred)
