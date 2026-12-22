"""Race constraints and temporal isolation for the dirt correction study."""

import numpy as np
import pandas as pd

from scripts.rolling_surfaces import dirt_end5_score as trial


def pair():
    rows = []
    for stamp in ("2024-05-11", "2024-06-29", "2024-08-01"):
        for i in range(8):
            rows.append(
                dict(
                    race_date=stamp,
                    race_id=stamp,
                    field_size=8,
                    win=i == 0,
                    top2=i < 2,
                    place=i < 3,
                )
            )
    z = pd.DataFrame(rows)
    for name, first in [(trial.PRIOR, [0.48, 0.49, 0.50]), ("end5", [0.1, 0.2, 0.3])]:
        prob = np.vstack(
            [first, np.tile(([1.0, 2.0, 3.0] - np.array(first)) / 7, (7, 1))]
        )
        z[trial.cols(name)] = np.tile(prob, (3, 1))
    return z


def test_whole_field_step_prevents_crossing():
    z = pair()
    p, limited = trial.adjust(z, [0.0, 1.0, 1.0])
    assert limited == 3
    assert (np.diff(p, axis=1) > 0).all() and (p > 0).all() and (p < 1).all()
    np.testing.assert_allclose(p.reshape(-1, 8, 3).sum(1), np.tile([1, 2, 3], (3, 1)))
    np.testing.assert_array_equal(p[:, 1:], z[trial.cols("end5")[1:]])
    np.testing.assert_allclose(
        trial.adjust(z, [1.0, 1.0, 1.0])[0], z[trial.cols("end5")], rtol=0, atol=1e-15
    )


def test_ignore_current_half_and_last_week():
    z = pair()
    params = trial.weights(z)
    assert params["2024-01-01"]["races"] == 0
    k = "2024-07-01"
    assert params[k]["races"] == 1 and params[k]["last"] == "2024-05-11"
    events = trial.EVENTS
    sel = z.race_date.ge("2024-06-29")
    z.loc[sel, events] = np.roll(z.loc[sel, events].to_numpy(), 1, axis=0)
    assert trial.weights(z)[k] == params[k]
