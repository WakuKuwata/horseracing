"""Separate dirt win/retention PL heads, rerun unchanged historical corrections."""

from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import gap_fit_dirt as replay, gap_fit_dirt2022_replay as early
from . import dirt_direct_predict as direct, dirt_win33_predict as win
from . import gap_five_dirt_fit as heads
from .gap_five_dirt_fit import ARMS, OUT, K, H, root, c
from .gap_fit_dirt import EVENTS, cols


def prepare(year):
    historical = root.OUT if year == "2023" else root.OUT.with_name("dirt2022")
    dates = [year + "-" + month + "-01" for month in ("01", "07")]
    with patch.multiple(replay, OUT=historical, DATES=dates):
        base, hashes = replay.read_arm("control")
    source = historical / "predictions.parquet"
    witness = c.sealed(c.read(source.with_suffix(".json")), "pred_sha")
    assert witness["odds_invariant"] and witness["sha"] == c.file_sha(source)
    z = pd.read_parquet(
        source, columns=K + EVENTS + cols("control_raw") + cols("control_final")
    )
    stages = []
    for key in dates:
        path = OUT / (key + ".parquet")
        record = c.sealed(c.read(path.with_suffix(".json")), "stage_sha")
        assert record["sha"] == c.file_sha(path) and record["odds_invariant"]
        assert record["source"]["extra"] == c.file_sha(root.EXTRA)
        assert record["code"] == c.file_sha(heads.__file__)
        hashes["stage_" + key] = record["stage_sha"]
        stages.append(pd.read_parquet(path))
    scores = pd.concat(stages, ignore_index=True)
    tape = base[K].merge(scores, on=K, validate="one_to_one")
    np.testing.assert_array_equal(tape[K], base[K])
    np.testing.assert_array_equal(
        tape.field_size, tape.groupby("race_id").horse_id.transform("size")
    )
    return dates, z, base, hashes, tape


def alter(tape, base, arm):
    before = base[H].to_numpy(float)
    logit = tape[K + ["field_size"]].copy()
    for index in ARMS[arm]:
        logit[f"logit{index + 1}"] = tape[f"{arm}_{index + 1}"]
    if arm.startswith("four"):
        after, limited = win.update(logit, before, win.win(logit), 10)
        np.testing.assert_array_equal(after[:, 1:], before[:, 1:])
    else:
        full = direct.marginal(logit, before)
        after = before + 0.10 * (full - before)
        limited = 0
        np.testing.assert_array_equal(after[:, 0], before[:, 0])
    small = tape.field_size.lt(8).to_numpy()
    np.testing.assert_array_equal(after[small], before[small])
    assert np.diff(after, axis=1).min() >= 0 and np.isfinite(after).all()
    np.testing.assert_allclose(
        pd.DataFrame(after).groupby(tape.race_id).sum(),
        pd.DataFrame(before).groupby(tape.race_id).sum(),
        rtol=0,
        atol=1e-10,
    )
    result = base.copy()
    result[H] = after
    return result, limited


def lock_win(z, after, incumbent):
    # Share any required attenuation across runners to preserve both totals.
    lower = incumbent[:, 0]
    steps = np.ones(len(z))
    risk = after[:, 1] <= lower
    steps[risk] = (
        0.999999
        * (incumbent[risk, 1] - lower[risk])
        / (incumbent[risk, 1] - after[risk, 1])
    )
    factor = pd.Series(steps).groupby(z.race_id).transform("min").to_numpy()
    replace = factor < 1
    locked = after.copy()
    locked[:, 0] = lower
    locked[replace, 1:] = incumbent[replace, 1:] + factor[replace, None] * (
        after[replace, 1:] - incumbent[replace, 1:]
    )
    np.testing.assert_array_equal(locked[:, 0], lower)
    return locked, int(z.loc[replace, "race_id"].nunique())


def evaluate(year):
    dates, z, base, hashes, tape = prepare(year)
    target = OUT / year
    limited = {}
    raw = {}
    for arm in ARMS:
        (target / arm).mkdir(exist_ok=True, parents=True)
        raw[arm], limited[arm] = alter(tape, base, arm)

    def inputs(arm):
        return raw[arm], dict(**hashes, arm=arm, code=c.file_sha(Path(__file__)))

    with patch.multiple(replay, read_arm=inputs, OUT=target, DATES=dates):
        if year == "2023":
            replay.main(list(ARMS))
        else:
            with patch.multiple(early, OUT=target, ARMS=list(ARMS)):
                early.main()
    path = target / "predictions.parquet"
    proof = c.sealed(c.read(path.with_suffix(".json")), "pred_sha")
    assert proof["odds_invariant"] and proof["sha"] == c.file_sha(path)
    scores = pd.read_parquet(path)
    np.testing.assert_array_equal(scores[K + EVENTS], z[K + EVENTS])
    stats = {}
    small = z.groupby("race_id").horse_id.transform("size").lt(8).to_numpy()
    for arm in ARMS:
        stats[arm] = dict(raw_limited=limited[arm], final_limited=0)
        for layer in ("raw", "final"):
            before = z[cols("control_" + layer)].to_numpy(float)
            name = cols(arm + "_" + layer)
            p = scores[name].to_numpy(float, copy=True)
            if layer == "final":
                if arm.startswith("five"):
                    stats[arm]["before_lock_max"] = float(
                        abs(p[:, 0] - before[:, 0]).max()
                    )
                    p, stats[arm]["final_limited"] = lock_win(z, p, before)
                p[small] = before[small]
            if arm.startswith("five"):
                np.testing.assert_array_equal(p[:, 0], before[:, 0])
            elif layer == "raw":
                np.testing.assert_array_equal(p[:, 1:], before[:, 1:])
            replay.check(z, p)
            z[name] = p
    final = OUT / (year + ".parquet")
    z.to_parquet(final, index=False)
    c.write(
        final.with_suffix(".json"),
        c.seal(
            dict(
                source=hashes,
                code=c.file_sha(Path(__file__)),
                sha=c.file_sha(final),
                replay=proof["pred_sha"],
                stats=stats,
                odds_invariant=True,
                arms=list(ARMS),
                races=z.race_id.nunique(),
                runners=len(z),
            ),
            "pred_sha",
        ),
    )
    print(year, stats, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for year in sys.argv[1:] or ["2023", "2022"]:
            evaluate(year)
