"""Diagnostic: after replacing a single coefficient set, also refit later heads."""

from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dirt_end5_fit import OLD, OUT, DAYS, K, c, up, ri, cols, read, save, prior
from .dirt_end5_predict import r, source
from . import dirt_joint_score as paired

ARMS = ["opponent_0", "pace_0", "incident_1", "draw_0", "incident_0"]
DIR = OUT / "follow"
CSV = paired.DOC.with_name("dirt-end5-follow.csv")


def run():
    DIR.mkdir(exist_ok=True)
    z, params = source()
    prior()
    raw = pd.read_parquet(OLD / "ablation/zero.parquet")
    proof = read("replay")
    frames = []
    for key in DAYS:
        path = OUT / (key + ".parquet")
        assert proof["files"][key] == c.file_sha(path)
        frames.append(pd.read_parquet(path))
    new = pd.concat(frames, ignore_index=True)
    np.testing.assert_array_equal(new[K], raw.loc[raw.race_date.ge("2024"), K])
    data = up.source()
    early = r.prior.replay.prepare(True)
    tape = pd.concat(
        [early[early.race_date.lt("2021")], r.prior.replay.prepare(False)],
        ignore_index=True,
    )
    hist = r.prior.history().merge(
        data.drop(columns="field_size"), on=K, how="left", validate="one_to_one"
    )
    np.testing.assert_array_equal(z[K], hist.loc[hist.race_date.ge("2024"), K])
    small = z.field_size.lt(8)
    save(
        "follow/plan",
        dict(
            code=c.file_sha(Path(__file__)),
            arms=ARMS,
            source=proof["sha256"],
            downstream=params["control_sha"],
        ),
    )
    for arm in ARMS:
        path = DIR / (arm + ".parquet")
        if (DIR / (arm + "_fit.json")).exists():
            continue
        panel = raw.copy()
        panel.loc[panel.race_date.ge("2024"), up.FIELDS] = new[
            [arm + "_" + field for field in up.FIELDS]
        ].to_numpy(float)
        panel.to_parquet(path, index=False)
        c.write(
            path.with_suffix(".json"),
            c.seal(
                dict(sha=c.file_sha(path), odds_invariant=True, replay=proof["sha256"]),
                "up_sha",
            ),
        )
        h = hist.copy()
        models = {}
        with patch.object(r, "OUT", DIR):
            uid = r.lower(tape.copy(), h, arm, models)
        p = r.finish(h, models)
        final = z[cols("v33_joint5")].to_numpy(float) + 0.95 * (
            p - z[cols("v33")].to_numpy(float)
        )
        final[small] = z.loc[small, cols("v33")].to_numpy(float)
        assert final.min() > 0 and final.max() < 1 and np.diff(final, axis=1).min() >= 0
        result = z[K].copy()
        result[cols(arm)] = final
        path = DIR / (arm + "_fit.parquet")
        result.to_parquet(path, index=False)
        save(
            "follow/" + arm + "_fit",
            dict(sha=c.file_sha(path), models=models, source=uid, odds_invariant=True),
        )
    for arm in ARMS:
        path = DIR / (arm + "_fit.parquet")
        assert c.file_sha(path) == read("follow/" + arm + "_fit")["sha"]
        results = pd.read_parquet(path)
        np.testing.assert_array_equal(z[K], results[K])
        z[cols(arm)] = results[cols(arm)]
        totals = z[cols(arm)].groupby(z.race_id).sum()
        np.testing.assert_allclose(
            totals,
            z[paired.EVENTS].groupby(z.race_id).sum().to_numpy(float),
            rtol=0,
            atol=1e-10,
        )
    z[cols("cap")] = z[cols("v33")].to_numpy(float)
    z = paired.old.market(z, "v33", paired.score.prior.tables()[0])
    with patch.object(paired, "REFS", ["v33", "end5"]):
        df = paired.compare(z, ["v33", "end5", *ARMS])
    df.to_csv(CSV, index=False)
    save("follow/scores", dict(sha=c.file_sha(CSV), rows=len(df)))
    print("scored", len(df))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
