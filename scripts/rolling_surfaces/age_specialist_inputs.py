"""Load historical specialist inputs and align the twelve signed v24 age fields."""

from unittest.mock import patch
from threadpoolctl import threadpool_limits
import pandas as pd
from scripts.jrdb_archive200 import stable_goal_dirt_new_early_corrections as early
from . import age_root as age

c = age.c
OUT = age.OUT.parents[1] / "rolling-extension-v1" / "specialist"


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    pins = {}
    with patch.object(early, "YEARS", (2026,)):
        rows, spec, lag = early._specialist_inputs(pins)
    print(len(rows), rows.race_date.min(), rows.race_date.max(), lag, flush=True)
    print("missing", set(age.RAW + ["age"]) - set(rows), flush=True)
    source = age.f.fitting.OUT / "training_full.parquet"
    path = age.f.fitting.OUT / "inputs.json"
    proof = age.flat.production._doc(path, "inputs_sha", pins)
    assert c.file_sha(source) == proof["files"][source.name]
    pins[str(source)] = c.file_sha(source)
    history = pd.read_parquet(source, columns=age.RAW)
    assert len(rows) > 0 and rows.race_date.max() >= "2026-11-01"
    assert not set(spec["numeric"] + spec["categorical"]) & set(
        age.f.parent.ODDS_PROBES
    )
    rows = age.project(rows, history)
    pd.testing.assert_frame_equal(
        rows[age.FEATURES],
        age.project(
            rows.drop(columns=age.FEATURES).assign(**age.f.parent.ODDS_PROBES), history
        )[age.FEATURES],
        check_exact=True,
    )
    target = OUT / "inputs.parquet"
    rows.to_parquet(target, index=False)
    c.write(
        OUT / "inputs.json",
        c.seal(
            dict(
                sha=c.file_sha(target),
                sources=pins,
                lag=lag,
                spec=spec,
                code=c.file_sha(__file__),
                age_code=c.file_sha(age.__file__),
                age_lag=age.LAG,
            ),
            "input_sha",
        ),
    )


if __name__ == "__main__":
    run()
