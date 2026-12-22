"""Bind the exact original v24 specialist learner and target projections for 2026."""

from pathlib import Path
from threadpoolctl import threadpool_limits
from scripts.jrdb_archive200.stable_goal_annual_dirt_v23_documented_exposure_fit import (
    reference as ref,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from .dirt_root import c, out

OUT = out.parents[1] / "rolling-recheck-v1" / "age"


@threadpool_limits.wrap(limits=1)
def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    context = ref._register(ArtifactStore((OUT / "source").resolve()))
    plan, eligible, schedule, contract, _, _, pins = context
    print("v24 registered", flush=True)
    base, through, learning, target, proof = ref._inputs(
        plan, eligible, schedule, contract, pins
    )
    print(len(base), len(learning), len(target), through, flush=True)
    files = {}
    for name, rows in [("train", learning), ("test", target)]:
        p = OUT / f"{name}.parquet"
        rows.to_parquet(p, index=False)
        files[name] = c.file_sha(p)
    c.write(
        OUT / "source.json",
        c.seal(
            dict(
                files=files,
                through=through,
                inputs=pins,
                source=proof,
                code=c.file_sha(Path(__file__)),
            ),
            "source_sha",
        ),
    )


if __name__ == "__main__":
    prepare()
