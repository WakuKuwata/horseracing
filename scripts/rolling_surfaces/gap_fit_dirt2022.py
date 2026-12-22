"""Extra chronological sensitivity check on the frozen 2022 dirt recipe."""

from unittest.mock import patch
import pandas as pd
from threadpoolctl import threadpool_limits

from . import gap_fit_dirt as v
from .gap_fit_dirt import K, H, d, c, roots

OUT = v.OUT.with_name("dirt2022")
DATES = ["2022-01-01", "2022-07-01"]
ARMS = ["control", "both"]


def reference(anchor, bounds, pins):
    assert str(anchor) in DATES
    source = d.a.latest_check
    report = c.sealed(c.read(source.OUT / "report.json"), "report_sha")
    p = source.OUT / "raw.parquet"
    pins[str(p)] = report["files"][p.name]
    assert c.file_sha(p) == pins[str(p)]
    frame = d.f.fitting._rows_for_fold(pd.read_parquet(p), bounds)
    names = {source.CANDIDATE + "_" + h: "base_" + h for h in H}
    return frame[K + d.labels + list(names)].rename(columns=names)


def train():
    with (
        patch.multiple(roots, DATES=DATES, OUT=OUT),
        patch.object(roots.r, "reference", reference),
    ):
        for arm in ARMS:
            roots.run(arm)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
