"""Verify persisted recheck artifacts, then export comparable scores without horse-level data."""

import pandas as pd
import numpy as np
from .course_recheck import ROOT, c, PLAN

OUT = c.ROOT / "docs/research/rolling-recheck"


def read_case(name):
    folder = ROOT / name
    train = folder / ("replay.json" if name == "age" else "report.json")
    fit = c.sealed(c.read(train), "report_sha")
    meta = c.sealed(c.read(folder / "evaluation.json"), "evaluation_sha")
    assert meta["training"] == c.file_sha(train) and fit["odds_invariant"]
    if name != "hurdle":
        assert fit["plan"] == c.file_sha(PLAN)
    for key, sha in fit["files"].items():
        assert c.file_sha(folder / (key + ".parquet")) == sha
    for key, sha in meta["files"].items():
        assert c.file_sha(folder / (key + ".csv")) == sha
    df = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
    if name == "hurdle":
        df = df.rename(columns={"from_day": "first", "to_day": "last"}).drop(
            columns="scope"
        )
        df["period"] = df.period.replace({"main": "all"})
        df["stage"] = df.stage.map({"v2": "experience_idm", "v7": "final"})
    else:
        df["stage"] = np.where(df.model.str.endswith("_raw"), "raw", "final")
        df["model"] = df.model.str.removesuffix("_raw")
    return df.assign(experiment=name), meta["prices"]


def features():
    folder = ROOT / "age"
    audit = c.sealed(c.read(folder / "audit.json"), "audit_sha")
    path = folder / "splits.csv"
    assert c.file_sha(path) == audit["splits"]
    replay = c.sealed(c.read(folder / "replay.json"), "report_sha")
    for anchor, key in audit["files"].items():
        receipt = folder / (anchor + ".json")
        assert c.file_sha(receipt) == replay["roots"][anchor]["fit"]
        assert key == c.read(receipt)["fit_sha"]
    a = pd.read_csv(path)
    assert len(a) == 36 and not a.isna().any().any()
    return a


def main():
    cases, price = zip(
        *(read_case(k) for k in ("course", "age", "hurdle")), strict=True
    )
    assert len(set(price)) == 1
    df = pd.concat(cases, ignore_index=True)
    idx = ["experiment", "model", "stage", "period"]
    assert not df.duplicated(idx + ["metric"]).any() and not df.isna().any().any()
    assert df.groupby(idx).size().eq(4).all()
    np.testing.assert_allclose(df.new - df.base, df.delta, rtol=0, atol=1e-12)
    a = df[df.period.eq("all")]
    print(a.pivot(index=idx[:3], columns="metric", values="delta").round(7))
    x = features()
    df[idx + [k for k in df if k not in idx]].to_csv(
        OUT.with_suffix(".csv"), index=False
    )
    x.to_csv(OUT.with_name("rolling-recheck-splits.csv"), index=False)


if __name__ == "__main__":
    main()
