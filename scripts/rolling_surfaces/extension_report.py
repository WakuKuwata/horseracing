"""Collect only verified metrics from the three experiments and the separate recheck."""

import numpy as np
import pandas as pd
from .extension_replay import c, ROOT, conv

TARGET = c.ROOT / "docs/research/rolling-extension.csv"


def export():
    assert conv.PLAN.read_bytes() == (ROOT / conv.PLAN.name).read_bytes()
    results = []
    prices = set()
    for kind in ("specialist", "conversion", "hurdle"):
        folder = ROOT / kind
        fit = c.sealed(c.read(folder / "report.json"), "report_sha")
        assert fit.get("odds_probe", fit.get("odds_invariant"))
        evaluation = c.sealed(c.read(folder / "evaluation.json"), "evaluation_sha")
        prices.add(evaluation["prices"])
        training = folder / "report.json"
        if kind != "hurdle":
            training = folder / "replay.json"
            replay = c.sealed(c.read(training), "replay_sha")
            assert replay["training"] == c.file_sha(folder / "report.json")
            assert replay["plan"] == c.file_sha(conv.PLAN)
            assert all(
                c.file_sha(folder / (k + ".parquet")) == v
                for k, v in replay["files"].items()
            )
        assert c.file_sha(training) == evaluation["training"]
        assert all(
            c.file_sha(folder / (k + ".parquet")) == v for k, v in fit["files"].items()
        )
        assert all(
            c.file_sha(folder / (k + ".csv")) == v
            for k, v in evaluation["files"].items()
        )
        table = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
        if kind == "hurdle":
            table = table.rename(columns={"from_day": "first", "to_day": "last"})
            table["stage"] = table.stage.map({"v2": "experience_idm", "v7": "final"})
            table["period"] = table.period.replace({"main": "all"})
        results.append(table.assign(experiment=kind))
        if kind == "conversion":
            for doc, tag, key in [
                ("field_report", "evaluation_sha", "field_metrics"),
                ("early", "early_sha", "early"),
            ]:
                report = c.sealed(c.read(folder / (doc + ".json")), tag)
                prices.add(report["prices"])
                assert all(
                    c.file_sha(folder / (k + ".csv")) == v
                    for k, v in report["files"].items()
                )
                data = pd.read_csv(
                    folder / (key + ".csv"), float_precision="round_trip"
                )
                results.append(
                    data.loc[data.period.ne("2022-23")].assign(experiment="field_check")
                )
    assert len(prices) == 1
    data = pd.concat(results, ignore_index=True)
    idx = ["experiment", "model", "scope", "stage", "period"]
    assert (
        not data.duplicated(idx + ["metric"]).any()
        and data.groupby(idx).size().eq(4).all()
    )
    assert not data.isna().any().any()
    np.testing.assert_allclose(data.new - data.base, data.delta, atol=1e-12, rtol=0)
    data[idx + [k for k in data if k not in idx]].to_csv(TARGET, index=False)
    print(len(data), TARGET)
    shown = data.loc[data.stage.eq("final") & data.period.eq("all")]
    print(
        shown.pivot(index=idx[:3], columns="metric", values="delta").to_string(
            float_format=lambda x: f"{x:+.8f}"
        )
    )


if __name__ == "__main__":
    export()
