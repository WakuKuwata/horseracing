"""Audit v24 fit receipts and count mature-dirt splits, separately from outcome scoring."""

from collections import Counter
from pathlib import Path
import pandas as pd
from . import age_root as age


def verify():
    folder, c = age.OUT, age.c
    files = {}
    summary = []
    for stamp in pd.date_range("2024-01-01", "2026-07-01", freq="2QS-JAN"):
        anchor = stamp.date()
        path = folder / f"{anchor}.parquet"
        receipt = c.sealed(c.read(path.with_suffix(".json")), "fit_sha")
        assert receipt["sha"] == c.file_sha(path) and receipt["code"] == c.file_sha(
            Path(age.__file__)
        )
        assert receipt["features"] == age.FEATURES and receipt["lag"] == age.LAG
        assert receipt["cutoff_probe"] and receipt["odds_probe"]
        assert (
            receipt["latest"]
            <= receipt["bounds"]["results_through"]
            < receipt["forecast"]
        )
        if "original_training_sha" in receipt:
            assert receipt["original_training_sha"] == c.file_sha(
                folder / "age_root_initial.py"
            )
            assert receipt["sha"] == c.file_sha(folder / "2025-h1-original.parquet")
        if anchor.month == 1 and anchor.year >= 2025:
            assert receipt["parity"] < 1e-12
        files[str(anchor)] = receipt["fit_sha"]
        pred = pd.read_parquet(path)
        ref = age.reference(anchor, receipt["bounds"], {})
        pd.testing.assert_frame_equal(
            pred[ref.columns], ref, check_exact=True, check_dtype=False
        )
        assert (
            pred.race_id.nunique() == receipt["races"] and len(pred) == receipt["rows"]
        )
        assert (
            pred.groupby("race_id")[age.heads].sum().sub([1, 2, 3]).abs().max() < 1e-6
        ).all()
        for key, record in receipt["fits"].items():
            mode, kind = key.split("_")
            for role, weights in record["files"].items():
                model = folder / str(anchor) / mode / kind / f"{role}.txt"
                spec = model.with_suffix(".json")
                assert (
                    c.file_sha(model) == weights["sha"]
                    and c.file_sha(spec) == weights["contract_sha"]
                )
                config = c.read(spec)
                columns = config["numeric"] + config["categorical"]
                assert set(columns).isdisjoint(age.f.parent.ODDS_PROBES)
                if mode == "baseline":
                    assert not set(age.FEATURES).intersection(columns)
                    continue
                assert set(age.FEATURES).issubset(columns)
                # Count split indexes in the saved LightGBM text, independent of the in-memory audit.
                splits = Counter()
                for line in model.read_text().splitlines():
                    if line.startswith("split_feature="):
                        splits.update(
                            columns[int(i)] for i in line.split("=")[1].split()
                        )
                assert {k: splits[k] for k in age.FEATURES} == weights["feature_splits"]
                summary.append(
                    dict(
                        anchor=str(anchor),
                        kind=kind,
                        role=role,
                        all_splits=sum(splits.values()),
                        **weights["feature_splits"],
                    )
                )
    table = pd.DataFrame(summary)
    assert len(table) == 36
    path = folder / "splits.csv"
    table.to_csv(path, index=False)
    c.write(
        folder / "audit.json",
        c.seal(
            dict(files=files, code=c.file_sha(__file__), splits=c.file_sha(path)),
            "audit_sha",
        ),
    )
    primary = table.loc[table.anchor.ge("2025")]
    print(primary.groupby("kind")[age.FEATURES].sum().T.to_string())
    print(primary[age.FEATURES].sum().sum(), primary.all_splits.sum())


if __name__ == "__main__":
    verify()
