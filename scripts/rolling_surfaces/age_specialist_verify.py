"""Reconcile age inputs, learner splits and forecasts with signed annual artifacts."""

from collections import Counter
from threadpoolctl import threadpool_limits
from scripts.jrdb_archive200 import stable_v7_roi_forecasts as prior
from .age_specialist import (
    OUT,
    c,
    age,
    pd,
    np,
    KEYS,
    HEADS,
    through,
    ANCHORS,
    SHARE,
    early,
)


def validate_inputs():
    proof = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert proof["age_code"] == c.file_sha(age.__file__)
    source = age.f.fitting.OUT / "training_full.parquet"
    assert proof["sources"][str(source)] == c.file_sha(source)
    history = pd.read_parquet(source, columns=age.RAW)
    fields = KEYS + ["track_code", "age", "idm"]
    specialist = pd.read_parquet(OUT / "inputs.parquet", columns=fields + age.FEATURES)
    before = pd.read_parquet(age.out / "projected.parquet", columns=fields)
    now = pd.read_parquet(age.OUT / "test.parquet", columns=fields)
    # The later evaluation tape begins in November 2025. Verify its overlap
    # before appending only dates after the training projection ends.
    old, tail = before.loc[before.track_code.eq(2)], now.loc[now.track_code.eq(2)]
    pd.testing.assert_frame_equal(
        age.flat._order(old.loc[old.race_date.ge(tail.race_date.min())]),
        age.flat._order(tail.loc[tail.race_date.le(old.race_date.max())]),
        check_exact=True,
        check_dtype=False,
    )
    target = age.flat._order(
        pd.concat(
            [old, tail.loc[tail.race_date.gt(old.race_date.max())]], ignore_index=True
        )
    )
    target = age.project(target, history)
    linked = specialist.merge(
        target, on=KEYS, validate="one_to_one", suffixes=("", "_root")
    )
    assert len(linked) == len(specialist)
    np.testing.assert_array_equal(
        linked[age.FEATURES].to_numpy(float),
        linked[[k + "_root" for k in age.FEATURES]].to_numpy(float),
    )
    for stamp in ANCHORS:
        start = stamp.isoformat()
        stop = through(stamp)[1]
        actual = specialist.loc[specialist.race_date.ge(start)]
        first = actual.loc[actual.race_date.eq(actual.race_date.min())]
        due = (
            (pd.Timestamp(first.race_date.min()) - pd.Timedelta(days=age.LAG))
            .date()
            .isoformat()
        )
        assert stop < due
        simulated = age.project(
            first[fields].assign(**age.f.parent.ODDS_PROBES),
            history.loc[history.race_date.le(due)],
        )
        pd.testing.assert_frame_equal(
            simulated[age.FEATURES], first[age.FEATURES], check_exact=True
        )
    print("identical root and specialist age inputs", len(linked), flush=True)
    return specialist


@threadpool_limits.wrap(limits=1)
def run():
    inputs = validate_inputs()
    report = c.sealed(c.read(OUT / "report.json"), "report_sha")
    annual = c.sealed(c.read(prior.dirt.ORIGINAL / "report.json"), "report_sha")[
        "model_fits"
    ]
    strict = c.sealed(c.read(prior.dirt.STRICT / "report.json"), "report_sha")["fit"]
    for year, record in [
        (2023, annual["2023"]),
        (2024, annual["2024"]),
        (2025, annual["2025"]),
        (2026, strict),
    ]:
        assert record["model_sha256"] == c.file_sha(
            OUT / "base" / (record["last_training_day"] + ".txt")
        )
    splits = []
    for name, details in report["models"].items():
        group, stamp = name.split("_")
        model = OUT / group / (stamp + ".txt")
        assert (
            c.file_sha(model) == details["model"]
            and c.file_sha(model.with_suffix(".json")) == details["contract"]
        )
        config = c.read(model.with_suffix(".json"))
        names = config["numeric"] + config["categorical"]
        assert set(names).isdisjoint(age.f.parent.ODDS_PROBES)
        count = Counter()
        for line in model.read_text().splitlines():
            if line.startswith("split_feature="):
                count.update(names[int(i)] for i in line.split("=")[1].split())
        if group == "age":
            measured = {k: count[k] for k in age.FEATURES}
            assert measured == details["splits"] and set(age.FEATURES).issubset(names)
            splits.append(dict(through=stamp, total=sum(count.values()), **measured))
        else:
            assert set(names).isdisjoint(age.FEATURES)
    table = pd.DataFrame(splits)
    assert len(table) == 8 and len(report["models"]) == 20
    assert SHARE == 0.125 and early.distance.WEIGHTS == (0.25, 0.5, 0.5)
    path = OUT / "splits.csv"
    table.sort_values("through").to_csv(path, index=False)
    sizes = []
    for stamp, sha in report["files"].items():
        p = OUT / (stamp + ".parquet")
        assert c.file_sha(p) == sha
        frame = pd.read_parquet(p)
        for prefix in ("current_", "base_", ""):
            names = [prefix + k for k in HEADS]
            arr = frame[names].to_numpy(float)
            assert np.isfinite(arr).all() and np.all(np.diff(arr, axis=1) >= -1e-12)
            assert (
                frame.groupby("race_id")[names].sum().sub([1, 2, 3]).abs().max().max()
                < 1e-9
            )
        sizes.append(frame.race_id.nunique())
    assert sum(sizes) == 4417
    c.write(
        OUT / "audit.json",
        c.seal(
            dict(
                inputs=len(inputs),
                age_features_matched=True,
                annual_models_exact=True,
                races=sum(sizes),
                splits=c.file_sha(path),
                report=report["report_sha"],
                code=c.file_sha(__file__),
            ),
            "audit_sha",
        ),
    )
    print(table.sum(numeric_only=True).to_string())


if __name__ == "__main__":
    run()
