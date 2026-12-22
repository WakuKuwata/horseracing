"""Fit D only. The A/B/C artifact directory stays read-only."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import train as abc

m = abc.m
PREV = abc.OUT
OUT = PREV.with_name("odds-abcd-20261211-v1")
YEARS = tuple(range(2021, 2027))


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def fit(year):
    _, base = abc.setup()
    dates = m._STATE["rows"].race_date
    tune = dates[dates.str.startswith(str(year - 1))]
    old = PREV / str(year) / "A"
    folder = OUT / str(year) / "D"
    recipe = dict(
        id=base["id"] + "-D", config=dict(base["config"], objective="equal_steps")
    )
    record = m._fit(recipe, year, folder)
    record.update(
        arm="D",
        year=year,
        calibration_last=tune.max(),
        calibration_rows=len(tune),
        hashes={f.name: abc.sha(f) for f in folder.iterdir() if f.is_file()},
    )
    baseline = read(old / "run.json")
    for key in (
        "training_rows",
        "training_first_day",
        "training_last_day",
        "calibration_year",
        "calibration_last",
        "calibration_rows",
        "trees_fitted",
    ):
        assert baseline[key] == record[key]
    assert record["training_last_day"] < tune.min() <= tune.max() < str(year)
    a, d = [read(path / "model-inputs.json") for path in (old, folder)]
    assert a["reference_offset"] == 0.65 and d["reference_offset"] == 0
    assert dict(a, reference_offset=0, temperatures=d["temperatures"]) == d
    assert {"ref_win", "ref_place"} <= set(d["numeric"])
    write(folder / "run.json", record)
    print(
        year,
        record["training_rows"],
        record["calibration_rows"],
        record["temperatures"],
        flush=True,
    )
    m._STATE["cache"].clear()


if __name__ == "__main__":
    old = read(PREV / "design.json")
    reg, base = abc.setup()
    assert base == old["recipe"] and old["trainer_sha"] == abc.sha(Path(m.__file__))
    assert reg["variants"]["pace_and_workout"] == old["features"]["A"]
    assert old["source_sha"] == abc.sha(abc.SRC / "features.parquet")
    for name, pin in read(PREV / "results.json")["hashes"].items():
        assert abc.sha(PREV / name) == pin, name
    OUT.mkdir(exist_ok=False)
    write(
        OUT / "design.json",
        dict(
            period=old["period"],
            source_sha=old["source_sha"],
            trainer_sha=old["trainer_sha"],
            previous_results_sha=abc.sha(PREV / "results.json"),
            previous=PREV.name,
            config=dict(base["config"], objective="equal_steps"),
            features=old["features"]["A"],
            categorical=m.CATEGORIES,
            reference_offset=0,
            plan=old["plan"]
            + " D keeps A's inputs with no offset. Compare D-A/B/C. Fix A sets and reselect, split kept/added/removed. Match 2023 and earlier volume for later comparison.",
        ),
    )
    with ProcessPoolExecutor(max_workers=2, initializer=abc.initialize) as pool:
        list(pool.map(fit, reversed(YEARS)))
