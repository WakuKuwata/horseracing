"""Build only a historical training input for 2020 by replaying D's annual recipe."""

import json
from pathlib import Path

import train as abc
from swap_select import OUT as SW

OUT = SW.with_name("odds-upset-20261211-v1")
D = SW.with_name("odds-abcd-20261211-v1")
if __name__ == "__main__":
    folder = OUT.resolve() / "2020" / "D"
    spec = json.loads((D / "design.json").read_text())
    reg, base = abc.setup()
    assert spec["trainer_sha"] == abc.sha(Path(abc.m.__file__))
    assert spec["source_sha"] == abc.sha(abc.SRC / "features.parquet")
    assert spec["features"] == reg["variants"]["pace_and_workout"]
    abc.initialize()
    recipe = dict(
        id=base["id"] + "-D", config=dict(base["config"], objective="equal_steps")
    )
    assert recipe["config"] == spec["config"]
    record = abc.m._fit(recipe, 2020, folder)
    assert record["training_last_day"] < "2019" and record["calibration_year"] == 2019
    record["hashes"] = {f.name: abc.sha(f) for f in folder.iterdir() if f.is_file()}
    (folder / "run.json").write_text(json.dumps(record, indent=2))
    print(record["training_rows"], record["training_last_day"])
