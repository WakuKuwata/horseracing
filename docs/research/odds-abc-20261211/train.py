"""Refit the archived annual flat recipe with only the odds input blocks changed."""

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.jrdb_archive200 import refine_stable_search as m

D = m.ROOT / "artifacts/jrdb-morning-dataset"
SRC = D / "stable-refinement300-20261130-v1"
OUT = D / "odds-abc-20261211-v1"
KEY = m.loop.KEYS
PROB = m.rank.PREDICTIONS


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def setup():
    reg = m._sealed(SRC / "registration.json", "registration_sha")
    trial = json.loads(
        (D / "five-year-purchase-replay-20261205-v1/forecast-evidence.json").read_text()
    )["recipe"]
    assert trial["config"] == dict(
        features="pace_and_workout", objective="reference_residual", profile="deep"
    )
    numeric = reg["variants"]["pace_and_workout"]
    groups = m.prev.MARKET
    assert set(groups["K"]) == {"ref_win", "ref_place"} and len(groups["H"]) == 12
    for arm, remove in [
        ("A", []),
        ("B", groups["K"]),
        ("C", groups["K"] + groups["H"]),
    ]:
        reg["variants"][arm] = [n for n in numeric if n not in remove]
        assert len(reg["variants"][arm]) == len(numeric) - len(remove)
    return reg, trial


def initialize():
    reg, _ = setup()
    path = SRC / "features.parquet"
    m._init(path, reg["sources"][str(path)], reg)
    # The original search suppressed its development-year output only.
    m.DEVELOPMENT = -1
    assert m.OBJECTIVES["reference_residual"] == m.OBJECTIVES["equal_steps"]


def run(year):
    reg, original = setup()
    dates = m._STATE["rows"].race_date
    tune = dates[dates.str.startswith(str(year - 1))]
    for arm in "ABC":
        start = time.monotonic()
        folder = OUT / str(year) / arm
        recipe = dict(
            id=original["id"] + "-" + arm,
            config=dict(
                features=arm,
                profile="deep",
                objective="reference_residual" if arm == "A" else "equal_steps",
            ),
        )
        record = m._fit(recipe, year, folder)
        assert record["training_last_day"] < tune.min() <= tune.max() < f"{year}-01-01"
        spec = json.loads((folder / "model-inputs.json").read_text())
        assert spec["numeric"] == reg["variants"][arm] and spec["reference_offset"] == (
            0.65 if arm == "A" else 0
        )
        record.update(
            arm=arm,
            year=year,
            calibration_last=tune.max(),
            calibration_rows=len(tune),
            hashes={f.name: sha(f) for f in folder.iterdir() if f.is_file()},
        )
        (folder / "run.json").write_text(json.dumps(record, indent=2))
        print(
            year,
            arm,
            record["training_rows"],
            record["training_last_day"],
            tune.max(),
            round(time.monotonic() - start, 2),
            flush=True,
        )
    m._STATE["cache"].clear()


if __name__ == "__main__":
    reg, trial = setup()
    OUT.mkdir(parents=True, exist_ok=False)
    rules = dict(
        period=["2021-12-12", "2026-12-11"],
        recipe=trial,
        features={a: reg["variants"][a] for a in "ABC"},
        categorical=m.CATEGORIES,
        source_sha=reg["sources"][str(SRC / "features.parquet")],
        trainer_sha=sha(Path(m.__file__)),
        plan="Fit 2016..Y-2, calibrate Y-1, test Y. A reference + history, B history only, C neither. Same stage weights. Frozen T15 fields with JRA priority and JRDB fallback. Win p*price >1.20 and p rank<=3 and popularity minus p rank>=3, >1.50..2, >2 and >2 with gap>=5. Same 100 yen. Also compare A fixed sets. Full and 2024+ plus annual, date resampling, exploratory only.",
    )
    (OUT / "design.json").write_text(json.dumps(rules, indent=2))
    with ProcessPoolExecutor(max_workers=2, initializer=initialize) as pool:
        list(pool.map(run, [2026, 2025, 2024, 2023, 2022, 2021]))
