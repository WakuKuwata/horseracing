"""Rebuild 2020 chronological raw and v7-like turf controls for residual training."""

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import step23_market_turf_pressure_2021 as vintage
from . import turf_persistent_overrating as old

OUT = old.OUT.with_name("turf-bilateral-transfer-v1")
base, flat = old.base, old.base.flat
KEYS = old.KEYS


def corrected(rows, pins):
    directory = vintage.old_backbone.ARCHIVE
    read = flat.production._doc
    rep = read(directory / "report.json", "report_sha", pins)
    filename = "2020/global/predictions.parquet"
    raw = flat.production._table(directory / filename, rep["outputs"][filename], pins)
    name = "2020/training.json"
    receipt = base.c.read(flat._checked_file(directory / name, rep["outputs"][name], pins))["global"]
    names = vintage.old_backbone.w.rank.PREDICTIONS
    assert vintage.old_backbone.c._hash(raw[names].to_numpy()) == receipt["prediction_values_sha256"]
    assert receipt["training_last_day"] < "2019" and receipt["calibration_year"] == 2019
    global_scores = flat._join(rows[KEYS], raw, names)[names].to_numpy(float)
    source = vintage.annual.chronology.old
    path, prefix = source.older.SOURCES["turf"]
    report = read(path / "report.json", "report_sha", pins)
    key = "2020/predictions.parquet"
    historic = flat.production._table(path / key, report["outputs"][key], pins)
    cols = [f"{prefix}_{n}" for n in source.forecast.NATIVE]
    assert len(rows) == len(historic)
    v7 = flat._join(rows[KEYS], historic, cols)[cols].to_numpy(float)
    share = vintage.annual.specialist.WEIGHT
    expert = (v7 - (1 - share) * global_scores) / share
    result = v7 + (1 - share) * (rows[old.archive.columns("raw", "control")].to_numpy(float) - global_scores)
    starts = np.r_[0, rows.groupby(old.RACE, sort=False).size().to_numpy().cumsum()[:-1]]
    for p in (expert, result):
        assert np.all(np.diff(p, axis=1) >= -1e-12) and p.min() >= 0 and p.max() <= 1
        assert np.max(abs(np.add.reduceat(p, starts, axis=0) - [1, 2, 3])) < 1e-9
    return result


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    pins = {
        str(Path(p).resolve()): base.c.file_sha(Path(p).resolve())
        for p in (__file__, base.__file__, base.train.__file__, vintage.__file__)
    }
    files, config, contract = base._load_source(pins)
    training = flat._order(
        pd.read_parquet(files["training_full.parquet"], filters=[("race_date", "<", "2021-01-01")])
    )
    directory = vintage.official.OUT
    report = flat.production._doc(directory / "report.json", "report_sha", pins)
    path = flat._checked_file(directory / "predictions.parquet", report["predictions_sha"], pins)
    labels = pd.read_parquet(
        path,
        columns=[*KEYS, *vintage.official.LABELS],
        filters=[("race_date", ">=", "2020-01-01"), ("race_date", "<", "2021-01-01")],
    )
    rows = flat._order(training.loc[training.track_code.eq(1) & training.race_date.ge("2020-01-01")])
    assert len(rows) == len(labels) == 21718 and rows.race_id.nunique() == 1586
    target = flat._join(rows, labels, list(vintage.official.LABELS))
    excluded = target.loc[~target.place_training_eligible, "race_id"].unique().tolist()
    assert excluded == ["202005050104"] and target.race_id.isin(excluded).sum() == 10
    assert target.groupby(old.RACE).win.sum().eq(1).all()
    output, proof = [], {}
    for stamp in ("2020-01-01", "2020-07-01"):
        anchor = date.fromisoformat(stamp)
        period = base.train.period(anchor, config)
        learn, tune = base.train._split(training, "flat", period, config, training.race_date.max())
        held = base.study._rows_for_fold(target, period)
        print(stamp, len(learn), len(tune), len(held), flush=True)
        model, spec = base.train._fit_flat(learn, tune, contract, anchor)
        p = flat._predict(model, held, spec)
        pd.testing.assert_frame_equal(
            p, flat._predict(model, held.assign(**base.PRICE_AND_LABEL_PROBES), spec), check_exact=True
        )
        pd.testing.assert_frame_equal(p[KEYS], held[KEYS], check_exact=True)
        folder = OUT / "foundation" / stamp
        folder.mkdir(parents=True, exist_ok=True)
        model.save_model(str(folder / "stage-1.txt"))
        (folder / "model-inputs.json").write_text(json.dumps(spec, allow_nan=False))
        part = held[[*KEYS, *old.prev.LABELS, *old.prev.FIELDS]].assign(training_anchor=stamp)
        part[old.archive.columns("raw", "control")] = p[base.HEADS].to_numpy(float)
        output.append(part)
        proof[stamp] = dict(
            fit_end=learn.race_date.max(),
            calibration_last=tune.race_date.max(),
            period=period,
            heads=len(held),
            model_sha=base.c.file_sha(folder / "stage-1.txt"),
            spec_sha=base.c.file_sha(folder / "model-inputs.json"),
        )
    tape = flat._order(pd.concat(output, ignore_index=True))
    pd.testing.assert_frame_equal(tape[KEYS], rows[KEYS], check_exact=True)
    tape[old.archive.columns("corrected", "control")] = corrected(tape, pins)
    tape = tape.loc[~tape.race_id.isin(excluded)]
    assert tape.place_training_eligible.all() and tape.groupby(old.RACE).place.sum().isin([2, 3]).all()
    dest = OUT / "warmup.parquet"
    tape.to_parquet(dest, index=False)
    report = dict(
        sha=base.c.file_sha(dest),
        excluded=excluded,
        pins=pins,
        proof=proof,
        odds_mutation=True,
        correction="v7 analogue",
    )
    (OUT / "warmup.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("warmup complete", flush=True)


if __name__ == "__main__":
    main()
