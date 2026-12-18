"""2007 年からの土台の表で、本番の平地の土台(small-leaves-v1)を学習できることを確かめる(2026-12-17)。

- reproduce:表を 2016 年からに戻し(率の列は 2016 年からで計算し直す)、2026-07-01 の起点で学習する。
  本番の `training/2026-07-01/small-leaves-v1/flat` と model.txt・model-inputs.json がバイト一致すること。
- smoke:表をそのまま使い、2017-01-01 の起点で学習する(学習 〜2015・校正 2016)。取り置いた 2017・2018 年の
  結果は一切読まない(予測も点数も出さない)。学習の始まり 2008・2011 の 2 通りで、学習できることだけ確かめる。

学習の関数は本番と同じ `stable_production_training._split`・`_fit_flat`。時計の列は `stable_flat_walkforward_retrain._clock_history`
(外の form の表から作るので、表の始まりに依らない)。

    live/.venv/bin/python -m scripts.stable_base2007.reproduce --table artifacts/stable-base2007/v1 --output artifacts/stable-base2007/reproduce-v1
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal

from . import build

flat = stp.flat
REFERENCE_ANCHOR = date(2026, 7, 1)
SMOKE_ANCHOR = date(2017, 1, 1)
SMOKE_STARTS = ("2008-01-01", "2011-01-01")
RESERVED_FROM = "2017-01-01"


def _contract_and_forms():
    pins = {}
    adoption = stp._flat_adoption(stp.policy(), pins)
    contract = stp._contracts(pins, flat_recipe=stp.policy()["flat_recipe"])["flat"]
    rows, _morning, forms, *_rest = flat._inputs(pins)
    return contract, forms, adoption, rows.columns.tolist()


def _with_clock(rows, forms, columns):
    rows = flat._order(rows[[c for c in columns if c in rows]])
    return rows.assign(**dict(zip(flat.CLOCK, flat._clock_history(rows, forms).T, strict=True)))


def _fit(rows, anchor, history_from, contract, store, name):
    config = {**stp.policy(), "history_from": {"flat": history_from, "obstacle": "2007-01-01"}}
    rules = stp.period(anchor, config)
    train, tune = stp._split(rows, "flat", rules, config, rows.race_date.max())
    build.require(tune.race_date.max() < RESERVED_FROM or anchor >= REFERENCE_ANCHOR, "BASE2007_RESERVED_ROWS_READ")
    model, spec = stp._fit_flat(train, tune, contract, anchor)
    files = ArtifactStore(store / name)
    model_path = files.write_bytes("model.txt", model.model_to_string().encode())
    files.write_json("model-inputs.json", spec)  # the same writer as production
    return {
        "anchor": anchor.isoformat(), "history_from": history_from, "period": rules,
        "trained_from": train.race_date.min(), "trained_through": train.race_date.max(),
        "calibrated_from": tune.race_date.min(), "calibrated_through": tune.race_date.max(),
        "training_races": int(train.race_id.nunique()), "calibration_races": int(tune.race_id.nunique()),
        "trees": model.current_iteration(),
        "files": {"model.txt": file_sha(model_path)},
    }


@threadpool_limits.wrap(limits=1)
def run(table, output):
    output = Path(output).resolve()
    build.require(not output.exists(), "BASE2007_OUTPUT_EXISTS")
    output.mkdir(parents=True)
    contract, forms, adoption, columns = _contract_and_forms()
    features = Path(table) / "features/features.parquet"
    initial = build.read_initial(features)
    form, numeric = build._release_inputs()
    report = {"schema": "stable-base2007-reproduce-v1",
              "table": json.loads((Path(table) / "report.json").read_text())["report_sha"]}
    # 1) reproduce the production base from the 2016 table
    recent = build.refinement_rows(initial.loc[initial.race_date.ge(build.OVERLAP_FROM)].reset_index(drop=True),
                                   form, numeric)
    recent = _with_clock(recent, forms, columns)
    fit = _fit(recent, REFERENCE_ANCHOR, "2016-01-01", contract, output, "reproduce-2026-07")
    model_sha = fit["files"]["model.txt"]
    inputs_sha = file_sha(output / "reproduce-2026-07/model-inputs.json")
    fit["matches_production"] = {
        "model.txt": model_sha == adoption["reference_model_files"]["model.txt"],
        "model-inputs.json": inputs_sha == adoption["reference_model_files"]["model-inputs.json"],
    }
    report["reproduce"] = fit
    # 2) the 2007 table at the first reserved anchor (no reserved rows are read)
    full = pd.read_parquet(Path(table) / "refinement/features.parquet")
    full = _with_clock(full, forms, columns)
    early = full.loc[full.race_date.lt(RESERVED_FROM)].reset_index(drop=True)
    report["smoke"] = {start: _fit(early, SMOKE_ANCHOR, start, contract, output, f"smoke-2017-01-from-{start[:4]}")
                       for start in SMOKE_STARTS}
    report = seal(report, "report_sha")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    report = run(args.table, args.output)
    print(json.dumps({"reproduce": report["reproduce"]["matches_production"],
                      "smoke": {k: (v["trained_from"], v["trained_through"], v["calibrated_through"], v["trees"])
                                for k, v in report["smoke"].items()}}, indent=1))


if __name__ == "__main__":
    main()
