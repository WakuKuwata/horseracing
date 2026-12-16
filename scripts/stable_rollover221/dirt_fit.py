"""221 J1: ダートの土台(control と着差重み、半々の混合)を、学習の入力の束で起点を指定して学習する(本番には触らない)。

本番の学習の道具 `stable_dirt_production_training.run(day, output, packet)` をそのまま呼ぶ。この道具は、束を渡すと
教師 `flat_result_teacher`(走破時計・異常区分)を束から読む。束は `packet.assemble` が作る。

- 起点の学習の行(calibration_from より前)が、教師の範囲(`teacher_covered_through`)に収まることを確かめてから回す。
- 2026-07-01 起点では、2 本のモデルのファイルが本番のダートの土台の参照(`STABLE_DIRT_FIRST_FIT_PARITY` と同じ参照)と
  一致すること、束の教師が束を使わない経路(`_join_teacher`)の教師と学習の行で一致することを確かめる。
  2026 年 6 月の検証済みカレンダーは無いので、この照合に限り、カレンダーの確認を束の行の日付に差し替える(`packet.parity` と同じ)。

    live/.venv/bin/python -m scripts.stable_rollover221.dirt_fit --packet <dir>/inputs.json --anchor 2026-07-01 --output <dir>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.records import canonical_json
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_dirt_production_training as dirt
from scripts.jrdb_morning184.common import file_sha

from . import packet as packets

c, flat, train, study = dirt.c, dirt.flat, dirt.train, dirt.study
KEYS = flat.KEYS
PARITY_ANCHOR = date.fromisoformat(dirt.FIRST)
SCHEMA = "stable-rollover221-dirt-fit-v1"


def check_teacher_range(document, rules):
    """The learn rows (before calibration_from) must lie inside the teacher's range."""
    item = document.get("flat_result_teacher") or {}
    through = item.get("teacher_covered_through")
    c.require(isinstance(through, str), "DIRT221_TEACHER_RANGE_UNKNOWN")
    last_learn = date.fromisoformat(rules["calibration_from"]) - timedelta(days=1)
    c.require(last_learn <= date.fromisoformat(through), "DIRT221_TEACHER_DOES_NOT_COVER_LEARN_ROWS")
    return {"teacher_covered_through": through, "last_learn_day": last_learn.isoformat()}


def _references(pins):
    schedule = train.policy()
    report, _ = dirt._proof(pins, schedule)
    adoption = train._flat_adoption(schedule, pins)
    return {
        dirt.CONTROL: adoption["reference_model_files"],
        dirt.MARGIN: {Path(k).name: v for k, v in report["fits"][dirt.FIRST][dirt.MARGIN].items()},
    }


def learn_rows(packet_path, rules, pins):
    """The flat learn rows of `rules`, selected as `stable_production_training._split` does (rows before
    calibration_from, from the flat history start). No calendar or results_through check: this is for the
    teacher checks only, so it also works for an anchor whose calibration rows are not complete yet."""
    document = flat.production._doc(packet_path, "projection_sha", pins)
    item = document["families"]["flat"]
    rows = flat._order(pd.read_parquet(flat._checked_file(packet_path.parent / item["path"], item["sha256"], pins)))
    start = train.policy()["history_from"]["flat"]
    return rows.loc[rows.race_date.ge(start) & rows.race_date.lt(rules["calibration_from"])]


def teacher_check(packet_path, rules, pins):
    """Packet teacher on the learn rows of `rules`: every key found in the form (null clocks only on
    abnormal code 3), and keys, values and null masks equal to the non-packet `_join_teacher`."""
    learn = learn_rows(packet_path, rules, pins)
    document = flat.production._doc(packet_path, "projection_sha", pins)
    item = document["flat_result_teacher"]
    tape = pd.read_parquet(flat._checked_file(packet_path.parent / item["path"], item["sha256"], pins))
    matched = learn[KEYS].merge(tape[[*KEYS, packets.TEACHER_MATCHED]], on=KEYS, how="left", validate="one_to_one")
    c.require(matched[packets.TEACHER_MATCHED].eq(True).all(), "DIRT221_TEACHER_SOURCE_OMISSION")
    ours = dirt._packet_teacher(packet_path, learn, pins)
    clock, incident = study.TEACHER
    c.require(ours.loc[ours[clock].isna(), incident].eq(3).all(), "DIRT221_TEACHER_UNEXPLAINED_NULL_CLOCK")
    form = flat.refinement.RELEASE / "form.parquet"
    original = study._join_teacher(learn, {str(form): file_sha(form)})
    a, b = ours[[*KEYS, *study.TEACHER]], original[[*KEYS, *study.TEACHER]]
    # Key dtypes differ (packet: string/Int64, form join: object); compare the key values and the teacher bits.
    same_keys = bool((a[KEYS].astype(str).to_numpy() == b[KEYS].astype(str).to_numpy()).all())
    same = all(np.array_equal(a[col].to_numpy(float), b[col].to_numpy(float), equal_nan=True) for col in study.TEACHER)
    c.require(same_keys and same, "DIRT221_TEACHER_DIFFERS_FROM_FORM_JOIN")
    return {
        "anchor": rules["anchor"],
        "learn_rows": len(learn),
        "learn_through": learn.race_date.max(),
        "null_clocks_abnormal_3": int(a[clock].isna().sum()),
        "keys_identical": same_keys,
        "values_and_nulls_identical": bool(same),
    }


def fit(packet_path, anchor, output):
    packet_path = Path(packet_path).resolve()
    pins = {}
    document = flat.production._doc(packet_path, "projection_sha", pins)
    rules = train.period(anchor, train.policy())
    c.require(rules["anchor"] == anchor.isoformat(), "DIRT221_NOT_AN_ANCHOR")
    coverage = check_teacher_range(document, rules)
    teacher = teacher_check(packet_path, rules, {})
    parity = anchor == PARITY_ANCHOR
    stand_in = (patch.object(train.rolling_history, "load_calendar", packets._row_calendar(packet_path))
                if parity else contextlib.nullcontext())
    with stand_in:
        report_path = dirt.run(anchor, Path(output).resolve(), packet_path)
    folder = Path(report_path).parent
    trained = {
        name: {f: file_sha(folder / name / f) for f in ("model.txt", "model-inputs.json")}
        for name in dirt.COMPONENTS
    }
    result = {
        "schema": SCHEMA,
        "anchor": anchor.isoformat(),
        "period": rules,
        "packet": str(packet_path),
        "packet_sha256": file_sha(packet_path),
        "teacher": {**coverage, "check": teacher},
        "dirt_report": str(report_path),
        "dirt_report_sha256": file_sha(report_path),
        "trained": trained,
    }
    if parity:
        expected = _references({})
        result["parity_2026_07"] = {
            "expected": expected,
            "identical": {name: trained[name] == expected[name] for name in dirt.COMPONENTS},
            "inputs_spec_canonical": {
                name: hashlib.sha256(canonical_json(c.read(folder / name / "model-inputs.json")) + b"\n").hexdigest()
                == expected[name]["model-inputs.json"]
                for name in dirt.COMPONENTS
            },
            "calendar_note": "calendar check replaced by the packet's own race days for this parity run only",
        }
        # Both files of both components must equal the deployed references (no report-only parity).
        c.require(all(result["parity_2026_07"]["identical"].values()), "DIRT221_FIRST_FIT_PARITY")
    store = ArtifactStore(folder.parent.resolve() / (folder.name + "-check"))
    return store.write_json("check.json", c.seal(result, "check_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--anchor", type=date.fromisoformat, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--teacher-only", action="store_true", help="check the teacher on the anchor's learn rows; no fit")
    a = p.parse_args(argv)
    if a.teacher_only:
        packet_path = Path(a.packet).resolve()
        rules = train.period(a.anchor, train.policy())
        document = flat.production._doc(packet_path, "projection_sha", {})
        print({**check_teacher_range(document, rules), **teacher_check(packet_path, rules, {})})
    else:
        print(fit(a.packet, a.anchor, a.output))


if __name__ == "__main__":
    main()
