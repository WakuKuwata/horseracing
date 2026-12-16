"""221 J1: 学習の入力の束(`stable-production-training-inputs-v1`)を組み立てる(本番には触らない)。

`stable_production_training.train(day, output, packet)` が `--inputs` で読む束を作る。

- base: 今の学習が読む行(`_bootstrap`。平地・障害とも結果は 2026-11-01 まで)をそのまま保存する。
- assemble: base の行に、`flat_rows` と `obstacle_rows` で作った後の日の行をつなぐ。
  列は両方にある列だけ(学習が読む列が欠けていれば、照合の学習が止まって分かる)、
  型は base に合わせ、値が 1 ビットでも変わる型変換は止める。
  公式カレンダーは検証済みの 2026-11-01〜12-31 版。
- assemble はダートの土台の学習が使う教師 `flat_result_teacher`(走破時計・異常区分。学習の行だけで使う結果)も書く。
  元は束を使わない経路(`stable_dirt_finish_margin_study._join_teacher`)と同じ release の form.parquet で、
  平地の行の鍵に左から付ける(form の終わりより後の行は空)。`teacher_covered_through` に form の終わりを残す。
- parity: 束で 2026-07-01 起点の学習を回し、本番の 2026-07 版のモデル(平地・障害)とビット一致を確かめる。
  2026 年 6 月の検証済みカレンダーは無いので、この照合だけカレンダーの確認を束の行の日付に差し替える
  (照合用。本番の学習の確認は弱めない)。

    live/.venv/bin/python -m scripts.stable_rollover221.packet base --output <dir>
    live/.venv/bin/python -m scripts.stable_rollover221.packet assemble --base <dir> --flat <dir> --obstacle <dir> --output <dir>
    live/.venv/bin/python -m scripts.stable_rollover221.packet parity --packet <dir>/inputs.json --output <dir>
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import stable_production_training as production
from scripts.jrdb_morning184.common import file_sha

from . import flat_rows, obstacle_rows

c = production.c
flat = production.flat
ROOT = production.ROOT
KEYS = flat.KEYS
NEW = {"flat": "flat-rows.parquet", "obstacle": "obstacle-rows.parquet"}
TEACHER_FILE = "flat-result-teacher.parquet"
TEACHER_FIELDS = ["finish_time", "abnormal_code"]
TEACHER_MATCHED = "form_matched"  # the key was found in the form (an empty clock then means abnormal code 3)
OBSTACLE_V8 = ROOT / "artifacts/source-exclusive180/stable-forecast/releases/jrdb-stable-pl-obstacle-halfyear-v8/manifest.json"


def _code():
    files = (__file__, flat_rows.__file__, obstacle_rows.__file__, production.__file__)
    return {str(Path(p).resolve().relative_to(ROOT)): file_sha(Path(p)) for p in files}


def _contracts(pins):
    return production._contracts(pins, flat_recipe=production.policy()["flat_recipe"])


def base(output):
    pins = {}
    contracts = _contracts(pins)
    rows, _ = production._bootstrap(contracts, pins)
    store = ArtifactStore(Path(output).resolve())
    files = {}
    for family, frame in rows.items():
        path = store.write_parquet(f"{family}-base.parquet", frame)
        files[family] = {
            "path": path.name,
            "sha256": file_sha(path),
            "rows": len(frame),
            "first": frame.race_date.min(),
            "through": frame.race_date.max(),
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "schema": "stable-rollover221-bootstrap-rows-v1",
                "source": "stable_production_training._bootstrap",
                "contracts": contracts,
                "files": files,
                "inputs": pins,
                "code": _code(),
            },
            "report_sha",
        ),
    )


def _same_values(a, b):
    numeric = (
        pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(b)
    )
    if numeric:
        x, y = (s.to_numpy(dtype=float, na_value=np.nan) for s in (a, b))
        return bool(np.array_equal(x, y, equal_nan=True))
    return bool(a.astype("string").fillna("<NA>").equals(b.astype("string").fillna("<NA>")))


def align(new, old):
    """New rows in the old columns and dtypes. Refuses a cast that changes any value.

    An integer column of the old rows becomes float64 on both sides when the new rows hold
    missing values there (the same widening as `flat_rows.align_dtypes`). Returns the old rows too.
    """
    columns = [col for col in old.columns if col in new.columns]
    new, old = new[columns].copy(), old[columns].copy()
    cast = {}
    for col in columns:
        numpy_int = isinstance(old[col].dtype, np.dtype) and old[col].dtype.kind in "iu"
        if numpy_int and new[col].isna().any():
            widened = old[col].astype("float64")
            c.require(_same_values(old[col], widened), f"PACKET221_LOSSY_WIDEN: {col}")
            cast[col] = f"base {old[col].dtype} -> float64 (new rows have missing values)"
            old[col] = widened
        want = old[col].dtype
        if new[col].dtype == want:
            continue
        before = new[col]
        after = before.astype(want)
        c.require(_same_values(before, after), f"PACKET221_LOSSY_CAST: {col} {before.dtype} -> {want}")
        new[col] = after
        cast[col] = cast.get(col, "") + f" new {before.dtype} -> {want}"
    return new, old, columns, cast


def assemble(base_dir, flat_dir, obstacle_dir, output):
    pins = {}
    contracts = _contracts(pins)
    base_dir, flat_dir, obstacle_dir = (Path(p).resolve() for p in (base_dir, flat_dir, obstacle_dir))
    sources = {"flat": flat_dir, "obstacle": obstacle_dir}
    official, _ = flat_rows.official_days(pins)
    old_report = flat.production._doc(base_dir / "report.json", "report_sha", pins)
    c.require(old_report["contracts"] == contracts, "PACKET221_CONTRACT_CHANGED")
    store = ArtifactStore(Path(output).resolve())
    upstream = [{"path": str(base_dir / "report.json"), "sha256": file_sha(base_dir / "report.json")}]
    families, details = {}, {}
    for family, folder in sources.items():
        record = old_report["files"][family]
        old_path = flat._checked_file(base_dir / record["path"], record["sha256"], pins)
        new_report = flat.production._doc(folder / "report.json", "report_sha", pins)
        new_path = flat._checked_file(folder / NEW[family], new_report["files"][NEW[family]], pins)
        old, new = pd.read_parquet(old_path), pd.read_parquet(new_path)
        seam = [
            d for d in official
            if old.race_date.max() < d.isoformat() < new_report["period"]["start"]
        ]
        c.require(not seam, f"PACKET221_SEAM_DAYS_MISSING: {family} {seam}")
        c.require(
            new_report["same_day_jra_odds_in_predictors"] is False
            and old.race_date.max() < new.race_date.min()
            and new.race_date.max() <= new_report["covered_through"],
            f"PACKET221_PERIODS: {family}",
        )
        base_dtypes = old.dtypes.to_dict()
        new, old, columns, cast = align(new, old)
        # The schema is the base rows' columns, in their order: nothing may be dropped.
        c.require(columns == list(base_dtypes), f"PACKET221_BASE_COLUMNS_MISSING: {family}")
        contract = contracts[family]
        c.require(
            set(contract["numeric"]) | set(contract["categorical"]) | set(KEYS) <= set(columns),
            f"PACKET221_CONTRACT_COLUMNS_MISSING: {family}",
        )
        table = flat._order(pd.concat([old, new], ignore_index=True))
        c.require(
            not table.duplicated(KEYS).any() and table.dtypes.equals(old.dtypes),
            f"PACKET221_TABLE: {family}",
        )
        path = store.write_parquet(f"{family}.parquet", table)
        families[family] = {
            "path": path.name,
            "sha256": file_sha(path),
            "contract": {k: contract[k] for k in ("numeric", "categorical")},
            "covered_through": new_report["covered_through"],
        }
        details[family] = {
            "rows": {"base": len(old), "new": len(new), "total": len(table)},
            "base_through": old.race_date.max(),
            "new_from": new.race_date.min(),
            "dropped_base_columns": [col for col in base_dtypes if col not in columns],
            "unused_new_columns": sorted(set(pd.read_parquet(new_path).columns) - set(columns)),
            "cast": cast,
        }
        for p in (folder / "report.json", new_path, old_path):
            upstream.append({"path": str(p), "sha256": file_sha(p)})
    teacher_path, teacher_detail = _teacher(store, pins)
    upstream.append({"path": teacher_detail["form"]["path"], "sha256": teacher_detail["form"]["sha256"]})
    calendar, sha = flat_rows.CALENDAR
    packet = c.seal(
        {
            "schema": "stable-production-training-inputs-v1",
            "source": "JRDB",
            "same_day_jra_odds_in_predictors": False,
            "families": families,
            "upstream": upstream,
            "official_calendar": {"path": str(calendar), "sha256": sha},
            "flat_result_teacher": {
                "source": "JRDB",
                "fields": TEACHER_FIELDS,
                "path": teacher_path.name,
                "sha256": file_sha(teacher_path),
                "teacher_covered_through": teacher_detail["covered_through"],
            },
            "assembly": {**details, "flat_result_teacher": teacher_detail},
            "code": _code(),
        },
        "projection_sha",
    )
    return store.write_json("inputs.json", packet)


def _teacher(store, pins):
    """Training-only outcomes for every flat row of the packet, from the release form (as `_join_teacher`)."""
    from scripts.jrdb_archive200 import stable_recent_card_backfill as backfill

    proof = flat.production._doc(backfill.RELEASE, "release_sha", pins)
    form_path = flat._checked_file(backfill.RELEASE.with_name("form.parquet"), proof["files"]["form.parquet"], pins)
    form = pd.read_parquet(form_path, columns=[*KEYS, *TEACHER_FIELDS])
    rows = pd.read_parquet(store.path("flat.parquet"), columns=KEYS)
    tape = rows.merge(form, on=KEYS, how="left", validate="one_to_one", indicator=True)
    pd.testing.assert_frame_equal(rows, tape[KEYS], check_dtype=False)
    tape[KEYS] = rows[KEYS]  # the packet rows' key dtypes, not the form's
    tape[TEACHER_MATCHED] = tape.pop("_merge").eq("both")
    path = store.write_parquet(TEACHER_FILE, tape)
    covered = form.race_date.max()
    inside = tape.race_date.le(covered)
    unexplained = tape.loc[inside & tape[TEACHER_MATCHED] & tape.finish_time.isna(), "abnormal_code"].ne(3)
    return path, {
        "form": {"path": str(form_path), "sha256": proof["files"]["form.parquet"]},
        "covered_through": covered,
        "rows": len(tape),
        "rows_after_form": int((~inside).sum()),
        "missing_finish_time_inside_form": int(tape.loc[inside, "finish_time"].isna().sum()),
        "keys_not_in_form_inside_form_range": int((inside & ~tape[TEACHER_MATCHED]).sum()),
        "null_clocks_not_abnormal_3": int(unexplained.sum()),
        "dtypes": {k: str(v) for k, v in tape[TEACHER_FIELDS].dtypes.items()},
    }


def _row_calendar(packet_path):
    """A stand-in calendar made from the packet's own race days (parity runs only)."""
    packet = c.read(packet_path)
    days = set()
    for item in packet["families"].values():
        days |= set(pd.read_parquet(packet_path.parent / item["path"], columns=["race_date"]).race_date)

    def load(path, *, expected_sha):
        return {
            "coverage_from": min(days),
            "coverage_through": max(days),
            "venues_by_day": {d: ["00"] for d in sorted(days)},
        }

    return load


def parity(packet_path, output, anchor=date(2026, 7, 1)):
    """Train with the packet at an already deployed anchor and compare the model files."""
    packet_path = Path(packet_path).resolve()
    with patch.object(production.rolling_history, "load_calendar", _row_calendar(packet_path)):
        report_path = production.train(anchor, Path(output).resolve(), packet_path)
    folder = Path(report_path).parent
    pins = {}
    config = production.policy()
    adoption = production._flat_adoption(config, pins)
    v8 = c.read(OBSTACLE_V8)
    expected = {
        "flat": adoption["reference_model_files"],
        "obstacle": {name: v8["files"][name] for name in ("model.txt", "model-inputs.json")},
    }
    got = {
        family: {name: file_sha(folder / family / name) for name in ("model.txt", "model-inputs.json")}
        for family in expected
    }
    result = {
        "anchor": anchor.isoformat(),
        "packet": str(packet_path),
        "packet_sha256": file_sha(packet_path),
        "expected": expected,
        "trained": got,
        "identical": {family: got[family] == expected[family] for family in expected},
        "calendar_note": "calendar check replaced by the packet's own race days for this parity run only",
    }
    store = ArtifactStore(folder.parent.resolve() / (folder.name + "-parity"))
    return store.write_json("parity.json", c.seal(result, "parity_sha"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("base")
    b.add_argument("--output", type=Path, required=True)
    a = sub.add_parser("assemble")
    for name in ("base", "flat", "obstacle", "output"):
        a.add_argument(f"--{name}", type=Path, required=True)
    q = sub.add_parser("parity")
    q.add_argument("--packet", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--anchor", type=date.fromisoformat, default=date(2026, 7, 1))
    args = p.parse_args(argv)
    if args.action == "base":
        print(base(args.output))
    elif args.action == "assemble":
        print(assemble(args.base, args.flat, args.obstacle, args.output))
    else:
        print(parity(args.packet, args.output, args.anchor))


if __name__ == "__main__":
    main()
