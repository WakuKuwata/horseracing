"""障害の土台の表を 1999 年から作る(2026-12-20・障害の 2007〜2010 年を確認の期間にするため)。

今の開発の表 `artifacts/stable-obstacle2007/develop/rows-v1`(2007 年から・75 列)は、本番の読み込み
(`hurdle.base._load_data` → `hurdle.finalist._production_inputs`)で作られている。その元は次の 4 つ。
1. 障害の dataset(`stable_obstacle_features.build`・2007 年から):長期の材料から障害の行と過去走の履歴を作る。
2. KYI のカード(`shared.verified_cards`・`idm_followup._comparison_cards`):dataset が指す長期の材料から読む。
3. 時計の履歴(本番は配布物 clock-history.parquet = `clock_study.archive(dataset)`)。
4. 付随の過去走・経路(`finalist._collateral`・`original.RouteHistory`):dataset の履歴から作る。

本番の読み込みは「本番に登録された dataset か」を検査するので、別の dataset では呼べない。ここでは同じ関数を
同じ順で呼び、検査の代わりに次の確かめ方をする。作り手のファイルは書き換えず、計算の間だけ
`stable_obstacle_features.ARCHIVE_START`・`LONG` と `conditional_reliability.DATA` を差し替える
(終わったら戻ることを確かめる)。

確かめ方:
- `--first-year 2007`:長期の材料は今のもの(long-2007)。dataset の 5 つのファイルが今の dataset と sha まで一致し、
  時計の履歴が配布物と一致し、75 列の表が今の開発の表と完全に一致すること。
- `--first-year 1999`:長期の材料は 1999 年からのもの(`artifacts/stable-base1999/v1/long`)。2007 年以降の行も、
  過去走が 1999 年から数えられるので値が変わりうる。今の表との一致の割合を年ごとに報告する。

    live/.venv/bin/python -m scripts.stable_base1999.obstacle_rows --first-year 2007 --output artifacts/stable-obstacle1999/check2007-v1
    live/.venv/bin/python -m scripts.stable_base1999.obstacle_rows --first-year 1999 --output artifacts/stable-obstacle1999/v1
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.jrdb_archive200 import stable_obstacle_clock_study as clock
from scripts.jrdb_archive200 import stable_obstacle_features as of
from scripts.jrdb_archive200 import stable_production_training as stp
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007.build import require

from . import build as b1999

hurdle = stp.hurdle
finalist, original = hurdle.finalist, hurdle.finalist.original
native, training, indices = hurdle.base.native, hurdle.base.training, hurdle.finalist.indices
reliability = clock.ref
ROOT = b1999.ROOT
FIXED_START = dt.date(2007, 1, 1)
LONG = {2007: of.LONG, 1999: ROOT / "artifacts/stable-base1999/v1/long"}
CURRENT_DATASET = reliability.DATA
CURRENT_ROWS = ROOT / "artifacts/stable-obstacle2007/develop/rows-v1"
DATASET_FILES = ("features.parquet", "labels.parquet", "history.parquet", "morning-features.parquet",
                 "morning-labels.parquet")
KEYS = ["race_id", "horse_id"]
LABELS = ["finish_order", "win", "top2", "top3"]


@contextlib.contextmanager
def first_year(year, dataset=None):
    """During the block: the obstacle builders start on 1 January of `year` and read the long dataset of that
    year; the clock reader reads `dataset`. Checked to be undone afterwards."""
    saved = (of.ARCHIVE_START, of.LONG, reliability.DATA)
    with (patch.object(of, "ARCHIVE_START", dt.date(year, 1, 1)), patch.object(of, "LONG", LONG[year]),
          patch.object(reliability, "DATA", reliability.DATA if dataset is None else Path(dataset))):
        yield
    require((of.ARCHIVE_START, of.LONG, reliability.DATA) == saved and of.ARCHIVE_START == FIXED_START,
            "OBSTACLE1999_PATCH_LEAKED")


def stage_dataset(year, output):
    with first_year(year):
        path = of.build(output)
    return Path(path)


def stage_rows(year, folder):
    """The 75 production inputs, in the order of the production reader, on the dataset in `folder`."""
    pins = {}
    manifest = training._read(folder / "manifest.json", "manifest_sha")
    history = pd.read_parquet(training._manifest_file(folder, manifest, "history.parquet"), columns=native.HISTORY)
    archived, _ = training._dataset_rows(folder, manifest)
    archive = original.RouteHistory(history).project(archived)
    cards, _ = indices.shared.verified_cards(manifest, pins)
    cards = cards.merge(indices._comparison_cards(manifest, pins), on=hurdle.KEYS, validate="one_to_one", how="left")
    archive = finalist._kyi(archive, cards)
    with first_year(year, folder):
        clocks, _ = clock.archive(manifest)
    version = finalist.clock_release.RECIPE["clock_version"]
    projected = clock.project(archive, clocks)[:, version]
    archive = archive.assign(**dict(zip(finalist.CLOCK, projected.T, strict=True)))
    archive = pd.concat([archive, finalist._collateral(archive, history)], axis=1)
    numeric = [*native.FEATURES, *finalist.ARMS[hurdle.FINALIST]]
    keep = [*dict.fromkeys(["race_date", *KEYS, "horse_number", *LABELS, *numeric])]
    return archive[keep].reset_index(drop=True), numeric, clocks


def _release_clocks():
    path = finalist.baseline.serving.obstacle_clock_release_path(finalist.baseline.deployed.ROOT)
    release = json.loads(path.read_text())
    return pd.read_parquet(training._manifest_file(path.parent, release, "clock-history.parquet"))


def _share_equal(new, current):
    later = new.loc[new.race_date.ge(current.race_date.min())]
    merged = current.merge(later, on=KEYS, how="left", suffixes=("", "__new"), indicator=True)
    columns = [c for c in current.columns if c not in KEYS]
    same = pd.Series(True, index=merged.index)
    changed = {}
    for c in columns:
        a, b = merged[c], merged[f"{c}__new"]
        eq = ((a == b) | (a.isna() & b.isna())).fillna(False).astype(bool)
        if not eq.all():
            changed[c] = round(1 - float(eq.mean()), 6)
        same &= eq
    by_year = {y: {"rows": int(len(i)), "found": int(merged.loc[i, "_merge"].eq("both").sum()),
                   "all_values_equal": float(same.loc[i].mean())}
               for y, i in merged.groupby(merged.race_date.str[:4]).groups.items()}
    return {"by_year": by_year, "columns_changed_share": dict(sorted(changed.items(), key=lambda kv: -kv[1]))}


def build(year, output):
    output = Path(output).resolve()
    require(not output.exists(), "OBSTACLE1999_OUTPUT_EXISTS")
    require(year in LONG, "OBSTACLE1999_FIRST_YEAR")
    output.mkdir(parents=True)
    timings = {}
    t = time.time()
    manifest_path = stage_dataset(year, output / "dataset")
    timings["dataset"] = round(time.time() - t, 1)
    manifest = json.loads(manifest_path.read_text())
    t = time.time()
    rows, numeric, clocks = stage_rows(year, output / "dataset")
    timings["rows"] = round(time.time() - t, 1)
    current, receipt = _current()
    require(numeric == receipt["numeric"], "OBSTACLE1999_COLUMNS_DIFFER")
    develop = output / "develop/rows-v1"
    develop.mkdir(parents=True)
    rows.to_parquet(develop / "rows.parquet", index=False)
    dataset_files = {n: manifest["files"][n]["sha256"] for n in DATASET_FILES}
    if year == 2007:
        current_manifest = json.loads((CURRENT_DATASET / "manifest.json").read_text())
        parity = {
            "dataset_files": {n: s == current_manifest["files"][n]["sha256"] for n, s in dataset_files.items()},
            "clock_history_equals_release": bool(clocks.reset_index(drop=True).equals(_release_clocks())),
            "rows_file_sha_equal_current": file_sha(develop / "rows.parquet") == receipt["rows_sha256"],
            "rows_equal_current": bool(pd.read_parquet(develop / "rows.parquet").equals(current)),
        }
        require(all(parity["dataset_files"].values()) and parity["clock_history_equals_release"]
                and parity["rows_equal_current"], f"OBSTACLE1999_2007_RUN_DIFFERS: {parity}")
    else:
        require(rows.race_date.min() < "2007-01-01", "OBSTACLE1999_NO_EARLY_ROWS")
        parity = {"rows": _share_equal(rows, current)}
    rows_receipt = seal({
        "schema": "stable-obstacle2007-rows-v1", "rows": len(rows), "numeric": numeric, "recipe": receipt["recipe"],
        "rows_sha256": file_sha(develop / "rows.parquet"), "first_year": year,
        "dataset_manifest_sha": manifest["manifest_sha"],
        "race_date": [rows.race_date.min(), rows.race_date.max()],
    }, "receipt_sha")
    (develop / "receipt.json").write_text(json.dumps(rows_receipt, ensure_ascii=False, indent=1) + "\n")
    report = seal({
        "schema": "stable-obstacle1999-v1", "first_year": year,
        "long_manifest": {"path": str(LONG[year].relative_to(ROOT)), "sha256": file_sha(LONG[year] / "manifest.json")},
        "dataset_manifest_sha": manifest["manifest_sha"], "dataset_files": dataset_files,
        "rows_receipt_sha": rows_receipt["receipt_sha"],
        "parity_with_current": parity,
        "rows_by_year": {y: int(n) for y, n in rows.race_date.str[:4].value_counts().sort_index().items()},
        "races_by_year": {y: int(n) for y, n in rows.groupby(rows.race_date.str[:4]).race_id.nunique().items()},
        "coverage_by_year": {y: round(float(g[numeric].notna().mean().mean()), 4)
                             for y, g in rows.groupby(rows.race_date.str[:4])},
        "timings_seconds": timings,
        "code": {str(Path(m.__file__).relative_to(ROOT)): file_sha(Path(m.__file__))
                 for m in (of, clock, finalist, original, training, indices, indices.shared)}
                | {"scripts/stable_base1999/obstacle_rows.py": file_sha(Path(__file__))},
        "serving_changed": False,
    }, "report_sha")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return {"report_sha": report["report_sha"], "rows": len(rows), "parity": parity, "timings": timings}


def _current():
    receipt = json.loads((CURRENT_ROWS / "receipt.json").read_text())
    require(file_sha(CURRENT_ROWS / "rows.parquet") == receipt["rows_sha256"], "OBSTACLE1999_CURRENT_ROWS_CHANGED")
    return pd.read_parquet(CURRENT_ROWS / "rows.parquet"), receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--first-year", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(build(args.first_year, args.output), ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
