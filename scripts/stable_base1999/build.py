"""平地の土台の表を 1999 年から作る(2026-12-19・2007〜2010 年を新しい確認の期間にするため)。

今の表 `artifacts/stable-base2007/v1`(2007 年から)は、2007〜2010 年に学習の年が足りず確認に使えない。
JRDB の原本(1999 年から日ごとに BAC・KYI・UKC・SED・HJC)と、同じ作り手で、表の始まりの年だけを 1999 年にする。

作り手のファイルは書き換えない。計算の間だけ、2007 年の固定を次のように差し替える(終わったら戻ることを確かめる)。
1. 長期の材料 `long_dataset.export`:2007 年より前を拒む検査(INVALID_HISTORICAL_DATES)だけを外す。
2. 過去オッズの履歴 `odds_ablation.prepare`:長期の材料の期間から SED を読むので、そのまま呼ぶ。
3. 能力の段 `ability_ablation.prepare`:`odds_ablation.TRAIN_START` を始まりの年にし、SED の期間の始まり
   (`sed_results` の 2007-01-01)を始まりの年に読み替える。
4. 調教と差分の段 `no_current_odds_search._prepare`:そのまま(調教 CHA は 2008-09-20 から。前は空)。
5. 文脈の段:元と同じ計算(`stable_base2007.build.refinement_rows`)。過去走の表は、配布物の form.parquet
   (= 2007 年からの `sed_results` とビット一致・12-19 に確認)の代わりに、同じ読み替えをした `sed_results`。

確かめ方:
- `--first-year 2007`:長期の材料と過去オッズは元のものを使い、2〜5 を同じ道で通す。3 つの段の表が今の表
  (base2007 v1)とファイルの sha まで一致すること(読み替えの仕組みが何も変えないことの確認)。
- `--first-year 1999`:1〜5 を通す。2007 年以降の行は、過去走・人・率の累積が 1999 年から数えられるので値が変わる。
  元の表との一致の割合を年ごとに報告する(要件ではなく、どれだけ変わったかの記録)。

    live/.venv/bin/python -m scripts.stable_base1999.build --first-year 2007 --output artifacts/stable-base1999/check2007-v1
    live/.venv/bin/python -m scripts.stable_base1999.build --first-year 1999 --output artifacts/stable-base1999/v1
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
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import ability_ablation as ability
from scripts.jrdb_archive200 import long_dataset, morning_dataset
from scripts.jrdb_archive200 import no_current_odds_search as search
from scripts.jrdb_archive200 import odds_ablation as odds
from scripts.jrdb_archive200 import refine_stable_search as refine
from scripts.jrdb_morning184.common import file_sha, seal
from scripts.stable_base2007 import build as b2007

ROOT = b2007.ROOT
FIXED_START = dt.date(2007, 1, 1)  # the year the upstream builders are fixed to
LONG_END = dt.date(2026, 11, 8)  # the end of long-2007 and of `sed_results`
EARLIEST = 1999  # the first year of the JRDB originals in the adopted inventory
V1 = ROOT / "artifacts/stable-base2007/v1"
V1_FILES = {  # base2007 v1 (report_sha 35559adf...)
    "ability/historical.parquet": "83d3a6e96ab16d802ad49881b2cb1efd7969abfbc2f5dfd0648d0b3a7a0866d4",
    "features/features.parquet": "f7e664a2fbef235b52cdc17a7390f610a60b31626a2cb1fd7fdc3593c3a63484",
    "refinement/features.parquet": "8719e92c9744a93ee5d61a6da0715be4840b3d9dc38122f03625ef7bb368c2f8",
}
require = b2007.require


@contextlib.contextmanager
def first_year(year):
    """During the block: the SED range of the upstream builders starts on 1 January of `year` (not 2007),
    and the ability stage keeps rows from `year` on. Checked to be undone afterwards."""
    start = dt.date(year, 1, 1)
    original = long_dataset._inventory

    def inventory(root, begin, end):
        return original(root, start if begin == FIXED_START else begin, end)

    with patch.object(long_dataset, "_inventory", inventory), patch.object(odds, "TRAIN_START", year):
        yield
    require(long_dataset._inventory is original and odds.TRAIN_START == 2016, "BASE1999_PATCH_LEAKED")


def stage_long(year, output):
    """long_dataset.export from 1 January of `year`; only its 2007 lower bound is lifted."""
    start = dt.date(year, 1, 1)
    original = morning_dataset.require

    def lifted(condition, code):
        if code == "INVALID_HISTORICAL_DATES":
            return original(dt.date(EARLIEST, 1, 1) <= start <= LONG_END, code)
        return original(condition, code)

    with patch.object(long_dataset.morning, "require", lifted):
        path = long_dataset.export(ROOT, start, LONG_END, output)
    require(morning_dataset.require is original, "BASE1999_PATCH_LEAKED")
    return path


def stage_prices(long_manifest, output):
    """odds_ablation.prepare unchanged: the past-price history covers the long dataset's own range."""
    return odds.prepare(ROOT, long_manifest, output)


def stage_ability(year, long_manifest, prices, output):
    with first_year(year):
        ability.prepare(long_manifest, b2007.MORNING, prices, output)
    return output / "inputs.json"


def form_table(year):
    """The archived past-run table of the release (form.parquet), from 1 January of `year`."""
    with first_year(year):
        data, proof, _ = ability.sed_results(morning_dataset.ROOT)
    return data, proof


def _share_equal(new, original, keys):
    """Per year from 2007: the share of the original rows whose every value is unchanged (same keys)."""
    later = new.loc[new.race_date.ge(original.race_date.min())]
    merged = original.merge(later, on=keys, how="left", suffixes=("", "__new"), indicator=True)
    out = {}
    columns = [c for c in original.columns if c not in keys]
    same = pd.Series(True, index=merged.index)
    by_column = {}
    for c in columns:
        a, b = merged[c], merged[f"{c}__new"]
        eq = (a == b) | (a.isna() & b.isna())
        eq = eq.fillna(False).astype(bool)
        by_column[c] = float(eq.mean())
        same &= eq
    for year, idx in merged.groupby(merged.race_date.str[:4]).groups.items():
        out[year] = {"rows": int(len(idx)), "found": int(merged.loc[idx, "_merge"].eq("both").sum()),
                     "all_values_equal": float(same.loc[idx].mean())}
    changed = {c: round(1 - v, 6) for c, v in by_column.items() if v < 1}
    return {"by_year": out, "columns_changed_share": dict(sorted(changed.items(), key=lambda kv: -kv[1]))}


def build(year, output):
    output = Path(output).resolve()
    require(not output.exists(), "BASE1999_OUTPUT_EXISTS")
    require(EARLIEST <= year <= 2007, "BASE1999_FIRST_YEAR")
    b2007.check_sources()
    output.mkdir(parents=True)
    timings, files = {}, {}

    def timed(name, fn, *args):
        t = time.time()
        result = fn(*args)
        timings[name] = round(time.time() - t, 1)
        print(name, timings[name], flush=True)
        return result

    if year == 2007:
        long_manifest, prices = b2007.LONG, b2007.PRICES
    else:
        long_manifest = timed("long", stage_long, year, output / "long")
        prices = timed("prices", stage_prices, long_manifest, output / "prices")
        files["long/manifest.json"] = file_sha(long_manifest)
        files["prices/inputs.json"] = file_sha(prices)
    timed("ability", stage_ability, year, long_manifest, prices, output / "ability")
    timed("features", b2007.stage_features, output / "ability", output / "features")
    form, proof = timed("form", form_table, year)
    release_form = pd.read_parquet(b2007.RELEASE_FILES["form.parquet"])
    form_later = form.loc[form.race_date.ge(release_form.race_date.min())].reset_index(drop=True)
    pd.testing.assert_frame_equal(form_later, release_form.reset_index(drop=True), check_exact=True)
    form_path = ArtifactStore(output / "form").write_parquet("form.parquet", form)
    _, numeric = b2007._release_inputs()
    rows = timed("refinement", b2007.refinement_rows, b2007.read_initial(output / "features/features.parquet"),
                 form, numeric)
    ArtifactStore(output / "refinement").write_parquet("features.parquet", rows)
    for name in V1_FILES:
        files[name] = file_sha(output / name)
    files["form/form.parquet"] = file_sha(form_path)
    if year == 2007:
        parity = {name: files[name] == sha for name, sha in V1_FILES.items()}
        require(all(parity.values()), f"BASE1999_2007_RUN_DIFFERS: {parity}")
    else:
        keys = ["race_id", "horse_id"]
        parity = {}
        for name in V1_FILES:
            new = pd.read_parquet(output / name)
            original = pd.read_parquet(V1 / name)
            require(list(new.columns) == list(original.columns), f"BASE1999_COLUMNS_DIFFER: {name}")
            require(new.race_date.min() < "2007-01-01", f"BASE1999_NO_EARLY_ROWS: {name}")
            parity[name] = _share_equal(new, original, keys)
    report = seal({
        "schema": "stable-base1999-v1",
        "first_year": year,
        "sources": {str(p.relative_to(ROOT)): s for p, s in b2007.SOURCES.items()},
        "release_files": {k: file_sha(p) for k, p in b2007.RELEASE_FILES.items()},
        "form_source_inventory": proof,
        "form_from_2007_equals_release_form": True,
        "code": {str(Path(m.__file__).relative_to(ROOT)): file_sha(Path(m.__file__))
                 for m in (ability, search, odds, long_dataset, refine, refine.context, refine.loop, b2007)}
                | {"scripts/stable_base1999/build.py": file_sha(Path(__file__))},
        "files": files,
        "timings_seconds": timings,
        "parity_with_base2007_v1": parity,
        "coverage": b2007.coverage(rows, search.WORKOUT),
        "rows_by_year": {y: int(n) for y, n in rows.race_date.str[:4].value_counts().sort_index().items()},
        "workout_note": "CHA starts 2008-09-20 in the source database; earlier rows have no CHA workout date",
        "serving_changed": False,
    }, "report_sha")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return {"report_sha": report["report_sha"], "files": files, "timings": timings}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--first-year", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(build(args.first_year, args.output), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
