"""平地の土台の表を 2007 年から作り直す(2026-12-17・検証の台帳の取り置き 2017・2018 年で採点できるようにする)。

今の表 `stable-refinement300-20261130-v1/features.parquet` は 2016 年から。作り方は 4 段で、年で切っているのは
能力の段(`ability_ablation.prepare` が `odds_ablation.TRAIN_START = 2016` より前の年を捨てる)だけ。
- 長期の材料 `long-2007-20261108-v1`(2007〜)と、過去オッズの履歴 `odds-ablation-20261130-v2`(全期間の SED から
  作った履歴。年で切っていない)は、元のものをそのまま使う。
- 能力の段だけ、計算の間 `TRAIN_START` を 2007 にする(元のコードは書き換えない。束縛ファイルの可能性があるため)。
- そのあと、元と同じ関数で、調教と差分の列(`no_current_odds_search._prepare`)と、v2 の版の form による文脈の列
  (`refine_stable_search._inputs` の同じ計算)を足す。

一致の条件:3 つの段とも、2016-01-01 以降の行が元の表とビット一致すること(列・型・値・行の順)。
調教(CHA)は 2008-09-20 からしかないので、それより前の行は調教の列が空になる(報告に年ごとの件数を書く)。

    live/.venv/bin/python -m scripts.stable_base2007.build --output artifacts/stable-base2007/v1
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import ability_ablation as ability
from scripts.jrdb_archive200 import no_current_odds_search as search
from scripts.jrdb_archive200 import odds_ablation as odds
from scripts.jrdb_archive200 import refine_stable_search as refine
from scripts.jrdb_morning184.common import file_sha, seal

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "artifacts/jrdb-morning-dataset"
FIRST_YEAR = 2007
OVERLAP_FROM = "2016-01-01"
LONG = DATA / "long-2007-20261108-v1/manifest.json"
MORNING = DATA / "20261121-20261130-history-v1/manifest.json"
PRICES = DATA / "odds-ablation-20261130-v2/inputs.json"
SOURCES = {  # the inputs of the original 2016 run (ability-ablation-20261130-v1/inputs.json)
    LONG: "306396a46452b16561408d8b716fe7a1de9bbfbdf052767acbf3be3337ea8c28",
    MORNING: "9a4945b18b3b9ff6f3688aad9ea98490376dd31bb7407c08e284f393cf1e0d4e",
    PRICES: "8adb5cac3bc47a221c92d5dd32ecf26a61841a0e32885cc1de5c1d6311d65a6a",
}
ORIGINALS = {  # the 2016 tables each stage must reproduce from 2016-01-01 on
    "ability": (DATA / "ability-ablation-20261130-v1/historical.parquet",
                "1583934d2d980c94258efd3d2551fa10ec9f0e4e2e5c541347ae1e711e8b7ca7"),
    "features": (DATA / "no-current-odds-search300-20261130-v1/features.parquet",
                 "7d4aaf29f078dc6bd932b0306a2da9c067736b6171639aa17ab9406903ee6fef"),
    "refinement": (DATA / "stable-refinement300-20261130-v1/features.parquet",
                   "4bfafc1c6ec468e6ff4df2a84a9ff03dcf468dbb0dca0306e8498b62cc433edd"),
}
RELEASE_FILES = {
    "form.parquet": refine.RELEASE / "form.parquet",
    "model-inputs.json": refine.RELEASE / "model-inputs.json",
    "manifest.json": refine.RELEASE / "manifest.json",
}


class BuildError(RuntimeError):
    pass


def require(condition, code):
    if not condition:
        raise BuildError(code)


def check_sources():
    for path, sha in SOURCES.items():
        require(file_sha(path) == sha, f"BASE2007_SOURCE_CHANGED: {path.name}")
    for name, (path, sha) in ORIGINALS.items():
        require(file_sha(path) == sha, f"BASE2007_ORIGINAL_CHANGED: {name}")
    require(odds.TRAIN_START == 2016 and refine.START == 2016, "BASE2007_UPSTREAM_START_CHANGED")


def stage_ability(output):
    """ability_ablation.prepare with the year cut moved to 2007; everything else as in the original run."""
    with patch.object(odds, "TRAIN_START", FIRST_YEAR):
        ability.prepare(LONG, MORNING, PRICES, output)
    require(odds.TRAIN_START == 2016, "BASE2007_PATCH_LEAKED")
    return output / "inputs.json"


def stage_features(ability_root, output):
    """no_current_odds_search._prepare unchanged (workouts through the adopted KYI roster, derived differences)."""
    rows, *_ = search._prepare(ability_root, ArtifactStore(output))
    return rows


def _release_inputs():
    release = json.loads(RELEASE_FILES["manifest.json"].read_bytes())
    for name in ("form.parquet", "model-inputs.json"):
        require(file_sha(RELEASE_FILES[name]) == release["files"][name], f"BASE2007_RELEASE_CHANGED: {name}")
    form = pd.read_parquet(RELEASE_FILES["form.parquet"])
    numeric = json.loads(RELEASE_FILES["model-inputs.json"].read_bytes())["numeric"]
    return form, numeric


def refinement_rows(initial, form, numeric):
    """The computation of refine_stable_search._inputs (its checks pin the 2016 prior, not ours)."""
    derived = list(itertools.chain.from_iterable(refine.context.BLOCKS.values()))
    rows = refine.context.prepare(initial, form)
    require(rows[refine.loop.KEYS].equals(initial[refine.loop.KEYS]), "BASE2007_REFINEMENT_FIELD_CHANGED")
    return rows[refine.loop.KEYS + refine.loop.LABELS + numeric + derived + refine.CATEGORIES]


def read_initial(features):
    wanted = dict.fromkeys(refine.loop.KEYS + refine.loop.LABELS + refine.prev.UNIVERSE + refine.CATEGORIES)
    return pd.read_parquet(features, columns=list(wanted))


# Running totals over the table's own earlier rows (refine_stable_features._context_rate): they start where the
# table starts, so a 2007 table gives every later row more history by design.
RATE_COLUMNS = tuple(
    f"{name}_{metric}"
    for apps in refine.context.RATE_SPECS.values() for name, *_ in apps
    for metric in ("support", "win_advantage", "top3_advantage")
)


def stage_refinement(features, output):
    form, numeric = _release_inputs()
    rows = refinement_rows(read_initial(features), form, numeric)
    return ArtifactStore(output).write_parquet("features.parquet", rows)


WIDENED = ("cha_workout_days_ago",)  # int64 from 2016 on; float64 once the pre-2008-09 rows (no CHA) are empty


def overlap(new, original, since=OVERLAP_FROM, widened=WIDENED):
    """Rows from `since` on must be the original table, bit for bit (columns, dtypes, values, order).
    Only a column listed in `widened` may go from int64 to float64, and then its later values must all be
    present and equal to the original integers."""
    later = new.loc[new.race_date.ge(since)].reset_index(drop=True)
    earlier = original.loc[original.race_date.lt(since)]
    require(earlier.empty, "BASE2007_ORIGINAL_STARTS_EARLIER")
    require(list(later.columns) == list(original.columns), "BASE2007_COLUMNS_DIFFER")
    original = original.reset_index(drop=True)
    changed = []
    for column in widened:
        if column in original and later[column].dtype != original[column].dtype:
            require(str(original[column].dtype) == "int64" and str(later[column].dtype) == "float64"
                    and later[column].notna().all(), f"BASE2007_DTYPE_CHANGED: {column}")
            original[column] = original[column].astype("float64")
            changed.append(column)
    pd.testing.assert_frame_equal(later, original, check_exact=True)
    return {"rows": len(later), "earlier_rows": int(new.race_date.lt(since).sum()), "widened_int_to_float": changed}


def coverage(rows, columns):
    years = rows.race_date.str[:4]
    return {
        year: {"rows": int(len(group)), "races": int(group.race_id.nunique()),
               **{c: int(group[c].notna().sum()) for c in columns}}
        for year, group in rows.groupby(years)
    }


def build(output):
    output = Path(output).resolve()
    require(not output.exists(), "BASE2007_OUTPUT_EXISTS")
    check_sources()
    parity = {}
    stage_ability(output / "ability")
    new = pd.read_parquet(output / "ability/historical.parquet")
    parity["ability"] = overlap(new, pd.read_parquet(ORIGINALS["ability"][0]))
    stage_features(output / "ability", output / "features")
    new = pd.read_parquet(output / "features/features.parquet")
    parity["features"] = overlap(new, pd.read_parquet(ORIGINALS["features"][0]))
    table = stage_refinement(output / "features/features.parquet", output / "refinement")
    new = pd.read_parquet(table)
    original = pd.read_parquet(ORIGINALS["refinement"][0])
    require(set(RATE_COLUMNS) <= set(original.columns), "BASE2007_RATE_COLUMNS_MISSING")
    kept = [col for col in original.columns if col not in RATE_COLUMNS]
    parity["refinement_without_rates"] = overlap(new[kept], original[kept])
    initial = read_initial(output / "features/features.parquet")
    form, numeric = _release_inputs()
    again = refinement_rows(initial.loc[initial.race_date.ge(OVERLAP_FROM)].reset_index(drop=True), form, numeric)
    parity["refinement_recomputed_from_2016"] = overlap(again, original)
    differs = {col: float((new.loc[new.race_date.ge(OVERLAP_FROM), col].reset_index(drop=True)
                           .ne(original[col]) & original[col].notna()).mean()) for col in RATE_COLUMNS}
    parity["rate_columns_share_changed_from_2016"] = differs
    files = {
        "ability/historical.parquet": file_sha(output / "ability/historical.parquet"),
        "features/features.parquet": file_sha(output / "features/features.parquet"),
        "refinement/features.parquet": file_sha(table),
    }
    report = seal({
        "schema": "stable-base2007-v1",
        "first_year": FIRST_YEAR,
        "sources": {str(p.relative_to(ROOT)): s for p, s in SOURCES.items()},
        "originals": {k: {"path": str(p.relative_to(ROOT)), "sha256": s} for k, (p, s) in ORIGINALS.items()},
        "release_files": {k: file_sha(p) for k, p in RELEASE_FILES.items()},
        "code": {str(Path(m.__file__).relative_to(ROOT)): file_sha(Path(m.__file__))
                 for m in (ability, search, odds, refine, refine.context, refine.loop, refine.rank)}
                | {"scripts/stable_base2007/build.py": file_sha(Path(__file__))},
        "files": files,
        "parity_from_2016": parity,
        "coverage": coverage(new, search.WORKOUT),
        "workout_note": "CHA starts 2008-09-20 in the source database; earlier rows have no CHA workout date",
        "serving_changed": False,
    }, "report_sha")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    report = build(args.output)
    print(json.dumps({"report_sha": report["report_sha"], "parity_from_2016": report["parity_from_2016"]}, indent=1))


if __name__ == "__main__":
    main()
