"""221 J1: 安定予測の障害の学習行を、決めた日付まで作る(本番には触らない)。

今の学習(`stable_production_training._bootstrap`)が読む障害の行は、障害のデータセット
`stable-obstacle-dataset-20261202-v1`(結果は 2026-11-01 まで)から
`stable_v7_hurdle_full_walkforward._load_data` と
`stable_v7_hurdle_native_inputs_walkforward._production_inputs` の順で作られる。

ここでは同じ関数を同じ順に呼び、1 日ずつの番組・出走表・確定版 SED を足す。元のファイルは書き換えない。

1. 1 日分の出走表・ラベル: `flat_rows.long_rows`(平地と同じ選び方・同じ決まり)から障害だけを取り、
   `stable_obstacle_features._labels` で学習対象を決める。
2. 過去走: データセットの過去走(確定版 SED・11-01 まで)に、後の日の確定版 SED を
   `stable_obstacle_features.sed_history` で足す(11-07・08 は平地と同じ古い確定版)。
   時計の履歴も、朝の配信と同じ `decode_finishers` → `enrich` で足す。
3. 特徴: `project` → 経路(`RouteHistory`)→ KYI 指数(`_kyi`)→ 時計 → 相手の平地の力(`_collateral`)。

照合(`verify`): 2026 年の 11-01 までの障害の開催日を作り直し、今の学習行と全列がビット一致すること。
あわせて、過去走と時計の履歴の足し方を 2026 年の日で作り直し、データセットの値と一致すること。

    live/.venv/bin/python -m scripts.stable_rollover221.obstacle_rows build --start 2026-11-07 --end 2026-12-24 --output <dir>
    live/.venv/bin/python -m scripts.stable_rollover221.obstacle_rows verify --year 2026 --output <dir>
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_hurdle_training_window_study as hurdle
from scripts.jrdb_morning184.common import file_sha, seal

from . import flat_rows

finalist = hurdle.finalist  # stable_v7_hurdle_native_inputs_walkforward
original = hurdle.base  # stable_v7_hurdle_full_walkforward
native = original.native  # stable_obstacle_features
baseline = original.baseline
model = original.training  # stable_obstacle_model
clock_release = finalist.clock_release
clock_study = clock_release.clock
c = flat_rows.c
KEYS = native.KEYS
ROOT = flat_rows.ROOT
ORDER = ["race_date", "race_id", "horse_number"]


def frozen(pins):
    """The dataset's formal-SED history (through 2026-11-01) and the deployed clock history."""
    folder, root = baseline.ref.DATA, baseline.deployed.ROOT
    manifest = baseline.risk.reference._read(folder / "manifest.json", "manifest_sha", pins)
    path = model._manifest_file(folder, manifest, "history.parquet")
    pins[str(path)] = file_sha(path)
    history = pd.read_parquet(path, columns=native.HISTORY)
    clock_path = baseline.serving.obstacle_clock_release_path(root)
    release = baseline.risk.reference._read(clock_path, "release_sha", pins)
    _, _, clocks = clock_release.verify_release(root, release)
    clock_file = model._manifest_file(clock_path.parent, release, "clock-history.parquet")
    pins[str(clock_file)] = file_sha(clock_file)
    return manifest, history, clocks


def formal_results(archive, days):
    """History rows and clock records of each formal SED day (the live morning's extension path)."""
    parts, records, receipts = [], [], {}
    for day in days:
        sed = archive._archived(day, "SED", optional=True)
        if sed is None or not morning.has_formal_details(sed):
            continue
        part = native._history_frame(native.sed_history(sed))
        finished = part.loc[part.track_code.eq(3) & part.result_status.eq("finished")]
        records.extend(clock_study.decode_finishers(sed, clock_study.keys(finished)))
        parts.append(part)
        in_file = sed_races(sed)
        receipts[day.isoformat()] = {
            **archive.traces.get(f"{day}/SED", morning.reference(sed)),
            # `sed_history` skips races it cannot use (identity, layout, unknown status).
            "races_in_file": len(in_file),
            "races_in_history": int(part.race_id.nunique()),
            "skipped_races": sorted(set(in_file) - set(part.race_id)),
        }
    history = pd.concat(parts, ignore_index=True) if parts else None
    clocks = clock_study.enrich(records) if records else None
    return history, clocks, receipts


def sed_races(member):
    """Race ids present in a SED file (the same key decoding as `sed_history`)."""
    records, rejected, _ = native.split_records(member.raw, native.LAYOUT.data_length)
    c.require(not rejected, "OBSTACLE221_SED_FRAMING")
    races = set()
    for _, _, raw in records:
        rid = native.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        if rid is not None:
            races.add(rid)
    return sorted(races)


def extend(history, clocks, later_history, later_clocks):
    c.require(
        later_history is None or later_history.race_date.min() > history.race_date.max(),
        "OBSTACLE221_HISTORY_OVERLAP",
    )
    if later_history is None:
        return history, clocks
    full = pd.concat([history, later_history[history.columns]], ignore_index=True)
    c.require(
        not full.duplicated(KEYS).any() and full.dtypes.equals(history.dtypes),
        "OBSTACLE221_HISTORY_SCHEMA",
    )
    full_clocks = pd.concat([clocks, later_clocks[clocks.columns]], ignore_index=True)
    c.require(full_clocks.dtypes.equals(clocks.dtypes), "OBSTACLE221_CLOCK_SCHEMA")
    return full, full_clocks


def day_base(archive, day, history, official=None):
    """Eligible obstacle rows of one day (features + labels) and their KYI cards, as `_dataset_rows` reads them."""
    long = flat_rows.long_rows(archive, day)
    if long is None:
        return None, {"status": "NO_ENTRIES"}
    mismatch = flat_rows.venue_check(long["features"], day, official)
    if mismatch is not None:
        return None, {"status": "VENUES_INCOMPLETE", "venues": mismatch}
    if long["status"] != "FORMAL":
        return None, {"status": long["status"]}
    features, labels = long["features"], long["labels"]
    jumps = features.track_code.eq(3).fillna(False)
    if not jumps.any():
        return None, {"status": "NO_OBSTACLE_RACES", "omissions": long["omissions"]}
    fields = features.loc[jumps, native.ENTRY]
    outcome = native._labels(fields, labels.loc[jumps], long["headcount_differs"])
    x = native.project(fields.loc[fields.entry_status.eq("started")], history)
    c.require(x[KEYS].equals(outcome[KEYS]), "OBSTACLE221_LABEL_ALIGNMENT")
    frame = x.merge(outcome, on=KEYS, how="inner", validate="one_to_one")
    eligible = (
        frame.loc[frame.training_eligible.fillna(False)]
        .sort_values(ORDER, kind="stable")
        .reset_index(drop=True)
    )
    receipt = {
        "status": "FORMAL",
        "omissions": long["omissions"],
        "obstacle_race_reasons": {
            str(k): int(v) for k, v in outcome.drop_duplicates("race_id").reason.value_counts().items()
        },
        "obstacle_races": int(fields.race_id.nunique()),
        "races": int(eligible.race_id.nunique()),
        "rows": len(eligible),
    }
    if eligible.empty:
        return None, {**receipt, "status": "NO_ELIGIBLE_RACES"}
    # The checks of `stable_obstacle_model._dataset_rows`.
    model.labels._fast_layout(eligible)
    model.ranking._stage_layout(eligible)
    sizes = frame.groupby("race_id").size()
    c.require(
        eligible.groupby("race_id").size().eq(sizes.loc[eligible.race_id.unique()]).all(),
        "OBSTACLE221_INCOMPLETE_LABEL_FIELD",
    )
    started = jumps & features.entry_status.eq("started")
    cards = features.loc[started, [*KEYS, "idm"]].merge(
        long["comparison"][[*KEYS, *finalist.indices.KYI]], on=KEYS, how="left", validate="one_to_one"
    )
    # `_kyi` joins with how="left": every eligible row must have its card.
    on_card = eligible[KEYS].merge(cards[KEYS], on=KEYS, how="left", indicator=True)
    c.require(on_card["_merge"].eq("both").all(), "OBSTACLE221_ROW_WITHOUT_CARD")
    return (eligible, cards), receipt


def enrich(eligible, cards, history, clocks):
    """Route context, KYI indices, clock and collateral form: the order of `_load_data` + `_production_inputs`."""
    rows = original.RouteHistory(history).project(eligible)
    rows = finalist._kyi(rows, cards)
    version = clock_release.RECIPE["clock_version"]
    projected = clock_study.project(rows, clocks)[:, version]
    rows = rows.assign(**dict(zip(finalist.CLOCK, projected.T, strict=True)))
    return pd.concat([rows, finalist._collateral(rows, history)], axis=1)


def rows_for(archive, days, history, clocks, official=None):
    bases, cards, receipts = [], [], {}
    for day in days:
        built, receipt = day_base(archive, day, history, official)
        receipts[day.isoformat()] = receipt
        if built is not None:
            bases.append(built[0])
            cards.append(built[1])
        print(day, receipt["status"], receipt.get("rows"), flush=True)
    c.require(bool(bases), "OBSTACLE221_NO_ROWS")
    eligible = pd.concat(bases, ignore_index=True)
    c.require(eligible.sort_values(ORDER, kind="stable").index.equals(eligible.index), "OBSTACLE221_ORDER")
    return enrich(eligible, pd.concat(cards, ignore_index=True), history, clocks), receipts


@threadpool_limits.wrap(limits=1)
def build(start, end, output):
    pins = {}
    archive = flat_rows.Archive(pins, start=start, upper=end)
    official, calendar_through = flat_rows.official_days(pins)
    manifest, history, clocks = frozen(pins)
    days = flat_rows.race_days(archive, start, end, official)
    later_history, later_clocks, sed_receipts = formal_results(archive, days)
    history, clocks = extend(history, clocks, later_history, later_clocks)
    rows, receipts = rows_for(archive, days, history, clocks, official)
    through = flat_rows.covered_through(receipts, end, calendar_through)
    rows = rows.loc[rows.race_date.le(through)].reset_index(drop=True)
    c.require(not rows.duplicated(KEYS).any(), "OBSTACLE221_DUPLICATE_ROWS")
    store = ArtifactStore(Path(output).resolve())
    path = store.write_parquet("obstacle-rows.parquet", rows)
    report = {
        "schema": "stable-rollover221-obstacle-rows-v1",
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "covered_through": through,
        "days": receipts,
        "dataset_manifest_sha": manifest["manifest_sha"],
        "history_extension": {
            "formal_sed": sed_receipts,
            "rows": 0 if later_history is None else len(later_history),
            "clock_rows": 0 if later_clocks is None else len(later_clocks),
        },
        "sed_policy": flat_rows.LEGACY_POLICY,
        "coverage_policy": "covered_through = last day with every earlier official race day formal and all official venues present",
        "inputs": pins,
        "code": {
            str(Path(p).relative_to(ROOT)): file_sha(Path(p))
            for p in (__file__, flat_rows.__file__)
        },
        "same_day_jra_odds_in_predictors": False,
        "files": {path.name: file_sha(path)},
    }
    return store.write_json("report.json", seal(report, "report_sha"))


def reference_rows(pins):
    """The obstacle rows `stable_production_training._bootstrap` trains on today."""
    obstacle, morning_rows, _, _, _, receipts = original._load_data(pins)
    obstacle, _ = finalist._production_inputs(obstacle, morning_rows, pins, receipts)
    return obstacle


def _same(reference, rebuilt):
    columns = [col for col in reference.columns if col not in KEYS]
    keys_ok, matched, bad = flat_rows.compare(reference, rebuilt, columns)
    return {
        "rows": len(reference),
        "matched": matched,
        "same_keys": keys_ok,
        "columns": len(columns),
        "missing_in_rebuild": [col for col in reference.columns if col not in rebuilt.columns],
        "differing": bad,
    }


@threadpool_limits.wrap(limits=1)
def verify(year, output):
    pins = {}
    reference = reference_rows(pins)
    reference = reference.loc[reference.race_date.str[:4].eq(str(year))].reset_index(drop=True)
    _, history, clocks = frozen(pins)
    wanted = sorted(date.fromisoformat(d) for d in reference.race_date.unique())
    archive = flat_rows.Archive(pins, start=wanted[0], upper=max(wanted[-1], flat_rows.RECENT_FROM))
    # Every archived day of the year, so that days without eligible obstacle rows are also exercised.
    days = [d for d in flat_rows.race_days(archive, wanted[0], wanted[-1])]
    rebuilt, receipts = rows_for(archive, days, history, clocks)
    rows = _same(reference, rebuilt)
    # The extension path, rebuilt on days the dataset already holds.
    again_history, again_clocks, _ = formal_results(archive, days)
    stamps = set(again_history.race_date)
    old_history = history.loc[history.race_date.isin(stamps)].reset_index(drop=True)
    old_clocks = clocks.loc[clocks.race_date.isin(stamps)].reset_index(drop=True)
    extension = {
        "history": _same(old_history, again_history[old_history.columns]),
        "history_dtypes_equal": bool(again_history[old_history.columns].dtypes.equals(old_history.dtypes)),
        "clocks": _clock_same(old_clocks, again_clocks[old_clocks.columns]),
        "clock_dtypes_equal": bool(again_clocks[old_clocks.columns].dtypes.equals(old_clocks.dtypes)),
    }
    identical = (
        rows["same_keys"] and not rows["differing"] and not rows["missing_in_rebuild"]
        and extension["history"]["same_keys"] and not extension["history"]["differing"]
        and extension["clocks"]["same"] and extension["history_dtypes_equal"] and extension["clock_dtypes_equal"]
    )
    print("rows", rows, "\nextension", extension, flush=True)
    store = ArtifactStore(Path(output).resolve())
    return store.write_json(
        "verify.json",
        seal(
            {
                "year": year,
                "reference": "stable_production_training._bootstrap obstacle rows (via _load_data + _production_inputs)",
                "rows": rows,
                "days": receipts,
                "extension": extension,
                "dtypes_equal": {
                    col: str(reference[col].dtype) == str(rebuilt[col].dtype)
                    for col in reference.columns if col in rebuilt.columns
                },
                "inputs": pins,
                "all_identical": bool(identical),
            },
            "verify_sha",
        ),
    )


def _clock_same(reference, rebuilt):
    """Clock records have no horse_number: compare in the frozen order."""
    key = ["race_date", "race_id", "horse_id"]
    a = reference.sort_values(key, kind="stable").reset_index(drop=True)
    b = rebuilt.sort_values(key, kind="stable").reset_index(drop=True)
    if not a[key].equals(b[key]):
        return {"same": False, "reason": "keys differ", "rows": [len(a), len(b)]}
    bad = {}
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_float_dtype(x):
            n = int((np.asarray(x, float).view(np.int64) != np.asarray(y, float).view(np.int64)).sum())
        else:
            n = int((x.astype("string").fillna("<NA>") != y.astype("string").fillna("<NA>")).sum())
        if n:
            bad[col] = n
    return {"same": not bad, "rows": len(a), "differing": bad}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--start", type=date.fromisoformat, required=True)
    b.add_argument("--end", type=date.fromisoformat, required=True)
    b.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--year", type=int, required=True)
    v.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "build":
        print(build(a.start, a.end, a.output))
    else:
        print(verify(a.year, a.output))


if __name__ == "__main__":
    main()
