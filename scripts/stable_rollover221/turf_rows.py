"""221 J1: 芝の土台の学習行(`long-rival-training`)を、平地の新しい行の分だけ延ばす(本番には触らない)。

芝の土台(`stable_turf_annual_adopted_runtime`)の木 2 本と埋め込みは、
`stable-goal-turf-v4-long-history-20261205-v1/long-rival-training.parquet`(2007-01-06〜2026-11-01・芝とダート)
で学習する。列は、平地の学習行の列に、相手と展開の 23 列(`stable_flat_rival_base_study._project`)を足したもの。

ここでは `flat_rows` で作った新しい平地の行(2026-11-07〜)に、同じ関数
(`stable_goal_turf_long_graph_inputs._fit_input`)で 23 列を足す。過去走の台帳は、
release の form に後の日の確定版 SED を足したもの(`Archive.official_history`。11-07・08 は古い確定版)。
どの値も 7 日前までの結果だけで決まる。

照合(`verify`):
- (a) long-rival-training の 2016 年以降の平地の列が、今の学習行(`_bootstrap`)と一致する。
- (b) 2026 年の 11-01 までの行の 23 列を、延ばした台帳で計算し直して一致する。
- (c) 2026 年の行と新しい行を 1 つのまとまりで計算しても、別々に計算した値と一致する(まとめ方で値が変わらない)。

    live/.venv/bin/python -m scripts.stable_rollover221.turf_rows build --flat <flat_rows の出力> --output <dir>
    live/.venv/bin/python -m scripts.stable_rollover221.turf_rows verify --base <packet base> --flat <flat_rows の出力> --output <dir>
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from scripts.jrdb_archive200 import stable_goal_turf_long_graph_inputs as history
from scripts.jrdb_morning184.common import file_sha

from . import flat_rows

c, flat = flat_rows.c, flat_rows.flat
rivals = history.rivals
KEYS = flat_rows.KEYS
ROOT = flat_rows.ROOT
LONG_DIR = history.OUT
TURF = [*rivals.FOLLOW, *rivals.REMATCH, *rivals.PACE]


def long_rows(pins, columns=None):
    inputs = flat.production._doc(LONG_DIR / "inputs.json", "input_sha", pins)
    name = "long-rival-training.parquet"
    path = flat._checked_file(LONG_DIR / name, inputs["files"][name], pins)
    return pd.read_parquet(path, columns=columns)


def raw_ledger(archive, last_day, official):
    """Form rows (release form + later formal SED) available for `last_day`, with a gap check."""
    (form, _), later = archive.official_history(last_day)
    limit = (last_day - timedelta(days=rivals.LAG)).isoformat()
    base_end = archive.base_form.race_date.max()
    have = set(form.race_date)
    missing = sorted(
        d.isoformat() for d in official if base_end < d.isoformat() <= limit and d.isoformat() not in have
    )
    c.require(not missing, f"TURF221_FORM_DAYS_MISSING: {missing}")
    columns = list(dict.fromkeys([*KEYS, *rivals.style.RAW]))
    receipts = []
    for m in later:
        if m.day.isoformat() <= base_end:
            continue
        c.require(flat_rows.morning.has_formal_details(m), f"TURF221_SED_NOT_FORMAL: {m.day}")
        flat_census, obstacle_races, dropped = _census(m)
        added = form.loc[form.race_date.eq(m.day.isoformat())].groupby("race_id").size().to_dict()
        # The form holds turf and dirt only; every other race of the file is an obstacle race.
        c.require(added == flat_census, f"TURF221_FORM_CENSUS: {m.day}")
        receipts.append({**archive.traces[f"{m.day}/SED"], "day": m.day.isoformat(),
                         "flat_races": len(flat_census), "flat_runners": int(sum(flat_census.values())),
                         "obstacle_races": obstacle_races, "records_not_started": dropped})
    return form[columns], receipts


def _census(member):
    """Turf/dirt runner records per race, and the obstacle races, of a SED file.

    Read with the obstacle tool's own SED decoder (not the form parser). Every race of the
    file must be decoded, so a skipped race cannot go unnoticed. Both decoders drop the
    records of horses that did not start (e.g. 2026-11-14 race 12, horse 11 scratched), so
    the runner counts are compared on the decoded rows.
    """
    from . import obstacle_rows

    native = obstacle_rows.native
    records, rejected, _ = native.split_records(member.raw, native.LAYOUT.data_length)
    c.require(not rejected, "TURF221_SED_FRAMING")
    in_file = {}
    for _, _, raw in records:
        rid = native.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        c.require(rid is not None, f"TURF221_SED_KEY: {member.day}")
        in_file[rid] = in_file.get(rid, 0) + 1
    decoded = native._history_frame(native.sed_history(member))
    counts = decoded.groupby("race_id").size().to_dict()
    c.require(set(counts) == set(in_file), f"TURF221_SED_RACE_SKIPPED: {member.day}")
    dropped = {r: in_file[r] - counts[r] for r in counts if in_file[r] != counts[r]}
    c.require(all(n > 0 for n in dropped.values()), f"TURF221_SED_DECODE: {member.day}")
    tracks = decoded.groupby("race_id").track_code.agg(lambda s: set(s.astype(int)))
    c.require(tracks.map(len).eq(1).all() and set().union(*tracks) <= {1, 2, 3}, f"TURF221_SED_TRACK: {member.day}")
    track = tracks.map(min)
    flat_census = {rid: n for rid, n in counts.items() if track[rid] in (1, 2)}
    return flat_census, sorted(rid for rid in counts if track[rid] == 3), dropped


def _flat(flat_dir, pins):
    flat_dir = Path(flat_dir).resolve()
    report = flat.production._doc(flat_dir / "report.json", "report_sha", pins)
    path = flat._checked_file(flat_dir / "flat-rows.parquet", report["files"]["flat-rows.parquet"], pins)
    return report, pd.read_parquet(path)


def _base_columns(reference):
    return [col for col in reference.columns if col not in TURF]


@threadpool_limits.wrap(limits=1)
def build(flat_dir, output):
    pins = {}
    report, rows = _flat(flat_dir, pins)
    reference = long_rows(pins)
    base_columns = _base_columns(reference)
    missing = [col for col in base_columns if col not in rows.columns]
    c.require(not missing, f"TURF221_FLAT_COLUMNS_MISSING: {missing}")
    c.require(rows.race_date.min() > reference.race_date.max(), "TURF221_OVERLAP")
    first, last = (date.fromisoformat(d) for d in (rows.race_date.min(), rows.race_date.max()))
    archive = flat_rows.Archive(pins, start=first, upper=last)
    official, _ = flat_rows.official_days(pins)
    raw, receipts = raw_ledger(archive, last, official)
    projected = history._fit_input(flat._order(rows[base_columns]), raw)
    projected, cast = _align(projected[reference.columns], reference.dtypes)
    store = ArtifactStore(Path(output).resolve())
    path = store.write_parquet("turf-rows.parquet", projected)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "schema": "stable-rollover221-turf-long-rows-v1",
                "flat_report_sha": report["report_sha"],
                "covered_through": report["covered_through"],
                "rows": len(projected),
                "races": int(projected.race_id.nunique()),
                "turf_races": int(projected.loc[projected.track_code.eq(1), "race_id"].nunique()),
                "form_through": raw.race_date.max(),
                "form_formal_sed": receipts,
                "cast": cast,
                "inputs": pins,
                "code": {
                    str(Path(p).resolve().relative_to(ROOT)): file_sha(Path(p))
                    for p in (__file__, flat_rows.__file__, history.__file__, rivals.__file__)
                },
                "same_day_jra_odds_in_predictors": False,
                "files": {path.name: file_sha(path)},
            },
            "report_sha",
        ),
    )


def _align(rows, dtypes):
    """Cast to the long-rows dtypes; widen a numpy integer column with missing values to float64."""
    from . import packet

    cast = {}
    for col, want in dtypes.items():
        have = rows[col].dtype
        if have == want:
            continue
        target = want
        if getattr(want, "kind", "") in "iu" and rows[col].isna().any():
            target = "float64"
        after = rows[col].astype(target)
        c.require(packet._same_values(rows[col], after), f"TURF221_LOSSY_CAST: {col}")
        rows[col] = after
        cast[col] = f"{have} -> {target}"
    return rows, cast


@threadpool_limits.wrap(limits=1)
def verify(base_dir, flat_dir, output):
    pins = {}
    reference = long_rows(pins)
    base_columns = _base_columns(reference)
    result = {}

    # (a) The 2016+ flat columns of the long rows are the current training rows.
    base_dir = Path(base_dir).resolve()
    base_report = flat.production._doc(base_dir / "report.json", "report_sha", pins)
    record = base_report["files"]["flat"]
    boot = pd.read_parquet(flat._checked_file(base_dir / record["path"], record["sha256"], pins))
    modern = reference.loc[reference.race_date.ge(boot.race_date.min())]
    shared = [col for col in base_columns if col in boot.columns and col not in KEYS]
    keys_ok, matched, bad = flat_rows.compare(boot[[*KEYS, *shared]], modern[[*KEYS, *shared]], shared)
    result["a_flat_columns"] = {
        "rows": len(modern), "matched": matched, "same_keys": keys_ok,
        "columns": len(shared), "differing": bad,
        "long_only_columns": [col for col in base_columns if col not in boot.columns],
    }
    print("a", result["a_flat_columns"], flush=True)

    # (b) 2026 rows through 11-01 re-projected with the extended ledger.
    _, new = _flat(flat_dir, pins)
    last = date.fromisoformat(new.race_date.max())
    archive = flat_rows.Archive(pins, start=date(2026, 1, 1), upper=last)
    official, _ = flat_rows.official_days(pins)
    raw, _ = raw_ledger(archive, last, official)
    year = flat._order(reference.loc[reference.race_date.str[:4].eq("2026")].reset_index(drop=True))
    again = history._fit_input(year[base_columns], raw)
    keys_ok, matched, bad = flat_rows.compare(year[[*KEYS, *TURF]], again[[*KEYS, *TURF]], TURF)
    result["b_2026_reprojected"] = {"rows": len(year), "matched": matched, "same_keys": keys_ok, "differing": bad}
    print("b", result["b_2026_reprojected"], flush=True)

    # (c) One batch for 2026 + new rows equals the separate batches.
    separate = history._fit_input(flat._order(new[base_columns]), raw)
    together = history._fit_input(
        flat._order(pd.concat([year[base_columns], new[base_columns]], ignore_index=True)), raw
    )
    expected = flat._order(pd.concat([year[[*KEYS, *TURF]], separate[[*KEYS, *TURF]]], ignore_index=True))
    keys_ok, matched, bad = flat_rows.compare(expected, together[[*KEYS, *TURF]], TURF)
    result["c_batching"] = {"rows": len(together), "matched": matched, "same_keys": keys_ok, "differing": bad}
    print("c", result["c_batching"], flush=True)

    identical = all(r["same_keys"] and not r["differing"] for r in result.values())
    store = ArtifactStore(Path(output).resolve())
    return store.write_json(
        "verify.json",
        c.seal({"checks": result, "inputs": pins, "all_identical": bool(identical)}, "verify_sha"),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--flat", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--base", type=Path, required=True)
    v.add_argument("--flat", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.action == "build":
        print(build(a.flat, a.output))
    else:
        print(verify(a.base, a.flat, a.output))


if __name__ == "__main__":
    main()
