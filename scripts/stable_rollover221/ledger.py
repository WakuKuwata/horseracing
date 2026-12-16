"""221 J1c: 学習の材料を 2026-12-24 まで延ばすための、レースと出走馬の台帳。

`scripts/jrdb_archive200/stable_three_year_race_ledger.py`(終わり 2026-12-03 固定)の
1 日分の処理 `_day_rows` をそのまま使う。違うのは BAC(番組)の版の選び方だけ:
同じレースのコースや距離が版によって違うとき(週の途中の版と当日朝の版で芝→ダート変更など)、
元の道具は BAC_TRACK_CONFLICT で止まる。ここでは取得時刻が最も新しい版を
その日の番組として採る。食い違ったレースは報告に残す。

元の道具は一切書き換えない(束縛ファイルの可能性があるため、読むだけ)。

    live/.venv/bin/python -m scripts.stable_rollover221.ledger --start 2026-10-03 --end 2026-12-24 --output <dir>
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from scripts.jrdb_archive200 import long_dataset as archive
from scripts.jrdb_archive200 import morning_dataset as morning
from scripts.jrdb_archive200 import stable_three_year_race_ledger as base
from scripts.jrdb_morning184.common import file_sha, seal

KEYS = base.KEYS
RECENT_FROM = dt.date(2026, 11, 9)


def _track_versions(members):
    """Per race, the (track, distance) of each BAC member, newest first."""
    seen = {}
    for member in sorted(members, key=lambda m: m.acquired_at or "", reverse=True):
        for rid, (record,) in base._by_race(member).items():
            seen.setdefault(rid, []).append(
                ((record.track_code, record.distance), member.acquired_at, member.variant)
            )
    return seen


def resolve_bac(members):
    """Keep only the newest BAC member, when it covers every race of the day.

    Returns (chosen members, conflicts). When no conflict exists the members are
    returned unchanged, so the day is built exactly as the original tool builds it.
    """
    versions = _track_versions(members)
    conflicts = {
        rid: [{"track_distance": list(t), "acquired_at": at, "variant": v} for t, at, v in rows]
        for rid, rows in versions.items()
        if len({t for t, _, _ in rows}) > 1
    }
    if not conflicts:
        return list(members), {}
    newest = max(members, key=lambda m: m.acquired_at or "")
    covered = set(base._by_race(newest))
    morning.require(set(versions) <= covered, "LEDGER221_NEWEST_BAC_INCOMPLETE")
    return [newest], conflicts


def build(root, start, end, output):
    inventory, signed = archive._inventory(root, start, end)
    morning.require(inventory, "NO_VERIFIED_JRDB_DAYS")
    recent = base._recent_members(root, end, max(start, RECENT_FROM))
    races, runners, references, conflicts = [], [], [], {}
    for day in sorted(inventory.keys() | recent.keys()):
        members = {
            kind: [archive._member(root, ref, day) for ref in refs]
            for kind, refs in inventory.get(day, {}).items()
            if kind in base.KINDS
        }
        for kind, captures in recent.get(day, {}).items():
            members.setdefault(kind, []).extend(captures)
        if members.get("BAC"):
            members["BAC"], found = resolve_bac(members["BAC"])
            if found:
                conflicts[day.isoformat()] = found
        day_races, day_runners = base._day_rows(day, members)
        races.extend(day_races)
        runners.extend(day_runners)
        references.extend(
            morning.reference(member) for captures in members.values() for member in captures
        )
    race_frame, runner_frame = pd.DataFrame(races), pd.DataFrame(runners)
    for col in ("track_code", "declared_count", "distance", "started_count"):
        race_frame[col] = race_frame[col].astype("Int16")
    for col in ("track_code", "finish_order"):
        runner_frame[col] = runner_frame[col].astype("Int16")
    for col in ("win", "top2", "top3", "place"):
        runner_frame[col] = runner_frame[col].astype("boolean")
    morning.require(not runner_frame.duplicated(KEYS).any(), "DUPLICATE_LEDGER_RUNNER")
    morning.require(not race_frame.duplicated(KEYS[:2]).any(), "DUPLICATE_LEDGER_RACE")
    store = ArtifactStore(output)
    paths = (
        store.write_parquet("races.parquet", race_frame),
        store.write_parquet("runners.parquet", runner_frame),
        store.write_json("source-members.json", references),
    )
    report = {
        "schema": "stable-rollover221-ledger-v1",
        "period": {"start": start.isoformat(), "end": end.isoformat(), "timezone": "Asia/Tokyo"},
        "base_tool": {"path": str(Path(base.__file__).relative_to(root)), "sha256": file_sha(Path(base.__file__))},
        "bac_policy": "newest acquired BAC member when versions disagree on track or distance",
        "bac_conflicts": conflicts,
        "source_inventory": signed,
        "files": {path.name: file_sha(path) for path in paths},
    }
    return store.write_json("report.json", seal(report, "report_sha"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(build(morning.ROOT, args.start, args.end, args.output.absolute()))


if __name__ == "__main__":
    main()
