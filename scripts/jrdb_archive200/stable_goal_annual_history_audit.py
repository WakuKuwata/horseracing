"""Compare selected JRDB archive editions with the serving formal-form contract."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_forecast as publisher

c, ROOT = publisher.common, publisher.ROOT
OUT = ROOT / "artifacts/jrdb-morning-dataset/stable-goal-annual-form-availability-20261205-v1"


def audit(output, first, last):
    days, inventory = publisher.long_dataset._inventory(ROOT, first, last)
    store = ArtifactStore(output.resolve())
    c.require(bool(days), "ANNUAL_HISTORY_AUDIT_EMPTY_RANGE")
    location = publisher.serving.artifact_root(ROOT) / "release"
    release = c.sealed(c.read(location / "manifest.json"), "release_sha")
    sources = {}
    for day, files in sorted(days.items()):
        editions = files.get("SED", ())
        c.require(len(editions) <= 1, "ANNUAL_HISTORY_AUDIT_DUPLICATE_ARCHIVE_SED")
        if not editions:
            sources[day.isoformat()] = {"sed_found": False, "formal_detail_gate": False}
            continue
        receipt = editions[0]
        member = publisher.long_dataset._member(ROOT, receipt, day)
        formal = publisher.morning.has_formal_details(member)
        item = {
            "sed_found": True,
            "formal_detail_gate": formal,
            "verified_sed_sha": receipt["sha256"],
            "retrospective_fetch": receipt["fetched_at"],
        }
        if not formal:
            basic, _ = publisher._result_fields(member)
            item["finished_flat_runners_with_a_clock"] = int(
                (basic.finish_order.notna() & basic.finish_time.gt(0)).sum()
            ) if not basic.empty else 0
        sources[day.isoformat()] = item
    years = {}
    for year in range(first.year, last.year + 1):
        assessed = {day: entry for day, entry in sources.items() if day.startswith(str(year))}
        years[str(year)] = {
            "archived_race_dates": len(assessed),
            "formal_detail_gate_passed": sum(entry["formal_detail_gate"] for entry in assessed.values()),
            "missing_sed": sorted(day for day, entry in assessed.items() if not entry["sed_found"]),
            "basic_edition": {
                day: entry["finished_flat_runners_with_a_clock"]
                for day, entry in assessed.items()
                if entry["sed_found"] and not entry["formal_detail_gate"]
            },
        }
    return store.write_json(
        "report.json",
        c.seal(
            {
                "from": first.isoformat(),
                "through": last.isoformat(),
                "archive_identity": inventory,
                "published_form_release_sha": release["release_sha"],
                "current_formal_details": [field.name for field in publisher.morning.SED_FORMAL_DETAILS],
                "classification": years,
                "archive_dates": sources,
                "historic_morning_acquisition_proven": False,
                "predictions_or_scores_computed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2018, 1, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2026, 11, 8))
    args = parser.parse_args()
    print(audit(args.output, args.first, args.last), flush=True)
