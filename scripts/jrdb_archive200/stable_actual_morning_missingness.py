"""Measure acquisition-level and feature-level missingness on signed saved mornings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import stable_forecast as publisher
from . import stable_morning_matched_diagnostics as diagnostic
from . import stable_v12_expanded_morning as expanded
from . import stable_v12_v4_depth_calibration as baseline

c, p, audit = baseline.common, baseline.probe, baseline.audit


def _availability(manifest):
    members = defaultdict(lambda: defaultdict(list))
    for member in publisher.candidate_sources.morning_members(
        baseline.ROOT, publisher.KINDS, lambda _: False
    ):
        members[member.day.isoformat()][member.kind].append(
            publisher.morning.reference(member)
        )
    days = {}
    for stamp, entry in sorted(manifest["days"].items()):
        bound = datetime.fromisoformat(entry["cutoff"])
        details = {}
        for kind in sorted(publisher.KINDS):
            references = members[stamp][kind]
            receipt = entry["morning_sources"].get(kind)
            before = [
                item
                for item in references
                if item["variant"] == "morning"
                and datetime.fromisoformat(item["available_at"]) <= bound
            ]
            after = [
                item
                for item in references
                if item["variant"] == "morning"
                and datetime.fromisoformat(item["available_at"]) > bound
            ]
            c.require(
                receipt is not None and receipt in before,
                "ACTUAL_MISSINGNESS_SELECTED_SNAPSHOT",
            )
            later_editions = [
                item
                for item in after
                if item["member_sha256"] != receipt["member_sha256"]
            ]
            details[kind] = {
                "receipt": receipt,
                "eligible_originals": len(before),
                "later_daily_captures": len(after),
                "distinct_later_payloads": len(
                    {item["member_sha256"] for item in later_editions}
                ),
                "later_distinct_receipts": later_editions,
            }
        days[stamp] = {
            "cutoff": bound.isoformat(),
            "required_kinds": len(details),
            "available_by_cutoff": sum(
                row["eligible_originals"] > 0 for row in details.values()
            ),
            "kinds_with_different_later_daily_original": sum(
                row["distinct_later_payloads"] > 0 for row in details.values()
            ),
            "sources": details,
        }
    return days, sorted(set(members) - set(days))


def _summarize(frame, names):
    by_feature = {}
    for name in names:
        value = frame[name].to_numpy(float)
        by_feature[name] = {
            "mean_share_of_field_missing": float(np.mean(1 - value)),
            "entire_field_missing": int(np.count_nonzero(value == 0)),
            "some_but_not_all_missing": int(
                np.count_nonzero((value > 0) & (value < 1))
            ),
            "all_runners_present": int(np.count_nonzero(value == 1)),
        }
    missing = frame[list(names)].to_numpy(float) < 1
    return {
        "fields": len(frame),
        "runners": int(frame.field_size.sum()),
        "fields_with_any_missing_or_nonapplicable_indicator": int(
            np.count_nonzero(missing.any(axis=1))
        ),
        "fields_with_two_or_more_missing_or_nonapplicable_indicators": int(
            np.count_nonzero(missing.sum(axis=1) >= 2)
        ),
        "by_feature": by_feature,
    }


def run(output):
    pins = {
        str(Path(module)): c.file_sha(Path(module))
        for module in (
            __file__,
            baseline.__file__,
            diagnostic.__file__,
            publisher.candidate_sources.__file__,
        )
    }
    flat, obstacle, panels = baseline._baselines(pins)
    archive_flat, morning_flat = diagnostic._flat_meta(pins)
    archive_jump, morning_jump = diagnostic._jump_meta(pins)
    manifest_path = p.forecast.c.MORNING
    c.require(manifest_path.is_file(), "ACTUAL_MISSINGNESS_MORNING_MANIFEST")
    pinned = publisher.rank._manifest(manifest_path, "jrdb-morning-dataset-v1")
    pins[str(manifest_path)] = c.file_sha(manifest_path)
    acquisitions, other_dates = _availability(pinned)
    output = ArtifactStore(output.resolve())
    collections = {}
    for surface, periods in panels.items():
        if surface == "obstacle":
            saved, archived, originals = periods["morning"], archive_jump, morning_jump
        else:
            saved, _, _, _ = expanded.load(surface, pins)
            archived, originals = archive_flat, morning_flat
        fields, names = diagnostic._field_frame(saved, originals, surface)
        daily = {
            day: _summarize(frame, names)
            for day, frame in fields.groupby("race_date", sort=True)
        }
        history = {}
        for year in ("2025", "2026"):
            earlier, columns = diagnostic._field_frame(periods[year], archived, surface)
            c.require(columns == names, "ACTUAL_MISSINGNESS_FIELDS")
            history[year] = _summarize(earlier, names)
        collections[surface] = {
            "saved_morning_all": _summarize(fields, names),
            "saved_morning_by_day": daily,
            "reconstructed_archive": history,
        }
    repeated_days = [
        stamp
        for stamp, meta in acquisitions.items()
        if meta["kinds_with_different_later_daily_original"]
    ]
    report = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "source_sha": pins,
            "same_day_odds_used": False,
            "saved_morning_provenance": acquisitions,
            "other_default_collector_dates": other_dates,
            "paired_dates_with_different_dimension_corrected_daily_originals": repeated_days,
            "model_comparison_run": False,
            "surface_features": collections,
            "limits": [
                "Field indicators include no prior run or an inapplicable variable as well as missing evidence; a change from the archival feature rates cannot be attributed to publication delays.",
                "Collector inventory is limited to locally verified timestamped originals. Absence of a later record is absence of local paired evidence.",
                "A real delay-masking replay requires varied acquisitions, preferably the same card before and after a changed original; the historic cards here are reconstructed.",
                "No outcomes, odds or model losses were used to tabulate missingness.",
            ],
        },
        "report_sha",
    )
    result = output.write_json("report.json", report)
    print(result, report["report_sha"], len(acquisitions), repeated_days, other_dates)
    print("scope", collections.keys())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
