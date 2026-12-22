"""Rescore fixed candidates on full calendar years of matching JRDB archive fields."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_availability_train as flat_study
from . import stable_hurdle_three_year_cycles as hurdle_study

c, flat = flat_study.c, flat_study.flat
ROOT = flat_study.OUT.parent
OUT = ROOT / "stable-goal-annual-archive-20261205-v2"


@dataclass(frozen=True)
class Comparison:
    source: str
    report: str
    tape: str
    reference: str
    candidate: str
    first_year: int
    last_year: int
    stage: str
    limitations: str


COMPARISONS = {
    "turf": Comparison(
        "stable-goal-turf-long-rival-factorial-20261205-v1",
        "report.json",
        "strict-archive-raw.parquet",
        "adopted_v4",
        "long_v4_category",
        2024,
        2025,
        "foundation",
        "Candidate development reused these years. No paired v16-corrected "
        "archival tape for this candidate.",
    ),
    "dirt": Comparison(
        "stable-goal-dirt-srb-pace-20261205-v1",
        "raw-report.json",
        "archive.parquet",
        "current",
        "srb_pace",
        2024,
        2025,
        "foundation",
        "Reference is the training-adopted margin50 recipe. Candidate development "
        "reused these years. No paired v16-corrected archival tape.",
    ),
    "hurdle_early": Comparison(
        "stable-goal-hurdle-halfyear-archived-2x2-20261205-v1",
        "report.json",
        "archived-raw-predictions.parquet",
        "annual_native_v1",
        "halfyear_full_canonical",
        2019,
        2020,
        "foundation",
        "Early dates fixed outside this candidate's development and previously seen "
        "by other studies. Compares cadence and feature breadth together.",
    ),
    "hurdle_early_cadence_only": Comparison(
        "stable-goal-hurdle-halfyear-archived-2x2-20261205-v1",
        "report.json",
        "archived-raw-predictions.parquet",
        "annual_full_canonical",
        "halfyear_full_canonical",
        2019,
        2020,
        "foundation",
        "Holds the full feature set fixed to isolate cadence.",
    ),
    "hurdle_recent_foundation": Comparison(
        "stable-goal-hurdle-v7-algebra-20261205-v2",
        "report.json",
        "fixed-algebra-predictions.parquet",
        "annual_v1",
        "canonical_v1",
        2024,
        2025,
        "foundation",
        "Uses exactly the same revised archival fields as the corrected comparison.",
    ),
    "hurdle_corrected": Comparison(
        "stable-goal-hurdle-v7-algebra-20261205-v2",
        "report.json",
        "fixed-algebra-predictions.parquet",
        "annual_v7",
        "canonical_v7",
        2024,
        2025,
        "fixed_v7_archive_algebra",
        "These years were reused. Both roots use chronological vintages with the "
        "same offline v7 algebra. Earlier corrected stages were selected on other "
        "historical results. This comparison does not reproduce production data readiness.",
    ),
}


def _source(spec, pins):
    folder = ROOT / spec.source
    report = flat.production._doc(folder / spec.report, "report_sha", pins)
    if spec.tape == "archived-raw-predictions.parquet":
        checksum = report["prediction_file_sha"]
        invariant = report["same_day_odds_mutation_bitwise"]
    elif spec.tape == "fixed-algebra-predictions.parquet":
        checksum = report["tape_sha"]
        invariant = report["same_day_price_mutation_bitwise"]
        c.require(report["both_numeric_gates_pass"], "ANNUAL_V7_PARITY")
    else:
        checksum = report["files"][spec.tape]
        invariant = report.get(
            "same_day_jra_odds_mutation_bitwise",
            report.get("same_day_odds_mutation_bitwise"),
        )
    c.require(invariant is True, "ANNUAL_ARCHIVE_ODDS_INVARIANCE")
    path = folder / spec.tape
    flat._checked_file(path, checksum, pins)
    return path


def _score(frame, spec, *, hurdle):
    c.require(not frame.empty, "ANNUAL_ARCHIVE_CENSUS")
    if hurdle:
        reference, candidate = (
            frame[[f"{arm}_{head}" for head in flat_study.HEADS]].to_numpy(float)
            for arm in (spec.reference, spec.candidate)
        )
        scores = hurdle_study._score(frame, candidate, reference)
        metrics = scores["metrics"]
        delta = {name: metric["delta"] for name, metric in metrics.items()}
        interval = {name: metric["day95"] for name, metric in metrics.items()}
        units = {name: metric["units"] for name, metric in metrics.items()}
    else:
        scores = flat_study.measure(
            frame, reference=spec.reference, arms=(spec.reference, spec.candidate)
        )
        score = scores["arms"][spec.candidate]
        delta, interval = score["delta"], score["paired_day95"]
        units = None
    return {
        "first_matched_date": frame.race_date.min(),
        "last_matched_date": frame.race_date.max(),
        "racing_days": frame.race_date.nunique(),
        "races": frame.race_id.nunique(),
        "runners": len(frame),
        "delta": delta,
        "paired_day95": interval,
        "metric_units": units,
        "all_three_improved": all(
            value is not None and value < 0 for value in delta.values()
        ),
    }


def _window(frame, start, stop, spec, *, hurdle):
    matched = frame.loc[frame.race_date.ge(start) & frame.race_date.lt(stop)]
    matches = _score(matched, spec, hurdle=hurdle)
    c.require(
        (date.fromisoformat(stop) - date.fromisoformat(start)).days >= 365
        and set(matched.race_date.str[:4])
        == {str(y) for y in range(int(start[:4]), int(stop[:4]))},
        "ANNUAL_ARCHIVE_SCOPE",
    )
    return {"start_inclusive": start, "end_exclusive": stop, **matches}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    files = {name: _source(spec, pins) for name, spec in COMPARISONS.items()}
    plan = c.seal(
        {
            "calendar_years": {
                name: asdict(spec) for name, spec in COMPARISONS.items()
            },
            "archival_inputs_only": True,
            "saved_morning_used": False,
            "delta_definition": "candidate loss minus reference loss",
            "outcomes": "JRDB formal results and officially certified paid places",
            "primary": "Evaluate each full January–December window and the combined "
            "consecutive years on the signed common fields.",
            "tape_scope": "Reconstructed historical JRDB inputs with prior-only "
            "foundation fits. Calendar windows contain all signed eligible matches.",
            "source_pins": pins,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    results = {}
    for name, spec in COMPARISONS.items():
        path = files[name]
        frame = flat._order(flat.production._table(path, pins[str(path)], {}))
        c.require(not frame.duplicated(flat_study.KEYS).any(), "ANNUAL_ARCHIVE_KEYS")
        years = range(spec.first_year, spec.last_year + 1)
        panels = {str(year): (f"{year}-01-01", f"{year + 1}-01-01") for year in years}
        panels["combined"] = (
            f"{spec.first_year}-01-01",
            f"{spec.last_year + 1}-01-01",
        )
        results[name] = {
            panel: _window(frame, start, stop, spec, hurdle=name.startswith("hurdle"))
            for panel, (start, stop) in panels.items()
        }
        c.require(
            sum(results[name][str(year)]["races"] for year in years)
            == results[name]["combined"]["races"],
            "ANNUAL_ARCHIVE_POOLED_FIELDS",
        )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "results": results,
                "hurdle_foundation_and_correction_use_same_archival_fields": (
                    files["hurdle_recent_foundation"] == files["hurdle_corrected"]
                ),
                "saved_morning_evaluated_races": 0,
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
