"""Export the signed rolling dirt v13 recipe and exact saved-morning vectors."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_incident_recent_forward as recent
from . import stable_recent_teacher_flat_release as production

p, c, audit = recent.p, recent.c, recent.audit
incident = recent.incident
REFERENCE = p.ROOT / "stable-dirt-incident-recent-forward-20261202-v2"
VECTOR_COLUMNS = [*p.KEYS, *p.forecast.LABELS]


def _vectors(panel, values):
    panel.check(values)
    rows = panel.rows[VECTOR_COLUMNS].copy()
    for prefix, matrix in (("baseline", panel.p), ("candidate", values)):
        rows[[f"{prefix}_{head}" for head in p.HEADS]] = matrix
    return rows


def _check_losses(panel, values, reference, cohort, procedure):
    current = recent._table(panel, values, cohort, procedure)
    expected = reference.loc[
        reference.cohort.eq(cohort) & reference.procedure.eq(procedure), current.columns
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        current, expected, check_dtype=False, rtol=0, atol=1e-11
    )
    return {"races": len(current), "runners": len(panel.rows)}


def _saved_morning(pins, reference):
    manifest_path = production.release_path(production.ROOT)
    manifest = audit._sealed(manifest_path, "release_sha", pins)
    selected = production.serving.release_for(
        production.ROOT, date(2026, 12, 5), now=datetime.now(UTC)
    )
    c.require(
        selected["release_sha"] == manifest["release_sha"]
        and selected["model_version"] == production.MODEL,
        "DIRT_V13_VINTAGE_ACTIVE_RELEASE",
    )
    _, files, _ = production.verify_release(production.ROOT, manifest)
    path = files["morning-predictions.parquet"]
    saved = audit._table(path, manifest["files"][path.name], pins)
    saved = saved.loc[saved.surface.eq("dirt")].reset_index(drop=True)
    old = [f"v12_{head}" for head in p.HEADS]
    new = [f"candidate_{head}" for head in p.HEADS]
    panel = p.Panel(
        saved[VECTOR_COLUMNS].assign(
            **dict(zip(p.HEADS, saved[old].to_numpy().T, strict=True))
        )
    )
    pd.testing.assert_frame_equal(saved[p.KEYS], panel.rows[p.KEYS])
    values = saved[new].to_numpy(float)
    counts = _check_losses(panel, values, reference, "saved_morning", "fixed_2024_h1")
    c.require(
        counts == {"races": 60, "runners": 849}, "DIRT_V13_VINTAGE_MORNING_COVERAGE"
    )
    return _vectors(panel, values), counts, manifest


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    paths = (__file__, recent.__file__, incident.__file__, recent.VINTAGE.__file__)
    pins = {str(Path(path)): c.file_sha(Path(path)) for path in paths}
    report = audit._sealed(REFERENCE / "report.json", "report_sha", pins)
    registration = audit._sealed(
        REFERENCE / "registration.json", "registration_sha", pins
    )
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["release_sha"] == production.PARENT_SHA
        and report["rule_id"] == production.DIRT_RULE
        and registration["recipe"] == production.RECIPES["dirt"]
        and report["same_day_odds_used"] is False
        and pins[str(Path(recent.__file__))]
        == report["source_sha"][str(Path(recent.__file__))],
        "DIRT_V13_VINTAGE_REFERENCE",
    )
    race_losses = audit._table(
        REFERENCE / "dirt-race-losses.parquet", report["race_loss_parquet_sha"], pins
    )
    expected_saved, morning_counts, manifest = _saved_morning(pins, race_losses)
    saved = store.write_parquet("morning-predictions.parquet", expected_saved)
    print("saved morning", morning_counts, flush=True)

    _, _, _, original_registration = incident._screen_binding(pins)
    vintages, cards = recent._validate_history(pins)
    archive, _, refs, _ = incident.prior._archived(pins)
    c.require(
        all(
            original_registration["raw_formal_sed"].get(day) == sha
            for day, sha in refs.items()
        ),
        "DIRT_V13_VINTAGE_SED_HISTORY_DRIFT",
    )
    ledger = incident.prior._ledger(archive)
    counts, outputs = {}, {}
    for year, previous in recent.FOLDS.items():
        blank, test = vintages[previous], vintages[year]
        c.require(
            date.fromisoformat(test.days.min()) - date.fromisoformat(blank.days.max())
            >= timedelta(days=incident.HISTORY_LAG),
            "DIRT_V13_VINTAGE_CHRONOLOGY",
        )
        trained, panel = recent.VINTAGE._dirt_anchors(blank, test, cards, pins)
        coefficients = incident._fixed_fit(trained, ledger, incident.EXPECTED_RULE)
        values, _ = incident._outcome(
            panel, ledger, incident.EXPECTED_RULE, coefficients
        )
        if year == "2022":
            incident._no_odds(
                panel, ledger, incident.EXPECTED_RULE, coefficients, values
            )
        counts[year] = _check_losses(panel, values, race_losses, year, "rolling_refit")
        outputs[year] = _vectors(panel, values)
        print(year, counts[year], flush=True)
    historical = pd.concat(outputs.values(), ignore_index=True)
    c.require(not historical.duplicated(p.KEYS).any(), "DIRT_V13_VINTAGE_OVERLAP")
    archive_predictions = store.write_parquet("predictions.parquet", historical)
    files = {path.name: c.file_sha(path) for path in (archive_predictions, saved)}
    return store.write_json(
        "report.json",
        c.seal(
            {
                "release_sha": manifest["release_sha"],
                "parent_release_sha": production.PARENT_SHA,
                "rule_sha": production.DIRT_RULE,
                "reference_report_sha": report["report_sha"],
                "annual_training": report["dated_preyear_bounds"],
                "yearly": counts,
                "morning": morning_counts,
                "same_day_odds_used": False,
                "source_sha": pins,
                "output_file_sha": files,
                "historical": "Production v13 recipe with previous-year refits. Historical source arrival is unproved.",
                "morning_basis": "Exact deployed v13 prediction vectors on the saved-morning cohort.",
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
