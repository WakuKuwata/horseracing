"""Compare the locked dirt incident recipe over recent out-of-year seasons."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_trip_incident_unseen_2023 as incident
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as base

p, c, audit = incident.p, incident.c, incident.audit
ARCHIVE = ("2023", "2024", "2025", "2026")
FOLDS = {
    "2022": "2021",
    **dict(zip(ARCHIVE, ("2022", "2023", "2024", "2025"), strict=True)),
}
ID = incident.ID
CARRIED = p.ROOT / "stable-trip-incident-unseen-2023-20261202-v2"
NOVEMBER = p.ROOT / "stable-fixed-dirt-incident-november-20261202-v2"
VINTAGE = incident.vintage
PREVIOUS = VINTAGE.dirt.parents.vintage22
METRICS = (*p.METRICS, "runner_win_brier")


def _validate_history(pins):
    source = p.forecast.dirt.t.HISTORY
    report = audit._sealed(p.INPUT / "report.json", "report_sha", pins)
    registration = audit._sealed(
        p.INPUT / "registration.json", "registration_sha", pins
    )
    pins[str(source)] = c.file_sha(source)
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and registration["market_prices_at_target_used"] is False
        and report["sources"][str(source)] == pins[str(source)],
        "DIRT_RECENT_V7_BINDING",
    )
    anchors = {
        y: panel for (s, y), panel in p._prepared() if s == "dirt" and y in ARCHIVE
    }
    for year in ARCHIVE:
        file = p.INPUT / f"{year}/forecasts.parquet"
        pins[str(file)] = c.file_sha(file)
        c.require(
            report["outputs"][f"{year}/forecasts.parquet"] == pins[str(file)],
            "DIRT_RECENT_V7_BYTES",
        )
    reference = audit._sealed(PREVIOUS.VINTAGE / "report.json", "report_sha", pins)
    archive = "dirt/forecasts.parquet"
    anchors["2022"] = p.Panel(
        audit._table(PREVIOUS.VINTAGE / archive, reference["outputs"][archive], pins)
    )
    older = VINTAGE.dirt.parents.vintage
    vintages, earlier_refs, history_sha = older._older_panels()
    dir_dirt, _ = older.older.SOURCES["dirt"]
    old_reference = audit._sealed(dir_dirt / "report.json", "report_sha", pins)
    old_name = "2021/predictions.parquet"
    old_path = p.roi._pinned(dir_dirt, old_reference, old_name)
    pins[str(old_path)] = c.file_sha(old_path)
    c.require(
        old_reference["report_sha"] == earlier_refs["dirt"]
        and history_sha == pins[str(source)],
        "DIRT_RECENT_OLDER_REFERENCE",
    )
    anchors["2021"] = vintages["dirt", "2021"]
    columns = list(
        dict.fromkeys(
            [*p.KEYS, "track_code", "distance", *base.v11.research.pace.RAW_FEATURES]
        )
    )
    cards = pd.read_parquet(
        source, columns=columns, filters=[("race_date", ">=", "2021-01-01")]
    )
    return anchors, cards


def _table(anchor, candidate, part, procedure):
    anchor.check(candidate)
    proposed = p.accuracy._events(anchor.rows, candidate, anchor.labels)
    original = {m: anchor.base[m] for m in p.METRICS}
    new = {m: proposed[m] for m in p.METRICS}
    target = anchor.rows.win.to_numpy(bool)
    for values, collection in ((anchor.p, original), (candidate, new)):
        collection["runner_win_brier"] = (
            np.add.reduceat(np.square(values[:, 0] - target), anchor.starts),
            anchor.sizes,
        )
    keys = anchor.rows.iloc[anchor.starts][p.KEYS[:2]].reset_index(drop=True)
    summary = keys.assign(procedure=procedure, cohort=part)
    for m in METRICS:
        left, count = original[m]
        right, test = new[m]
        np.testing.assert_array_equal(count, test)
        summary[f"{m}_base_sum"] = left
        summary[f"{m}_candidate_sum"] = right
        summary[f"{m}_weight"] = count
    summary["changed"] = np.logical_or.reduceat(
        (np.abs(candidate - anchor.p) > 1e-12).any(axis=1), anchor.starts
    )
    return summary


def _scored(rows):
    c.require(
        not rows.empty and not rows.duplicated(subset=p.KEYS[:2]).any(),
        "DIRT_RECENT_SCORE_OVERLAP_OR_EMPTY",
    )
    daily = (
        rows.drop(columns=["changed", "procedure", "cohort", "race_id"])
        .groupby("race_date", sort=True)
        .sum()
    )
    # Resample hosting days independently within each testing year to preserve
    # the original year proportions and dependence among races of the same day.
    partitions = tuple(
        frame for _, frame in daily.groupby(daily.index.astype(str).str[:4], sort=True)
    )
    rng = np.random.default_rng(20261202)
    samples = [
        rng.integers(len(frame), size=(8000, len(frame))) for frame in partitions
    ]
    bounds, point, incumbent, updated, denominator = {}, {}, {}, {}, {}
    for m in METRICS:
        left, right, weight = (
            f"{m}_{key}" for key in ("base_sum", "candidate_sum", "weight")
        )
        denominator[m] = int(rows[weight].sum())
        incumbent[m] = float(rows[left].sum() / denominator[m])
        updated[m] = float(rows[right].sum() / denominator[m])
        point[m] = updated[m] - incumbent[m]
        ns, ds = np.zeros(8000), np.zeros(8000)
        for frame, draw in zip(partitions, samples, strict=True):
            ns += (frame[right] - frame[left]).to_numpy()[draw].sum(axis=1)
            ds += frame[weight].to_numpy()[draw].sum(axis=1)
        bounds[m] = np.quantile(ns / ds, [0.025, 0.975]).tolist()
    return {
        "races": len(rows),
        "changed_races": int(rows.changed.sum()),
        "race_days": len(daily),
        "denominators": denominator,
        "incumbent": incumbent,
        "candidate": updated,
        "delta": point,
        "all_three_improve": max(point[m] for m in p.METRICS) < 0,
        "all_three_95pct_upper_below_zero": max(bounds[m][1] for m in p.METRICS) < 0,
        "paired_day95": bounds,
    }


def _assert_known(report, expected):
    np.testing.assert_allclose(
        [report["delta"][m] for m in METRICS],
        [expected["delta"][m] for m in p.METRICS]
        + [expected["runner_win_brier_delta"]],
        atol=1e-12,
        rtol=0,
    )
    c.require(report["races"] == expected["races"], "DIRT_RECENT_KNOWN_SCOPE")


def _packed(values):
    return {
        (
            incident.EXPECTED_RULE["family"],
            incident.EXPECTED_RULE["penalty"],
            incident.EXPECTED_RULE["mode"],
        ): np.asarray(values)
    }


def _november(pins, flat):
    report = audit._sealed(NOVEMBER / "report.json", "report_sha", pins)
    registration = audit._sealed(
        NOVEMBER / "registration.json", "registration_sha", pins
    )
    c.require(
        report["registration_sha"] == registration["registration_sha"]
        and report["v12_release_sha"] == flat["release_sha"]
        and report["rule_sha"] == ID
        and report["same_day_odds_used"] is False,
        "DIRT_RECENT_NOVEMBER_BINDING",
    )
    vectors = audit._table(
        NOVEMBER / "probabilities.parquet", report["probabilities_sha"], pins
    )
    anchor = base._panel(vectors, base._p(vectors, "v12"))
    values = base._p(anchor.rows, "candidate")
    summary = _table(anchor, values, "2026_november_additional", "fixed_2024_h1")
    expected = (
        report["results"]["whole"]
        if "whole" in report["results"]
        else report["results"]["all"]
    )
    _assert_known(_scored(summary), expected)
    return summary


def _saved(pins, prior, flat):
    panel, _, extra, _ = morning.load("dirt", pins)
    key = prior["results"]["dirt"]["morning_vectors_sha"]
    rows = audit._table(incident.SOURCE / "dirt-morning-vectors.parquet", key, pins)
    rows = rows.loc[rows.rule.eq(ID)]
    np.testing.assert_array_equal(
        rows[p.KEYS].to_numpy(object), panel.rows[p.KEYS].to_numpy(object)
    )
    np.testing.assert_array_equal(base._p(rows, "base"), panel.p)
    values = base._p(rows, "candidate")
    frame = _table(panel, values, "saved_morning", "fixed_2024_h1")
    for tag, mask in (
        ("morning", np.ones(len(frame), bool)),
        ("morning_original", ~extra),
        ("morning_additional", extra),
    ):
        _assert_known(
            _scored(frame.loc[mask]), prior["results"]["dirt"]["periods"][tag][ID]
        )
    frame["saved_additional"] = extra
    c.require(
        prior["flat_release_sha"] == flat["release_sha"], "DIRT_RECENT_SAVED_BINDING"
    )
    return frame


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module)): c.file_sha(Path(module))
        for module in (__file__, incident.__file__, VINTAGE.__file__)
    }
    original, original_selection, old, original_registration = incident._screen_binding(
        pins
    )
    validated = audit._sealed(CARRIED / "report.json", "report_sha", pins)
    record = audit._sealed(CARRIED / "registration.json", "registration_sha", pins)
    c.require(
        record["registration_sha"] == validated["registration_sha"]
        and record["saved_previous_selection_sha"]
        == original_selection["selection_sha"]
        and record["immutable_recipe"] == incident.EXPECTED_RULE
        and c.digest(record["immutable_recipe"]) == ID,
        "DIRT_RECENT_FROZEN_RULE",
    )
    register = c.seal(
        {
            "rule_id": ID,
            "recipe": incident.EXPECTED_RULE,
            "previous_selection_sha": original_selection["selection_sha"],
            "base_model_release_sha": original["flat_release_sha"],
            "protocol": {
                "rolling_refit": "Each test year uses v7 chronological forecast vintages and the v8–v12-shaped upper layers and fixed challenger recipe trained on the immediately preceding year.",
                "fixed_2024_h1": "Exact current v12 plus the 2024 H1 coefficient reconstruction for 2025–2026; November 14–15 and stored morning fields are separate.",
                "main": "Score pooled held-out 2022–2024 and 2023–2025 on actual race/runner denominators, with year-level detail and sensitivity excluding the recipe-selection year 2024. Report 2026 separately.",
            },
            "all_years_treatment": {
                "fit_years": FOLDS,
                "recipe_selection_preexposure": "The single recipe was originally chosen with 2024 H2 results; replay fits do not use any target-year result, but 2024 is retained only with this disclosure and a leave-year-out sensitivity.",
            },
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", register)
    vintages, cards = _validate_history(pins)
    archive, _, refs, _ = incident.prior._archived(pins)
    c.require(
        all(
            original_registration["raw_formal_sed"].get(day) == sha
            for day, sha in refs.items()
        ),
        "DIRT_RECENT_SED_HISTORY_DRIFT",
    )
    ledger = incident.prior._ledger(archive)
    flat, _, live = base._baselines(pins)
    c.require(
        flat["release_sha"] == original["flat_release_sha"],
        "DIRT_RECENT_REFERENCE_BINDING",
    )
    saved_recipe = _packed(record["reconstructed_2024_h1_coefficients"])
    rolling, fixed, dates = {}, {}, {}
    for year, fit in register["all_years_treatment"]["fit_years"].items():
        blank, test = vintages[fit], vintages[year]
        c.require(
            date.fromisoformat(test.days.min()) - date.fromisoformat(blank.days.max())
            >= timedelta(days=incident.HISTORY_LAG),
            "DIRT_RECENT_PREYEAR_EVALUATION",
        )
        trained, validation = VINTAGE._dirt_anchors(blank, test, cards, pins)
        coefficients = incident._fixed_fit(trained, ledger, incident.EXPECTED_RULE)
        values, _ = incident._outcome(
            validation, ledger, incident.EXPECTED_RULE, coefficients
        )
        incident._no_odds(
            validation, ledger, incident.EXPECTED_RULE, coefficients, values
        )
        rolling[year] = _table(validation, values, year, "rolling_refit")
        dates[year] = {
            "fit_first": str(trained.days.min()),
            "fit_last": str(trained.days.max()),
            "test_first": str(validation.days.min()),
            "test_last": str(validation.days.max()),
            "fit_races": len(trained.sizes),
        }
        print(year, _scored(rolling[year])["delta"], flush=True)
        if year in ("2025", "2026"):
            actual = live["dirt"][year]
            values, _ = incident._outcome(
                actual, ledger, incident.EXPECTED_RULE, saved_recipe
            )
            incident._no_odds(
                actual, ledger, incident.EXPECTED_RULE, saved_recipe, values
            )
            fixed[year] = _table(actual, values, year, "fixed_2024_h1")
            _assert_known(
                _scored(fixed[year]), original["results"]["dirt"]["periods"][year][ID]
            )
    _assert_known(
        _scored(rolling["2023"]),
        validated["results"]["2022_rolling_refit_2023"]["whole"],
    )
    _assert_known(_scored(rolling["2022"]), old["results"]["2022"]["estimate"])
    new = _november(pins, flat)
    saved = _saved(pins, original, flat)
    yearly = {
        "rolling_refit": {year: _scored(values) for year, values in rolling.items()},
        "fixed_2024_h1": {year: _scored(values) for year, values in fixed.items()},
    }
    aggregate = {
        "teacher_2022_24": _scored(
            pd.concat([rolling[k] for k in ("2022", "2023", "2024")])
        ),
        "teacher_without_recipe_selection_2022_24": _scored(
            pd.concat([rolling[k] for k in ("2022", "2023")])
        ),
        "teacher_2023_25": _scored(
            pd.concat([rolling[k] for k in ("2023", "2024", "2025")])
        ),
        "teacher_without_recipe_selection_2023_25": _scored(
            pd.concat([rolling[k] for k in ("2023", "2025")])
        ),
        "all_2022_26": _scored(pd.concat(list(rolling.values()))),
        "fixed_2025_26": _scored(pd.concat(list(fixed.values()))),
        "fixed_2026_november_additional": _scored(new),
        "fixed_2026_with_november": _scored(pd.concat([fixed["2026"], new])),
        "fixed_saved_morning": _scored(saved),
        "fixed_saved_morning_additional": _scored(saved.loc[saved.saved_additional]),
    }
    table = pd.concat(
        [*rolling.values(), *fixed.values(), new, saved], ignore_index=True
    )
    vectors = store.write_parquet("dirt-race-losses.parquet", table)
    path = store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": register["registration_sha"],
                "source_sha": pins,
                "rule_id": ID,
                "release_sha": flat["release_sha"],
                "dated_preyear_bounds": dates,
                "yearly": yearly,
                "aggregate": aggregate,
                "race_loss_parquet_sha": c.file_sha(vectors),
                "same_day_odds_used": False,
                "historical_arrival_proven": False,
                "production_changed": False,
            },
            "report_sha",
        ),
    )
    print(path, flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
