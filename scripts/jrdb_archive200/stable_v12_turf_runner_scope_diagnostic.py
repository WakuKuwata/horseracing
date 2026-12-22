"""Localize the fixed v12 turf runner-reliability forecast's gains and losses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_morning_matched_diagnostics as matching
from . import stable_v12_runner_reliability as study

p, c, a = study.p, study.common, study.audit
KEYS, HEADS, METRICS = study.KEYS, study.HEADS, p.METRICS
REF = p.ROOT / "stable-v12-runner-reliability-20261202-v1"
CANDIDATE = "8f54127f27bb81728c009e3f28097ae2b1a8132cf4e69f362ce0d462d07003f9"
CONTROL = f"paired_{CANDIDATE}"
PERIODS = ("2025", "2026", "morning")
COLUMNS = ("track_code", "distance", "joken_code")
ALL_METRICS = (*METRICS, "runner_win_brier")


def _bins(panel, inputs, evidence):
    rows = panel.rows[KEYS].merge(
        inputs[[*KEYS, *COLUMNS]], on=KEYS, validate="one_to_one", how="left"
    )
    pd.testing.assert_frame_equal(panel.rows[KEYS], rows[KEYS], check_dtype=False)
    c.require(
        rows.track_code.eq(p.SURFACES["turf"]).all()
        and rows.distance.gt(0).all()
        and rows.joken_code.notna().all(),
        "TURF_RUNNER_SCOPE_NATIVE_CARD",
    )
    field = rows.iloc[panel.starts][KEYS[:2]].reset_index(drop=True)
    meters = rows.distance.to_numpy(int)
    cls = rows.joken_code.astype(str).str.strip().to_numpy(str)
    for values in (meters, cls):
        np.testing.assert_array_equal(values, values[panel.starts][panel.races])
    same_surface = (
        np.add.reduceat((evidence[:, 6] > 0).astype(float), panel.starts) / panel.sizes
    )
    any_history = (
        np.add.reduceat((evidence[:, 5] > 0).astype(float), panel.starts) / panel.sizes
    )
    recent_effective = (
        np.add.reduceat((evidence[:, 5] >= 2).astype(float), panel.starts) / panel.sizes
    )
    field["distance"] = meters[panel.starts]
    field["trip"] = np.asarray(("short", "middle", "long"))[
        np.digitize(field.distance.to_numpy(int), [1401, 2001])
    ]
    field["native_class"] = cls[panel.starts]
    field["class_group"] = np.select(
        [field.native_class.isin(["A1", "A2", "A3"]), field.native_class.eq("OP")],
        ["novice", "open"],
        default="conditional_or_other",
    )
    for key, raw in (
        ("eligible_turf", same_surface),
        ("eligible_any", any_history),
        ("effective_two", recent_effective),
    ):
        field[key] = raw
    field["turf_history"] = np.asarray(
        ("under_60pct", "60_to_under_80pct", "80pct_plus")
    )[np.digitize(same_surface, [0.60, 0.80])]
    field["trip_by_turf_history"] = field.trip.str.cat(field.turf_history, sep="/")
    field["class_by_turf_history"] = field.class_group.str.cat(
        field.turf_history, sep="/"
    )
    return field


def _race_scores(panel, values):
    recorded = p.accuracy._events(panel.rows, values, panel.labels)
    actual = panel.rows.win.to_numpy(float)
    per_runner = np.square(values[:, 0] - actual)
    return {
        **{m: recorded[m] for m in METRICS},
        "runner_win_brier": (np.add.reduceat(per_runner, panel.starts), panel.sizes),
    }


def _store_panel(field, panel, predictions):
    previous = _race_scores(panel, panel.p)
    revised = _race_scores(panel, predictions[CANDIDATE])
    control = _race_scores(panel, predictions[CONTROL])
    for metric in ALL_METRICS:
        n0, den = previous[metric]
        n1, d1 = revised[metric]
        nc, dc = control[metric]
        np.testing.assert_array_equal(den, d1)
        np.testing.assert_array_equal(den, dc)
        field[f"{metric}_den"] = den
        field[f"{metric}_v12"] = n0
        field[f"{metric}_candidate"] = n1
        field[f"{metric}_field_control"] = nc
    return field


def _rescore(cohort):
    ages = cohort.race_date.to_numpy(str)
    reference = {}
    baselines = {"v12": "v12", "same_field_strength": "field_control"}
    for title, column in baselines.items():
        result = {}
        for metric in ALL_METRICS:
            den = cohort[f"{metric}_den"].to_numpy(float)
            prior = cohort[f"{metric}_{column}"].to_numpy(float)
            actual = cohort[f"{metric}_candidate"].to_numpy(float)
            if not den.sum() > 0:
                result[metric] = None
                continue
            change = actual - prior
            result[metric] = {
                "comparator": float(prior.sum() / den.sum()),
                "candidate": float(actual.sum() / den.sum()),
                "delta": float(change.sum() / den.sum()),
                "paired_day95": matching._paired_day(change, den, ages),
                "leave_one_day_directions": {
                    str(day): float(change[ages != day].sum() / den[ages != day].sum())
                    for day in np.unique(ages)
                    if den[ages != day].sum() > 0
                },
            }
        reference[title] = result
    return {
        "races": len(cohort),
        "days": int(cohort.race_date.nunique()),
        "mean_same_turf_history": float(cohort.eligible_turf.mean()),
        "mean_any_history": float(cohort.eligible_any.mean()),
        "mean_two_effective": float(cohort.effective_two.mean()),
        "comparisons": reference,
    }


def _verify_replay(source, selection, parent, pins):
    report = a._sealed(source / "report.json", "report_sha", pins)
    registration = a._sealed(source / "registration.json", "registration_sha", pins)
    proof = a._sealed(source / "turf-selection.json", "selection_sha", pins)
    assert parent["release_sha"] == report["release_sha"] == registration["release_sha"]
    assert (
        proof["registration_sha"]
        == report["registration_sha"]
        == registration["registration_sha"]
    )
    result = report["results"]["turf"]
    assert proof["selection_sha"] == result["selection_sha"]
    assert proof["locked"][CANDIDATE] == result["fixed"][CANDIDATE]
    assert registration["rules"][CANDIDATE] == proof["locked"][CANDIDATE]
    assert (
        report["same_day_odds_used"] is False
        and registration["same_day_odds_used"] is False
    )
    selection.update(proof)
    vectors = a._table(
        source / "turf-morning-vectors.parquet",
        result["morning_vectors_sha"],
        pins,
    )
    return result, vectors, report["report_sha"]


def _period_rows(group):
    return {
        "2025": group.loc[group.period.eq("2025")],
        "2026": group.loc[group.period.eq("2026")],
        "archive_pooled": group.loc[group.period.isin(["2025", "2026"])],
        "morning_all": group.loc[group.period.eq("morning")],
        "morning_original": group.loc[group.period.eq("morning") & ~group.additional],
        "morning_additional": group.loc[group.period.eq("morning") & group.additional],
    }


def _evaluate_fields(races, parent):
    partitions = {
        "trip": "trip",
        "native_class": "native_class",
        "class_group": "class_group",
        "turf_history": "turf_history",
        "trip_by_turf_history": "trip_by_turf_history",
        "class_by_turf_history": "class_by_turf_history",
    }
    all_results = {}
    full = _period_rows(races)
    all_results["all"] = {"all": {k: _rescore(rows) for k, rows in full.items()}}
    for name, key in partitions.items():
        all_results[name] = {
            str(level): {
                k: _rescore(rows)
                for k, rows in _period_rows(group).items()
                if len(rows)
            }
            for level, group in races.groupby(key, sort=True)
        }
    previous_paired = parent["vs_equal_strength_field_control"]
    for period in (
        "2025",
        "2026",
        "morning_all",
        "morning_original",
        "morning_additional",
    ):
        row = all_results["all"]["all"][period]
        original = parent["scores"][period][CANDIDATE]
        control = previous_paired[period][CANDIDATE]
        assert row["races"] == original["races"]
        for name, proof in (("v12", original), ("same_field_strength", control)):
            for m in ALL_METRICS:
                found = row["comparisons"][name][m]["delta"]
                want = (
                    proof["runner_win_brier_delta"]
                    if m == "runner_win_brier"
                    else proof["delta"][m]
                )
                assert abs(found - want) <= 1e-12
    return all_results


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(source)): c.file_sha(Path(source))
        for source in (__file__, study.__file__)
    }
    active, all_inputs = study._inputs(pins)
    periods = all_inputs["turf"]
    selection = {}
    previous, signed, parent_sha = _verify_replay(REF, selection, active, pins)
    chosen = selection["locked"][CANDIDATE]
    rules = {CANDIDATE: chosen, CONTROL: dict(chosen, trust="field_support")}
    coeff = {
        family: np.asarray(contents, dtype=float)
        for family, contents in selection["coefficients"].items()
    }
    history = p.forecast.dirt.t.HISTORY
    assert c.file_sha(history) == pins[str(history)]
    cards = pd.read_parquet(
        history, columns=[*KEYS, *COLUMNS], filters=[("race_date", ">=", "2025-01-01")]
    )
    morning, raw, added, _ = study.morning.load("turf", pins)
    definitions = {
        "short": "<=1400m",
        "middle": "1401-2000m",
        "long": ">=2001m",
        "turf_history": "Share of runners with a result on turf over the last 730 days, limited to D-7 and last 20 starts seen by the model.",
        "class": "Native JRDB joken_code plus coarse novice/open/other grouping.",
    }
    registration = c.seal(
        {
            "parent_report_sha": parent_sha,
            "fixed_candidate": CANDIDATE,
            "rule": chosen,
            "release_sha": active["release_sha"],
            "periods": list(PERIODS),
            "axes": definitions,
            "paired_control": rules[CONTROL],
            "source_sha": dict(pins),
            "same_day_odds_used": False,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    data = []
    for period in PERIODS:
        panel, _, _, evidence, extra = periods[period]
        forecasts = dict(study._forecasts(periods[period], coeff, rules))
        if period == "morning":
            np.testing.assert_array_equal(panel.p, morning.p)
            np.testing.assert_array_equal(added, extra)
            for key, values in forecasts.items():
                reference = signed.loc[signed.candidate.eq(key)].reset_index(drop=True)
                pd.testing.assert_frame_equal(
                    panel.rows[KEYS], reference[KEYS], check_dtype=False
                )
                np.testing.assert_array_equal(
                    reference[[f"v12_{head}" for head in HEADS]].to_numpy(float),
                    panel.p,
                )
                np.testing.assert_allclose(
                    reference[[f"candidate_{head}" for head in HEADS]].to_numpy(float),
                    values,
                    atol=1e-12,
                    rtol=0,
                )
        meta = _bins(panel, raw if period == "morning" else cards, evidence)
        scores = _store_panel(meta, panel, forecasts)
        data.append(
            scores.assign(
                period=period, additional=added if period == "morning" else False
            )
        )
        print(period, len(panel.sizes), "races reconciled", flush=True)
    races = pd.concat(data, ignore_index=True)
    results = _evaluate_fields(races, previous)
    signs = {}
    for dimension, group in results.items():
        if dimension == "all":
            continue
        entries = {}
        for name, scopes in group.items():
            entries[name] = {
                span: sum(
                    value is not None and value["delta"] < 0
                    for metric, value in estimate["comparisons"]["v12"].items()
                    if metric in METRICS
                )
                for span, estimate in scopes.items()
            }
        signs[dimension] = entries
    path = store.write_parquet("race-contributions.parquet", races)
    report = c.seal(
        {
            "reporting_only": True,
            "registration_sha": registration["registration_sha"],
            "same_day_odds_used": False,
            "release_sha": active["release_sha"],
            "frozen_candidate": CANDIDATE,
            "parent_report_sha": parent_sha,
            "race_contributions_sha": c.file_sha(path),
            "by_scope": results,
            "improved_primary_point_estimate_count": signs,
            "source_sha": pins,
            "limits": [
                "Subgroups are descriptive, and overlapping scopes are not a new candidate selection.",
                "Saved original and added races reuse calendar days; confidence intervals cluster race date.",
                "Historical racecards are reconstructed. The same-field-strength comparator keeps correction weights equal in aggregate.",
            ],
        },
        "report_sha",
    )
    print(store.write_json("report.json", report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
