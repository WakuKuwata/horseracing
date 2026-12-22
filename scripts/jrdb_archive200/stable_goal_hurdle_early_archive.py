"""Compare fixed hurdle foundations through strictly chronological v2–v7 recipes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_goal_hurdle_early_archive_inputs as source
from . import stable_goal_hurdle_early_layers as early
from . import stable_goal_hurdle_early_middle as middle

c, graph, prior, study = source.c, source.graph, source.prior, source.study
v1, v7, ref = graph.v1, graph.v7, graph.ref
KEYS, HEADS = source.KEYS, source.HEADS
STAGES = ("v1", "v2", "v3", "v4", "v5", "v6", "v7")
OUT = source.OUT.with_name("stable-goal-hurdle-early-archive-20261205-v2")


@dataclass(frozen=True)
class Forecast:
    rows: pd.DataFrame
    probabilities: np.ndarray
    fallback: dict


def _archive_history(pins):
    dataset = prior._read(ref.DATA / "manifest.json", "manifest_sha", pins)
    link = graph.v1._manifest_file(ref.DATA, dataset, "history.parquet")
    pins[str(link)] = dataset["files"]["history.parquet"]["sha256"]
    history = pd.read_parquet(
        link, columns=graph.src.HISTORY, filters=[("race_date", "<=", source.LAST)]
    )
    clock_manifest = v7.serving.obstacle_clock_release_path(v7.ROOT)
    signed = prior._read(clock_manifest, "release_sha", pins)
    clock_name = "clock-history.parquet"
    clock = prior._table(
        clock_manifest.with_name(clock_name), signed["files"][clock_name], pins
    )
    graph.v3._verify_history(clock, signed)
    return history, clock.loc[clock.race_date.le(source.LAST)].reset_index(drop=True)


def _read_inputs(store, pins):
    receipt = prior._read(store.root / "inputs.json", "inputs_sha", pins)
    registration = prior._read(
        store.root / "input-registration.json", "registration_sha", pins
    )
    c.require(
        receipt["registration_sha"] == registration["registration_sha"]
        and receipt["saved_morning_used"] is False
        and registration["frozen_test_years"] == list(source.TEST),
        "EARLY_HURDLE_PREPARED_INPUTS",
    )
    columns = (
        "archival-profile.parquet",
        "annual-roots.parquet",
        "candidate-frozen-roots.parquet",
    )
    profile, root_rows, held = (
        prior._table(store.root / name, receipt["files"][name], pins)
        for name in columns
    )
    source._keys(profile, root_rows, labels=True)
    root = {
        year: prior.replay.old._array(
            root_rows.loc[root_rows.race_date.str[:4].eq(str(year))], source.BASE
        )
        for year in source.YEARS
    }
    challenger = {
        year: held.loc[held.race_date.str[:4].eq(str(year))].reset_index(drop=True)
        for year in source.TEST
    }
    for year, tape in challenger.items():
        source._keys(
            profile.loc[profile.race_date.str[:4].eq(str(year))], tape, labels=True
        )
    return profile, root, challenger, receipt


def _fit_archive(entries, cutoff):
    frames, arrays = [], []
    for fitted in entries.values():
        row = fitted.rows
        keep = row.race_date.le(cutoff) & ~row.race_id.isin(fitted.fallback)
        if keep.any():
            selected = row.loc[keep].reset_index(drop=True)
            frames.append(selected)
            arrays.append(fitted.probabilities[keep.to_numpy()])
    if not frames:
        return None, None, {"races": 0}
    frame = pd.concat(frames, ignore_index=True)
    c.require(
        frame.race_date.max() <= cutoff and not frame[KEYS].duplicated().any(),
        "EARLY_HURDLE_CORRECTION_FIT_CUTOFF",
    )
    return (
        frame,
        np.concatenate(arrays),
        {
            "races": frame.race_id.nunique(),
            "runners": len(frame),
            "first_label_day": frame.race_date.min(),
            "last_label_day": frame.race_date.max(),
        },
    )


def _match_earlier(years, training, stage):
    matched = pd.concat(
        [
            index.rows[KEYS].assign(
                **dict(zip(HEADS, index.probabilities[stage].T, strict=True))
            )
            for index in years.values()
        ],
        ignore_index=True,
    )
    joined = training[KEYS].merge(
        matched, on=KEYS, how="left", sort=False, validate="one_to_one"
    )
    source._keys(training, joined)
    forecasts = joined[list(HEADS)]
    c.require(forecasts.notna().all().all(), "EARLY_HURDLE_TRAINING_PARENT_KEYS")
    return forecasts.to_numpy(float)


def _cutoff(year, rows):
    assigned = date(year, 1, 1) - timedelta(days=8)
    available = date.fromisoformat(rows.race_date.min()) - timedelta(
        days=graph.src.LAG_DAYS
    )
    c.require(assigned <= available, "EARLY_HURDLE_YEAR_CUTOFF")
    return assigned.isoformat()


def _middle_folds(early_years, projected):
    p4 = {}
    p5, p6, parameters, receipts = {}, {}, {}, {}
    for year, current in early_years.items():
        rows = current.rows
        cutoff = _cutoff(year, rows)
        learn4, prior4, v5_proof = _fit_archive(p4, cutoff)
        learn5, prior5, v6_proof = _fit_archive(p5, cutoff)
        p4[year] = Forecast(rows, current.probabilities["v4"], current.fallbacks["v4"])
        if learn4 is None:
            continue
        support = middle.fit_v5(learn4, prior4, projected)
        p5_value, p5_fallback = middle.apply_v5(
            rows,
            p4[year].probabilities,
            projected,
            support,
            parent_fallback=p4[year].fallback,
        )
        p5[year] = Forecast(rows, p5_value, p5_fallback)
        if learn5 is not None:
            prior_years = {
                old: result for old, result in early_years.items() if old < year
            }
            prior4_matched = _match_earlier(prior_years, learn5, "v4")
            shift = middle.fit_v6(learn5, prior4_matched, prior5)
            value, fallback, _ = middle.apply_v6(
                rows,
                p4[year].probabilities,
                p5_value,
                projected,
                shift,
                parent_fallback=p5_fallback,
            )
            p6[year] = Forecast(rows, value, fallback)
            parameters[year] = (support, shift)
        receipts[year] = {"v5": v5_proof, "v6": v6_proof}
        print(f"{year} chronological v5/v6 completed", flush=True)
    return p5, p6, parameters, receipts


def _collateral_design(rows, probabilities, book):
    panel = ref._panel(rows, probabilities)
    values = book.project(panel)
    fitted = v7.RECIPE
    return panel, v7.study._design(panel, values)[fitted["half_life"]][fitted["family"]]


def _v7(rows, parent, coefficients, book):
    return v7._apply(
        rows.assign(track_code=3, venue_code=rows.venue),
        parent.probabilities,
        coefficients,
        book,
        parent_fallback=parent.fallback,
    )


def _alternate(
    control, target_probabilities, projected, support, shift, collateral, book
):
    result = early.apply_alternate(control, target_probabilities)
    p4 = result.probabilities["v4"]
    p5, f5 = middle.apply_v5(
        result.rows, p4, projected, support, parent_fallback=result.fallbacks["v4"]
    )
    p6, f6, not_bridged = middle.apply_v6(
        result.rows, p4, p5, projected, shift, parent_fallback=f5
    )
    p7, f7, unsupported = _v7(
        result.rows, Forecast(result.rows, p6, f6), collateral, book
    )
    return (
        {**result.probabilities, "v5": p5, "v6": p6, "v7": p7},
        {**result.fallbacks, "v5": f5, "v6": f6, "v7": f7},
        (not_bridged, unsupported),
    )


def _cutoff_probe(book, history, rows):
    stamp = rows.race_date.iloc[len(rows) // 2]
    day = date.fromisoformat(stamp)
    lower = (day - timedelta(days=3 * v7.study.WINDOW)).isoformat()
    upper = (day - timedelta(days=graph.src.LAG_DAYS)).isoformat()
    field = rows.loc[rows.race_date.eq(stamp)].reset_index(drop=True)
    sizes = v1.ranking.race.sizes_from_ids(field.race_id.to_numpy())
    panel = SimpleNamespace(
        rows=field, sizes=sizes, starts=np.r_[0, sizes.cumsum()[:-1]]
    )
    bounded = v7.study.CollateralBook(
        history.loc[history.race_date.between(lower, upper)]
    )
    np.testing.assert_array_equal(book.project(panel), bounded.project(panel))
    return {"target_day": stamp, "history_through": upper, "fields": len(sizes)}


def _scores(frame, controls, candidates):
    return {
        stage: study._score(frame, candidates[stage], controls[stage])
        for stage in STAGES
    }


def _control(year, early_years, p5, p6, collateral, book):
    rows = early_years[year].rows
    p7, f7, unsupported = _v7(rows, p6[year], collateral, book)
    return (
        {
            **early_years[year].probabilities,
            "v5": p5[year].probabilities,
            "v6": p6[year].probabilities,
            "v7": p7,
        },
        {
            **early_years[year].fallbacks,
            "v5": p5[year].fallback,
            "v6": p6[year].fallback,
            "v7": f7,
        },
        unsupported,
    )


@threadpool_limits.wrap(limits=1)
def run(output, *, inputs=source.OUT):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(module).resolve()): c.file_sha(module)
        for module in (
            __file__,
            source.__file__,
            early.__file__,
            middle.__file__,
            graph.v7.__file__,
            graph.v7.study.__file__,
        )
    }
    profile, root, held, input_receipt = _read_inputs(
        ArtifactStore(inputs.resolve()), pins
    )
    history, clocks = _archive_history(pins)
    plan = c.seal(
        {
            "prepared_inputs_sha": input_receipt["inputs_sha"],
            "source_pins": pins,
            "fixed_candidate": source.CANDIDATE,
            "fixed_reference": source.BASE,
            "primary": list(source.TEST),
            "primary_races": int(
                sum(frame.race_id.nunique() for frame in held.values())
            ),
            "calendar_year_cutoff": "Fit correction layers using eligible earlier annual out-of-fold parent predictions with labels through January 1 minus eight days.",
            "minimum_input_history_lag_days": graph.src.LAG_DAYS,
            "control_fit_same_coefficients_for_candidate": True,
            "saved_morning_used": False,
            "recipe_scope": "Operational v2–v7 formulas with earlier-only refitted coefficients. Historical revised JRDB inputs; no live publication or historical availability claim.",
            "decision_comparisons": ["v1", "v7"],
            "winning_candidate_requires_all_three_point_improvements_each_year_and_combined": True,
        },
        "registration_sha",
    )
    store.write_json("registration.json", plan)
    early_years, lower_receipts = early.fit_predict(
        profile,
        root,
        history,
        clocks,
        years=source.TEST,
        training_first=source.YEARS[0],
    )
    projected = middle.project(profile, history)
    p5, p6, parameters, middle_receipts = _middle_folds(early_years, projected)
    book = v7.study.CollateralBook(history)
    by_year, tape, year_receipts = {}, [], {}
    for year in source.TEST:
        earlier = early_years[year]
        rows = earlier.rows
        learn6, pred6, receipt = _fit_archive(
            {prior_year: item for prior_year, item in p6.items() if prior_year < year},
            _cutoff(year, rows),
        )
        c.require(learn6 is not None and year in parameters, "EARLY_HURDLE_UNFITTED_V7")
        panel, design = _collateral_design(learn6, pred6, book)
        collateral = v7.study.scoring._fit(
            panel, design, v7.RECIPE["objective"], v7.RECIPE["penalty"]
        )
        support, shift = parameters[year]
        coefficient = {
            **dict(
                zip(
                    ("v2_experience", "v2_idm", "v3", "v4"),
                    earlier.coefficients,
                    strict=True,
                )
            ),
            "v5": support[0],
            "v6": shift,
            "v7": collateral,
        }
        coefficient_path = store.write_json(
            f"coefficients-{year}.json",
            {
                **{key: value.tolist() for key, value in coefficient.items()},
                "v5_support": support[1],
            },
        )
        original_raw = prior.replay.old._array(held[year], source.CANDIDATE)
        original, original_fallback, original_unsupported = _control(
            year, early_years, p5, p6, collateral, book
        )
        candidate, candidate_fallback, unsupported = _alternate(
            earlier, original_raw, projected, support, shift, collateral, book
        )
        price_probe = replace(earlier, rows=rows.assign(**v7.PRICE_MUTATION))
        for price_free, raw, failed in (
            (original, root[year], original_fallback),
            (candidate, original_raw, candidate_fallback),
        ):
            changed, changed_fallback, changed_support = _alternate(
                price_probe,
                raw,
                projected,
                support,
                shift,
                collateral,
                book,
            )
            for stage in STAGES:
                np.testing.assert_array_equal(price_free[stage], changed[stage])
            c.require(
                failed == changed_fallback and unsupported == changed_support,
                "EARLY_HURDLE_ODDS_INVARIANCE",
            )
        c.require(
            original_fallback == candidate_fallback
            and original_unsupported == unsupported[1],
            "EARLY_HURDLE_CANDIDATE_SUPPORT_DRIFT",
        )
        year_receipts[str(year)] = {
            "coefficient_sha": c.file_sha(coefficient_path),
            "v7_fit": receipt,
            "cutoff_probe": _cutoff_probe(book, history, rows),
            "fallback_counts": {
                phase: len(fallback) for phase, fallback in original_fallback.items()
            },
            "unsupported_v7_fields": len(original_unsupported),
        }
        by_year[str(year)] = _scores(rows, original, candidate)
        tape.append(
            study._frame(
                rows,
                {
                    **{f"annual_{key}": p for key, p in original.items()},
                    **{f"halfyear_{key}": p for key, p in candidate.items()},
                },
            )
        )
        print(
            f"{year} full pair through v7, {rows.race_id.nunique()} archive races",
            flush=True,
        )
    all_rows = pd.concat(tape, ignore_index=True)
    c.require(
        all_rows.race_id.nunique() == plan["primary_races"], "EARLY_HURDLE_TEST_COUNT"
    )
    overall = _scores(
        all_rows,
        {s: prior.replay.old._array(all_rows, f"annual_{s}") for s in STAGES},
        {s: prior.replay.old._array(all_rows, f"halfyear_{s}") for s in STAGES},
    )
    data = store.write_parquet("archived-predictions.parquet", all_rows)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": plan["registration_sha"],
                "by_year": by_year,
                "combined": overall,
                "chronology": year_receipts,
                "lower_layer_chronology": {
                    str(year): proof for year, proof in lower_receipts.items()
                },
                "middle_layer_chronology": {
                    str(year): proof for year, proof in middle_receipts.items()
                },
                "predictions_sha": c.file_sha(data),
                "saved_morning_evaluated_races": 0,
                "same_day_odds_invariance_both_arms_all_stages": True,
                "historical_comparison_passed": all(
                    score[s]["all_three_improved"]
                    for score in (*by_year.values(), overall)
                    for s in ("v1", "v7")
                ),
                "production_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=source.OUT)
    arguments = parser.parse_args()
    print(run(arguments.output, inputs=arguments.inputs), flush=True)
