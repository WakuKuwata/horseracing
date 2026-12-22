"""Keep the adopted winner and third-place utilities; learn only the second stage."""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.model import design_matrix
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_dirt_repaired_retrain as previous

flat, c, train, adopted = previous.flat, previous.c, previous.train, previous.adopted
KEYS, HEADS = flat.KEYS, flat.HEADS
OUT = previous.OUT.with_name("stable-dirt-second-place-study-20261204-v1")
METRICS = previous.scoring.METRICS
OPTIONS = {
    "independent_second_only": ("independent", 1.0),
    "independent_second_25": ("independent", 0.25),
    "confidence_residual": ("confidence", 1.0),
    "form_residual": ("form", 1.0),
    "form_residual_40": ("form", 0.4),
}
FORM = (
    "previous_top3_rate_last3_observed",
    "form_finish_frac_mean3",
    "form_surface_top3_mean3",
    "relative_last_clock_rank",
    "relative_late_rank",
    "workout_relative_index",
)
RIDGE = 0.12


def _layout(rows):
    counts = flat.refinement.odds.sizes_from_ids(rows.race_id.to_numpy())
    start = np.r_[0, counts.cumsum()[:-1]]
    return counts, start


def _design(rows, logits, family):
    count, starts = _layout(rows)
    race_size = np.repeat(count, count)
    order = pd.Series(logits).groupby(rows.race_id.to_numpy()).rank(pct=True).to_numpy()
    rank = 2 * order - 1
    gap = np.repeat(np.maximum.reduceat(logits, starts), count) - logits
    confidence = np.exp(-gap.clip(0, 8))
    length = np.tanh((rows.distance.to_numpy(float) - 1600) / 400)
    field = np.tanh((race_size - 12) / 4)
    terms = [rank, confidence, rank * field, confidence * length, rank * confidence]
    if family == "form":
        for name in FORM:
            values = pd.to_numeric(rows[name], errors="coerce")
            performance = values.groupby(rows.race_id, sort=False).rank(pct=True)
            rank_value = (2 * performance - 1).fillna(0).to_numpy()
            terms += [rank_value, rank_value * confidence]
    return np.column_stack(terms)


def _fit_second(rows, baseline, family):
    data = _design(rows, baseline, family)
    ranker = flat.refinement.rank
    _, counts, starts, stages = ranker._stage_layout(rows)
    risk, actual = stages[1]

    def objective(coefficients):
        adjusted = baseline + data @ coefficients
        p = ranker._stage_prob(adjusted, risk, counts, starts)
        loss = -np.log(p[actual].clip(min=1e-15)).mean()
        gradient = data.T @ (p - actual) / len(starts)
        return (
            float(loss + 0.5 * RIDGE * coefficients @ coefficients),
            gradient + RIDGE * coefficients,
        )

    fitted = minimize(
        objective,
        np.zeros(data.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "maxiter": 85},
    )
    c.require(fitted.success and np.isfinite(fitted.x).all(), "DIRT_SECOND_FIT_INVALID")
    return fitted.x


def _raw(model, spec, rows):
    return model.predict(
        design_matrix(rows, spec), raw_score=True, num_threads=1
    ) + flat.refinement._offset(rows)


def _load_replacements(report, stamp, pins):
    archived = previous.OUT
    found = {}
    for component in adopted.COMPONENTS:
        prefix = f"fits/{stamp}/stage_specific/{component}"
        original = report["folds"][stamp]["files"]
        b, s = (
            flat._checked_file(
                archived / f"{prefix}/{name}", original[f"{prefix}/{name}"], pins
            )
            for name in ("stage-2.txt", "model-inputs.json")
        )
        found[component] = (lgb.Booster(model_file=str(b)), c.read(s))
    return found


def _predict(rows, parents, replacements, coefficients, reference):
    counts, _ = _layout(rows)
    values = {name: np.zeros((len(rows), 3)) for name in OPTIONS}
    for part, (model, spec) in parents.items():
        base = _raw(model, spec, rows)[:, None] / spec["temperatures"]
        second_model, second_spec = replacements[part]
        external = (
            _raw(second_model, second_spec, rows) / second_spec["temperatures"][1]
        )
        residual = {
            "independent": external - base[:, 1],
            **{
                family: np.clip(
                    _design(rows, base[:, 1], family) @ coefficients[part][family],
                    -0.4,
                    0.4,
                )
                for family in ("confidence", "form")
            },
        }
        for name, (family, amount) in OPTIONS.items():
            changed = base.copy()
            changed[:, 1] += amount * residual[family]
            values[name] += adopted.WEIGHTS[part] * previous._stage_marginals(
                changed, counts
            )
    expected = reference[HEADS[0]].to_numpy(float)
    for candidate in values.values():
        np.testing.assert_allclose(candidate[:, 0], expected, atol=2e-12, rtol=0)
        candidate[:, 0] = expected
    return {
        name: rows[KEYS].assign(**dict(zip(HEADS, p.T, strict=True)))
        for name, p in values.items()
    }


def _cohort(rows, base):
    return previous.scoring.Cohort(
        flat._join(rows.drop(columns=HEADS, errors="ignore"), base, HEADS)
    )


def _metrics(cohort, values, mask):
    before, units = cohort.measure(cohort.p)
    after, _ = cohort.measure(values)
    delta = after[mask] - before[mask]
    summary = {
        "races": int(mask.sum()),
        "delta": dict(
            zip(
                METRICS,
                (delta.sum(axis=0) / units[mask].sum(axis=0)).tolist(),
                strict=True,
            )
        ),
    }
    by_day = (
        pd.DataFrame(np.column_stack((delta, units[mask])))
        .groupby(cohort.days[mask])
        .sum()
        .to_numpy()
    )
    rng = np.random.default_rng(20261204)
    draws = []
    for _ in range(8):
        block = by_day[rng.integers(len(by_day), size=(512, len(by_day)))].sum(axis=1)
        draws.append(block[:, :3] / block[:, 3:])
    summary["paired_day95"] = dict(
        zip(
            METRICS,
            np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0).T.tolist(),
            strict=True,
        )
    )
    return summary


def _diagnosis(cohort, changed):
    y = cohort.top2
    residual = cohort.p[:, 1] - y
    delta = changed - cohort.p
    shared = 2 * residual + delta[:, 1]
    first = delta[:, 0] * shared
    second = (delta[:, 1] - delta[:, 0]) * shared
    winner = cohort.p[:, 0]
    choices = {
        "declared_starters": (cohort.sizes[cohort.races], [0, 7, 11, 14, 18]),
        "distance_metres": (
            cohort.rows.distance.to_numpy(),
            [0, 1300, 1700, 2000, 4000],
        ),
        "adopted_win_probability": (winner, [-0.01, 0.03, 0.06, 0.10, 0.20, 1.0]),
    }
    report = {}
    for domain, (values, bins) in choices.items():
        report[domain] = {}
        for low, high in zip(bins[:-1], bins[1:], strict=True):
            select = (values > low) & (values <= high)
            if select.any():
                report[domain][f"({low},{high}]"] = {
                    "runners": int(select.sum()),
                    "races": int(len(set(cohort.races[select]))),
                    "top2_brier_delta": float((first[select] + second[select]).mean()),
                    "win_contribution": float(first[select].mean()),
                    "second_place_contribution": float(second[select].mean()),
                }
    return report


def _write_native(store, baseline, alternative, registration):
    replace = dict(zip(HEADS, ("p_win", "p_top2", "p_top3"), strict=True))
    arms = {}
    for name, data in (("input_only", baseline), ("second_place", alternative)):
        output = store.write_parquet(
            f"native-input/{name}.parquet", data.rename(columns=replace)
        )
        arms[name] = {"path": output.name, "sha256": c.file_sha(output)}
    path = store.write_json(
        "native-input/manifest.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "arms": arms,
                "baseline_arm": "input_only",
                "races": 60,
                "same_day_jra_odds_in_foundation": False,
                "same_day_odds_mutation_bitwise": True,
            },
            "manifest_sha",
        ),
    )
    return c.file_sha(path)


@threadpool_limits.wrap(limits=1)
def run():
    pins = {str(Path(__file__).resolve()): c.file_sha(__file__)}
    read, table = flat.production._doc, flat.production._table
    prepared = read(previous.OUT / "inputs/report.json", "report_sha", pins)
    parent = read(previous.OUT / "report.json", "report_sha", pins)
    original = {
        name: flat._order(
            table(
                previous.OUT / f"inputs/{name}.parquet",
                prepared["files"][f"{name}.parquet"],
                pins,
            )
        )
        for name in ("training", "archive", "morning")
    }
    archive_base = {
        name: table(
            previous.OUT / f"archive/{name}.parquet",
            parent["archive_files"][f"archive/{name}.parquet"],
            pins,
        )
        for name in ("input_only", "stage_specific")
    }
    from_snapshot = read(
        previous.OUT / "native-input/manifest.json", "manifest_sha", pins
    )
    morning_base = {
        name: table(
            previous.OUT / f"native-input/{item['path']}", item["sha256"], pins
        ).rename(columns=dict(zip(("p_win", "p_top2", "p_top3"), HEADS, strict=True)))
        for name, item in from_snapshot["arms"].items()
        if name in {"input_only", "stage_specific"}
    }
    scope = {"archive": 4943, "morning": 60}
    c.require(
        all(original[k].race_id.nunique() == value for k, value in scope.items()),
        "DIRT_SECOND_SCOPE",
    )
    models = previous.earlier._models(pins)
    method = {stamp: _load_replacements(parent, stamp, pins) for stamp in models}
    configuration = train.policy()
    store = ArtifactStore(OUT)
    registration = c.seal(
        {
            "sources": pins,
            "prior_report_sha": parent["report_sha"],
            "footprint": scope,
            "comparison_arms": ["input_only", "second_place"],
            "locked_candidates": OPTIONS,
            "definitions": "Same two adopted components. First and third conditional utility frozen. Only the second conditional utility varies.",
            "fit_cutoff": "Prior calibration window, enforced by the existing semiannual D-8 split.",
            "selection": "2024 and 2025 only; best mean relative top2 and paid-place loss, preferring positive improvement on both measures in both years.",
            "not_used_for_selection": ["2026", "saved mornings"],
            "same_day_jra_odds_in_predictors": False,
            "ridge": RIDGE,
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    output = {name: [] for name in OPTIONS}
    morning_vectors, coefficients = None, {}
    for anchor in previous.ANCHORS:
        rule = train.period(anchor, configuration)
        stamp, limit = rule["anchor"], rule["next_anchor"]
        training = original["training"]
        _, tuning = train._split(
            training, "flat", rule, configuration, training.race_date.max()
        )
        tuning = flat._order(tuning.loc[tuning.track_code.eq(2)])
        bounds = {}
        for component, (model, spec) in models[stamp].items():
            baseline = _raw(model, spec, tuning) / spec["temperatures"][1]
            bounds[component] = {
                family: _fit_second(tuning, baseline, family)
                for family in ("confidence", "form")
            }
        coefficients[stamp] = {
            "fitted_through": str(tuning.race_date.max()),
            "fits": {
                k: {name: v.tolist() for name, v in fits.items()}
                for k, fits in bounds.items()
            },
        }
        rows = original["archive"].loc[
            lambda d: d.race_date.ge(stamp) & d.race_date.lt(limit)
        ]
        confirmed = flat._join(rows[KEYS], archive_base["input_only"], HEADS)
        for name, vector in _predict(
            rows, models[stamp], method[stamp], bounds, confirmed
        ).items():
            output[name].append(vector)
        if stamp == "2026-07-01":
            saved = original["morning"]
            raw = flat._join(saved[KEYS], morning_base["input_only"], HEADS)
            morning_vectors = _predict(saved, models[stamp], method[stamp], bounds, raw)
            mutated = _predict(
                saved.assign(**previous.ODDS_PROBES),
                models[stamp],
                method[stamp],
                bounds,
                raw,
            )
            for name in OPTIONS:
                pd.testing.assert_frame_equal(
                    morning_vectors[name], mutated[name], check_exact=True
                )
        print(
            stamp, "second-stage-only", len(tuning), rows.race_id.nunique(), flush=True
        )
    archive = _cohort(original["archive"], archive_base["input_only"])
    morning = _cohort(original["morning"], morning_base["input_only"])
    years = np.array([x[:4] for x in archive.days])
    tape = {
        name: flat._order(pd.concat(frames, ignore_index=True))
        for name, frames in output.items()
    }
    cases = {
        name: flat._join(archive.rows[KEYS], frame, HEADS)[HEADS].to_numpy(float)
        for name, frame in tape.items()
    }
    search, qualified = {}, []
    for name, p in cases.items():
        search[name] = {
            year: _metrics(archive, p, years == year) for year in ("2024", "2025")
        }
        if all(
            search[name][year]["delta"][metric] < 0
            for year in ("2024", "2025")
            for metric in METRICS[1:]
        ):
            qualified.append(name)
    units = archive.measure(archive.p)
    denominators = {
        year: units[0][years == year].sum(axis=0) / units[1][years == year].sum(axis=0)
        for year in ("2024", "2025")
    }

    def rank(name):
        return np.mean(
            [
                search[name][year]["delta"][metric] / denominators[year][i]
                for year in ("2024", "2025")
                for i, metric in enumerate(METRICS)
                if i
            ]
        )

    selected = min(qualified or list(OPTIONS), key=rank)
    locked = store.write_json(
        "selection.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selected": selected,
                "qualifying_development": qualified,
                "development": search,
            },
            "lock_sha",
        ),
    )
    fresh = np.ones(len(morning.sizes), dtype=bool)
    native_sha = _write_native(
        store,
        morning_base["input_only"],
        morning_vectors[selected],
        registration,
    )
    prior_bad = flat._join(archive.rows[KEYS], archive_base["stage_specific"], HEADS)[
        HEADS
    ].to_numpy(float)
    old_morning = flat._join(morning.rows[KEYS], morning_base["stage_specific"], HEADS)[
        HEADS
    ].to_numpy(float)
    saved = flat._join(morning.rows[KEYS], morning_vectors[selected], HEADS)[
        HEADS
    ].to_numpy(float)
    original_match = set(morning.rows.race_id)
    archived_only = ~np.isin(
        archive.rows.race_id.to_numpy()[archive.starts], list(original_match)
    )
    results = {
        name: {
            "three_years": _metrics(archive, values, np.ones(len(archive.sizes), bool)),
            "2026": _metrics(archive, values, years == "2026"),
            "2026_archive_only": _metrics(
                archive, values, (years == "2026") & archived_only
            ),
            "saved_morning": _metrics(
                morning, morning_vectors[name][HEADS].to_numpy(float), fresh
            ),
        }
        for name, values in cases.items()
    }
    result_file = store.write_parquet("fixed-candidate-archive.parquet", tape[selected])
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": c.file_sha(locked),
                "selected": selected,
                "qualified_by_development": qualified,
                "model_fits": coefficients,
                "result": results,
                "previous_stage_model_diagnosis": {
                    "three_years": _diagnosis(archive, prior_bad),
                    "saved_morning": _diagnosis(morning, old_morning),
                },
                "selected_model_diagnosis_morning": _diagnosis(morning, saved),
                "same_day_odds_mutation_bitwise": True,
                "raw_winner_probability_bitwise_fixed": True,
                "archive_prediction_sha": c.file_sha(result_file),
                "native_input_manifest_sha": native_sha,
                "public_release_changed": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    print(run(), flush=True)
