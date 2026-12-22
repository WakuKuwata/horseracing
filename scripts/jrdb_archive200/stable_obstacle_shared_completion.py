"""Test correlated obstacle completion at fixed individual completion probabilities."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from . import stable_obstacle_finish_mixture as marginal
from . import stable_obstacle_v4_risk_transfer as prior
from . import stable_v12_v4_joint_scores as metrics

c, p = prior.common, metrics.p
audit = metrics.baseline.audit
KEYS, HEADS = prior.KEYS, prior.HEADS
FAMILIES = ("common", "experience_loading", "course_loading")
AMPLITUDES = (0.25, 0.55, 0.85)
FREQUENCIES = (0.15, 0.30)
SHARES = (0.2, 0.50, 0.80)
HOLDOUTS = ("2024", "2025", "2026", "recent_pooled", "morning")
EPS = 1e-5


def _finish(rows):
    return rows.result_status.eq("finished").to_numpy(bool)


def _course_codes(panel):
    return panel.rows.race_id.iloc[panel.starts].str[4:6].to_numpy(str)


def _pair_excess(panel, q):
    errors = (1 - _finish(panel.rows)) - (1.0 - q)
    sum_error = np.add.reduceat(errors, panel.starts)
    pairs = (
        np.square(sum_error) - np.add.reduceat(np.square(errors), panel.starts)
    ) / 2
    sizes = panel.sizes
    return pairs, sizes * (sizes - 1) / 2


def _learn_course_risk(panels):
    """Create training-only estimates from probabilities for unseen whole years."""
    totals = {}
    for name, panel in panels.items():
        train = pd.concat(
            [x.rows for key, x in panels.items() if key != name], ignore_index=True
        )
        q = marginal._completion(train, panel.rows, "trained_pooled")
        residual, exposure = _pair_excess(panel, q)
        for course, value, count in zip(
            _course_codes(panel), residual, exposure, strict=True
        ):
            row = totals.setdefault(course, [0.0, 0.0, 0])
            row[0] += float(value)
            row[1] += float(count)
            row[2] += 1
    pooled_races = sum(row[2] for row in totals.values())
    pooled = sum(row[0] for row in totals.values()) / sum(
        row[1] for row in totals.values()
    )
    # Shrink to the pooled excess joint-failure probability. Mapped amplitudes
    # remain bounded when the fitted pooled excess is close to zero.
    course_ampl = {}
    for key, (numerator, count, _) in totals.items():
        local = (numerator + 1200.0 * pooled) / (count + 1200.0)
        course_ampl[key] = float(np.clip(0.66 + 50.0 * (local - pooled), 0.25, 1.0))
    return course_ampl, {
        "races": pooled_races,
        "pair_excess_over_individual_rates": pooled,
        "courses": {
            key: {"races": row[2], "pairs": row[1], "raw_excess": row[0] / row[1]}
            for key, row in totals.items()
        },
    }


def _loadings(panel, course_amplitude):
    jump = np.clip(panel.rows.jump_starts.fillna(0).to_numpy(float), 0.0, None)
    route = np.array([course_amplitude.get(c, 0.66) for c in _course_codes(panel)])
    return {
        "common": np.ones(len(jump)),
        "experience_loading": 0.30 + 0.70 * np.exp(-jump / 2.5),
        "course_loading": route[panel.races],
    }


def _conditioned_survival(q, loading, strength, frequency):
    cap = np.minimum(1.0 - EPS - q, (q - EPS) * frequency / (1.0 - frequency))
    offset = loading * strength * cap
    low = q - offset * (1.0 - frequency) / frequency
    high = q + offset
    np.testing.assert_allclose(
        frequency * low + (1.0 - frequency) * high, q, atol=4e-16, rtol=0.0
    )
    return low, high


def _zero_one_two(survival):
    odds = survival / (1.0 - survival)
    zero = np.prod(1.0 - survival, axis=1)
    total = odds.sum(axis=1)
    return zero, zero * total, zero * (total**2 - np.square(odds).sum(axis=1)) / 2


def _joint_survival_scores(panel, groups):
    """Likelihood and multiple non-finishers from the same latent scenarios."""
    y = _finish(panel.rows)
    lls = []
    probs = []
    for weights, q in groups:
        log_joint = np.add.reduceat(np.where(y, np.log(q), np.log1p(-q)), panel.starts)
        many = np.empty(len(panel.sizes))
        for size, idx in panel.rows_by_size.items():
            zero, one, _ = _zero_one_two(1.0 - q[idx])
            many[panel.sizes == size] = 1.0 - zero - one
        lls.append(log_joint + np.log(weights))
        probs.append(many * weights)
    observed = np.add.reduceat(~y, panel.starts) >= 2
    prediction = np.sum(probs, axis=0)
    return {
        "races": len(panel.sizes),
        "multiple_nonfinish_races": int(observed.sum()),
        "expected_multiple_nonfinish_races": float(prediction.sum()),
        "field_completion_pattern_nll": float(-logsumexp(lls, axis=0).mean()),
        "multiple_nonfinish_brier": float(np.square(prediction - observed).mean()),
    }


def _conditional_marginals(panel, q, score):
    probabilities = np.empty_like(panel.p)
    finish3 = np.empty(len(panel.sizes))
    for size, rows in panel.rows_by_size.items():
        probabilities[rows] = marginal._field_marginals(score[rows], q[rows])
        masses = _zero_one_two(q[rows])
        finish3[panel.sizes == size] = np.clip(1.0 - sum(masses), EPS, 1.0)
    panel.check(probabilities)
    return probabilities, finish3


def _mass(probabilities):
    return np.column_stack(
        (
            probabilities[:, 0],
            np.diff(probabilities, axis=1),
            1.0 - probabilities[:, -1],
        )
    )


def _controls(panel, q):
    # Keep these same relative abilities whether finishers are independent or
    # face the shared event. Divide winning chances by their marginal survival
    # to avoid charging existing low v4 odds for the same risk twice.
    strength = np.log(np.maximum(panel.p[:, 0], 1.0e-14)) - np.log(q)
    independent, _ = _conditional_marginals(panel, q, strength)
    return strength, independent


def _variation(panel, q, loading, strength, independent, amplitude, frequency):
    low, high = _conditioned_survival(q, loading, amplitude, frequency)
    low_rank, low_ok = _conditional_marginals(panel, low, strength)
    high_rank, high_ok = _conditional_marginals(panel, high, strength)
    # The probabilities are applied to scored fields with at least three
    # valid finishers. Their scenario posterior differs from the raw prior.
    weight = (frequency * low_ok / (frequency * low_ok + (1.0 - frequency) * high_ok))[
        panel.races, None
    ]
    joint = weight * low_rank + (1.0 - weight) * high_rank
    panel.check(joint)
    log_shift = np.log(np.maximum(_mass(joint), 1.0e-14)) - np.log(
        np.maximum(_mass(independent), 1.0e-14)
    )
    independent_score = _joint_survival_scores(panel, ((1.0, q),))
    joint_score = _joint_survival_scores(
        panel, ((frequency, low), (1.0 - frequency, high))
    )
    return panel._balanced(log_shift) - panel.p, joint, independent_score, joint_score


def _rules():
    board = {}
    for name, amplitude, frequency, share in product(
        FAMILIES, AMPLITUDES, FREQUENCIES, SHARES
    ):
        row = {
            "family": name,
            "amplitude": amplitude,
            "frequency": frequency,
            "share": share,
        }
        board[c.digest(row)] = row
    return board


def _predictions(panel, guard, q, course_amplitude, book):
    strength, ind = _controls(panel, q)
    load = _loadings(panel, course_amplitude)
    cache = {}
    for key, rule in book.items():
        family, amplitude, frequency, share = (
            rule[k] for k in ("family", "amplitude", "frequency", "share")
        )
        label = family, amplitude, frequency
        if label not in cache:
            cache[label] = _variation(
                panel, q, load[family], strength, ind, amplitude, frequency
            )
        delta, joint, score_ind, score_joint = cache[label]
        forecast = panel.p + share * np.where(guard[:, None], delta, 0.0)
        panel.check(forecast)
        np.testing.assert_array_equal(forecast[~guard], panel.p[~guard])
        yield key, forecast, ind, joint, score_ind, score_joint


def _numerical_audit():
    independent_check = marginal._numerical_check()
    q = np.array([[0.81, 0.91, 0.78, 0.88, 0.92, 0.87]])
    load = np.array([[1.0, 0.5, 0.3, 0.9, 0.8, 0.6]])
    ability = np.array([[-2.0, -1.5, 0.0, 0.5, 0.75, 1.4]])
    freq = 0.15
    low, high = _conditioned_survival(q, load, 0.85, freq)
    a, b = (
        marginal._field_marginals(ability, low),
        marginal._field_marginals(ability, high),
    )
    pa = 1.0 - sum(_zero_one_two(low))
    pb = 1.0 - sum(_zero_one_two(high))
    integrated = (freq * a * pa + (1.0 - freq) * b * pb) / (
        freq * pa + (1.0 - freq) * pb
    )

    exact = np.zeros(ability.shape + (3,))
    retained = 0.0
    for pattern in product((False, True), repeat=q.shape[1]):
        use = np.asarray(pattern)
        if use.sum() < 3:
            continue
        contribution = (
            freq * np.where(use, low, 1.0 - low).prod()
            + (1.0 - freq) * np.where(use, high, 1.0 - high).prod()
        )
        retained += contribution
        order = prior.v1.v7._marginals(
            ability[0, use], np.array([use.sum()]), [1.0] * 3
        )
        exact[0, use] += contribution * order
    exact /= retained
    np.testing.assert_allclose(integrated, exact, atol=1.0e-11, rtol=0.0)
    return {
        "independent_error": independent_check,
        "joint_max_abs_error": float(np.abs(integrated - exact).max()),
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (__file__, prior.__file__, marginal.__file__, metrics.__file__)
    }
    anchor, _, periods, originals = prior._periods(pins)
    fit_periods = {str(year): periods[str(year)][0] for year in prior.FIT}
    prior_rows = pd.concat(
        [panel.rows for panel in fit_periods.values()], ignore_index=True
    )
    course_amplitude, fitted_diagnostic = _learn_course_risk(fit_periods)
    board = _rules()
    store = ArtifactStore(output.resolve())
    registration = c.seal(
        {
            "v4_release_sha": anchor["release_sha"],
            "settings": board,
            "fit_years": list(prior.FIT),
            "freeze_year": 2023,
            "fit_last_day": str(prior_rows.race_date.max()),
            "same_day_odds_used": False,
            "morning_formal_sed_receipts": originals,
            "source_sha": pins,
            "method": "Same individual survival and finishing strengths in correlated and independent models. Transfer only the log-rank-mass difference to v4.",
            "no_post_race_inputs": "Results are consumed only as fitting labels and for scoring. Card features are the existing verified v4 covariates.",
            "numeric_audit": _numerical_audit(),
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    development_panel, development_guard, _ = periods["2023"]
    dev = {}
    for name in ("2023", *HOLDOUTS):
        panel, _, _ = periods[name]
        c.require(
            str(prior_rows.race_date.max()) < str(panel.days.min()),
            "HURDLE_SHARED_DATES",
        )
        c.require(
            set(marginal.RISK_COLUMNS) <= set(panel.rows.columns),
            "HURDLE_SHARED_CARD_COLUMNS",
        )
    q_dev = np.clip(
        marginal._completion(prior_rows, development_panel.rows, "trained_pooled"),
        0.08,
        0.999,
    )
    mask = np.ones(len(development_panel.sizes), bool)
    for key, q, _, _, _, _ in _predictions(
        development_panel, development_guard, q_dev, course_amplitude, board
    ):
        dev[key] = metrics._score(development_panel, q, mask)
    fixed = {
        min(
            (k for k, v in board.items() if v["family"] == family),
            key=lambda key: (dev[key]["worst_relative"], key),
        )
        for family in FAMILIES
    }
    fixed = {key: board[key] for key in sorted(fixed)}
    selection = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "fixed": fixed,
            "training_course_amplitudes": course_amplitude,
            "selection_metrics": dev,
        },
        "selection_sha",
    )
    store.write_json("selection.json", selection)
    results, vectors = {}, []
    for period in HOLDOUTS:
        panel, guard, _ = periods[period]
        q = np.clip(
            marginal._completion(prior_rows, panel.rows, "trained_pooled"), 0.08, 0.999
        )
        if period == "morning":
            shock = panel.rows.assign(win_odds=899.0, place_odds=1.05, finish_order=0.0)
            np.testing.assert_array_equal(
                q,
                np.clip(
                    marginal._completion(prior_rows, shock, "trained_pooled"),
                    0.08,
                    0.999,
                ),
            )
        mask = np.ones(len(panel.sizes), bool)
        result = {}
        for key, forecast, ind, joint, score_ind, score_joint in _predictions(
            panel, guard, q, course_amplitude, fixed
        ):
            comparison = prior.ref._panel(panel.rows, ind)
            result[key] = {
                "increment_vs_v4": metrics._score(panel, forecast, mask, detail=True),
                "direct_correlated_vs_independent": metrics._score(
                    comparison, joint, mask, detail=True
                ),
                "completion_independent": score_ind,
                "completion_correlated": score_joint,
            }
            if period == "morning":
                frame = panel.rows[KEYS].assign(candidate=key, individual_completion=q)
                for label, values in (
                    ("v4", panel.p),
                    ("forecast", forecast),
                    ("independent", ind),
                    ("correlated", joint),
                ):
                    for j, name in enumerate(HEADS):
                        frame[f"{label}_{name}"] = values[:, j]
                vectors.append(frame)
        results[period] = result
        print(period, len(panel.sizes), flush=True)
    path = store.write_parquet(
        "morning-vectors.parquet", pd.concat(vectors, ignore_index=True)
    )
    passing = [
        key
        for key in fixed
        if all(
            max(results[entry][key]["increment_vs_v4"]["delta"].values()) < 0
            for entry in HOLDOUTS
            if entry != "recent_pooled"
        )
    ]
    report = c.seal(
        {
            "registration_sha": registration["registration_sha"],
            "selection_sha": selection["selection_sha"],
            "v4_release_sha": anchor["release_sha"],
            "same_day_odds_used": False,
            "production_changed": False,
            "saved_quote_and_result_mutation_invariant": True,
            "settings_screened": len(board),
            "fixed": fixed,
            "results": results,
            "source_sha": pins,
            "training_leave_year_out_completion_dependence": fitted_diagnostic,
            "passes_all_primary": passing,
            "morning_vectors_sha": c.file_sha(path),
        },
        "report_sha",
    )
    return store.write_json("report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
