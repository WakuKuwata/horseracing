"""Score conditional race finishing orders against the scheduled JRDB v14 release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_eval import stable_forecast as serving
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from . import stable_turf_matchup_amplified_release as amplified
from . import stable_v12_v4_joint_scores as scores
from . import stable_v13_forward_residuals as prior

p, c, ROOT = prior.p, prior.c, prior.ROOT
KEYS, HEADS, LABELS, METRICS = prior.KEYS, prior.HEADS, prior.LABELS, prior.METRICS
SURFACES = ("turf", "dirt")
PERIODS = ("2023", "2024", "2025", "2026", "morning")
COMPONENTS = {
    "neighbor_strength": (0, 1),
    "arrival_profile": (2, 3),
    "favorite_contingency": (4, 5),
    "field_crowding": (6, 7),
    "joint_interactions": tuple(range(8)),
}
PENALTIES, SHARES = (0.025, 0.12), (0.20, 0.50, 0.80)
RECEIPT = serving.artifact_root(c.ROOT) / (
    "deployment/turf-obstacle-adjustments-20261202-v1/receipt.json"
)


def _document(path, field, pins):
    pins[str(path)] = c.file_sha(path)
    return c.sealed(c.read(path), field)


def _order(frame):
    return frame.sort_values([*KEYS[:2], "horse_number"], kind="stable").reset_index(
        drop=True
    )


def _inputs(pins):
    receipt = _document(RECEIPT, "receipt_sha", pins)
    established = receipt["scheduled"]["flat"]
    active = serving.release_for(
        c.ROOT, date.fromisoformat(receipt["effective_date"]), now=datetime.now(UTC)
    )
    c.require(
        established == active
        and active["model_version"] == amplified.MODEL
        and receipt["including_same_day_odds_as_probability_input"] is False,
        "CONDITIONAL_ORDER_ACTIVE_RELEASE",
    )
    path = amplified.release_path(c.ROOT)
    manifest = _document(path, "release_sha", pins)
    c.require(
        manifest["release_sha"] == active["release_sha"]
        and manifest["target_market_prices_used"] is False,
        "CONDITIONAL_ORDER_MANIFEST",
    )
    name = "morning-predictions.parquet"
    morning = prior._table(path.with_name(name), manifest["files"][name], pins)
    reference = ROOT / "stable-v13-forward-residuals-20261202-v2"
    ref = _document(reference / "report.json", "report_sha", pins)
    c.require(
        ref["release_sha"] == manifest["parent_release_sha"],
        "CONDITIONAL_ORDER_BASE_REFERENCE",
    )
    result = {}
    for surface, root in (("turf", prior.TURF), ("dirt", prior.DIRT)):
        study = _document(root / "report.json", "report_sha", pins)
        c.require(
            study["same_day_odds_used"] is False
            and set(study["annual_training"]) == set(map(str, range(2022, 2027))),
            "CONDITIONAL_ORDER_ARCHIVE_PERIODS",
        )
        c.require(
            (
                surface == "turf"
                and study["flat_release_sha"] == manifest["grandparent_release_sha"]
            )
            or (
                surface == "dirt"
                and study["release_sha"] == manifest["parent_release_sha"]
            ),
            "CONDITIONAL_ORDER_ARCHIVE_RELEASE",
        )
        archived = _order(
            prior._table(
                root / "predictions.parquet",
                study["output_file_sha"]["predictions.parquet"],
                pins,
            )
        )
        groups = archived.groupby(KEYS[:2], sort=False, observed=True).size().to_numpy()
        parent, previous = (
            archived[[f"{prefix}_{h}" for h in HEADS]].to_numpy(float)
            for prefix in ("candidate", "baseline")
        )
        track = 1 if surface == "turf" else 2
        values, held, _ = amplified.apply(
            archived[KEYS].assign(track_code=track), groups, parent, previous
        )
        c.require(not held, "CONDITIONAL_ORDER_ARCHIVE_BASE_FALLBACK")
        records = archived[[*KEYS, *LABELS]].assign(
            **dict(zip(HEADS, values.T, strict=True))
        )
        saved = _order(morning.loc[morning.surface.eq(surface)])
        exact = saved[[*KEYS, *LABELS]].assign(
            **{h: saved[f"candidate_{h}"] for h in HEADS}
        )
        expected = ref["results"][surface]["forecast_sha"]
        archived_file = reference / f"{surface}-frozen-predictions.parquet"
        pins[str(archived_file)] = c.file_sha(archived_file)
        c.require(
            pins[str(archived_file)] == expected[archived_file.name],
            "CONDITIONAL_ORDER_ARCHIVE_CROSSCHECK",
        )
        prefix = f"{amplified.RULE}_" if surface == "turf" else ""
        frozen = _order(
            pd.read_parquet(
                archived_file,
                columns=[*KEYS, *[prefix + h for h in HEADS]],
                filters=[("cohort", "!=", "morning")],
            )
        )
        check = records.loc[records.race_date.ge("2023"), [*KEYS, *HEADS]].reset_index(
            drop=True
        )
        pd.testing.assert_frame_equal(check[KEYS], frozen[KEYS], check_dtype=False)
        np.testing.assert_array_equal(
            check[HEADS].to_numpy(), frozen[[prefix + h for h in HEADS]].to_numpy()
        )
        c.require(
            not set(exact.race_id) & set(records.race_id)
            and records.race_date.max() < exact.race_date.min()
            and exact.race_id.nunique() == (56 if surface == "turf" else 60),
            "CONDITIONAL_ORDER_SAVED_FIELDS",
        )
        result[surface] = records, exact
    return active, result


def _context(prob):
    """Build runner and rival descriptors using only the incumbent probabilities."""
    n = prob.shape[1]
    win = prob[:, :, 0]
    second = np.maximum(prob[:, :, 1] - win, 1e-12)
    third = np.maximum(prob[:, :, 2] - prob[:, :, 1], 1e-12)
    strength = np.log(np.maximum(win * n, 1e-9)).clip(-4, 3)
    second_shape = np.log(second / np.maximum(win, 1e-12)).clip(-3, 3)
    late_shape = np.log(third / second).clip(-3, 3)
    front = win / np.maximum(prob[:, :, 2], 1e-12)
    distance = strength[:, :, None] - strength[:, None, :]
    near = np.exp(-np.abs(distance) / 0.6)
    gap_second = second_shape[:, :, None] - second_shape[:, None, :]
    gap_late = late_shape[:, :, None] - late_shape[:, None, :]
    same_shape = np.exp(-np.abs(gap_second) - 0.6 * np.abs(gap_late))
    stronger_rival = np.tanh(distance)
    rivals = strength[:, :, None]
    runner = strength[:, None, :]
    crowd = near * (1 - np.eye(n)[None, :, :])
    pressure = ((win[:, :, None]) * crowd).sum(axis=1)
    rival_shapes = (same_shape * (1 - np.eye(n)[None, :, :])).mean(axis=1)
    local = np.stack((strength, second_shape, late_shape, front), axis=2)
    edge = np.stack(
        (
            near,
            near * stronger_rival,
            same_shape,
            same_shape * stronger_rival,
            np.tanh(rivals) * second_shape[:, None, :],
            np.tanh(rivals - runner) * front[:, None, :],
            near * pressure[:, None, :],
            near * rival_shapes[:, None, :],
        ),
        axis=3,
    )
    others = 1 - np.eye(n)[None, :, :]
    pair_summary = np.sum(edge * (win[:, :, None, None] * others[..., None]), axis=1)
    return local, edge, pair_summary, np.log(np.maximum(win, 1e-12))


def _training(panel, columns):
    finish = np.select(
        [
            panel.rows.win.to_numpy(bool),
            panel.rows.top2.to_numpy(bool),
            panel.rows.top3.to_numpy(bool),
        ],
        [1, 2, 3],
        default=4,
    )
    data = [[], [], []]
    for size, rows in panel.rows_by_size.items():
        observed = finish[rows]
        valid = np.logical_and.reduce(
            [np.sum(observed == k, axis=1) == 1 for k in (1, 2, 3)]
        )
        if not valid.any():
            continue
        local, edges, pair, offset = _context(panel.p[rows[valid]])
        index = np.arange(len(local))
        ranks = np.column_stack(
            [np.argmax(observed[valid] == k, axis=1) for k in (1, 2, 3)]
        )
        max_size = max(panel.rows_by_size)
        width = len(columns)
        masked = np.zeros(offset.shape, dtype=bool)
        for stage in range(3):
            if stage == 0:
                terms = pair[:, :, columns]
            else:
                earlier = edges[index[:, None], ranks[:, :stage]].mean(axis=1)
                terms = earlier[:, :, columns]
            values = np.concatenate((local, terms), axis=2)
            pad = max_size - size
            data[stage].append(
                (
                    np.pad(values, [(0, 0), (0, pad), (0, 0)]),
                    np.pad(
                        np.where(masked, -np.inf, offset),
                        [(0, 0), (0, pad)],
                        constant_values=-np.inf,
                    ),
                    ranks[:, stage],
                )
            )
            masked[index, ranks[:, stage]] = True
        c.require(local.shape[2] + width == 4 + width, "CONDITIONAL_ORDER_DESIGN")
    return [
        tuple(np.concatenate(part, axis=0) for part in zip(*items, strict=True))
        for items in data
    ]


def _fit(panel, columns, penalty):
    result = []
    for x, offset, target in _training(panel, columns):
        indices = np.arange(len(x))
        actual = x[indices, target]

        def objective(coefficients):
            logits = offset + x @ coefficients
            loss = (logsumexp(logits, axis=1) - logits[indices, target]).mean()
            gradient = np.einsum("ri,rij->j", softmax(logits, axis=1), x) / len(
                x
            ) - actual.mean(axis=0)
            return (
                loss + penalty * coefficients @ coefficients / 2,
                gradient + penalty * coefficients,
            )

        fit = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
        c.require(
            fit.success and np.isfinite(fit.x).all(), "CONDITIONAL_ORDER_OPTIMIZE"
        )
        result.append(fit.x)
    return result


def _marginals(panel, columns, coefficients):
    """Integrate every possible winner and every ordered pair of early finishers."""
    out = np.empty_like(panel.p)
    for count, keys in panel.rows_by_size.items():
        diagonal = np.eye(count, dtype=bool)
        unavailable = diagonal[:, None, :] | diagonal[None, :, :]
        for start in range(0, len(keys), 128):
            rows = keys[start : start + 128]
            local, edge, pair, offset = _context(panel.p[rows])
            s1, s2, s3 = coefficients
            selected = edge[:, :, :, columns]
            first = softmax(
                offset + local @ s1[:4] + pair[:, :, columns] @ s1[4:], axis=1
            )
            second_scores = (offset + local @ s2[:4])[:, None, :] + selected @ s2[4:]
            second = softmax(
                np.where(diagonal[None, :, :], -np.inf, second_scores), axis=2
            )
            joint = first[:, :, None] * second
            third_base = (offset + local @ s3[:4])[:, None, None, :]
            added = selected @ s3[4:]
            third_scores = third_base + 0.5 * (
                added[:, :, None, :] + added[:, None, :, :]
            )
            third_conditional = softmax(
                np.where(unavailable[None, :, :, :], -np.inf, third_scores), axis=3
            )
            third = np.einsum("rjk,rjki->ri", joint, third_conditional)
            out[rows] = np.stack(
                (first, first + joint.sum(axis=1), first + joint.sum(axis=1) + third),
                axis=2,
            )
    panel.check(out)
    return out


def _mass(x):
    return np.diff(np.column_stack((np.zeros(len(x)), x, np.ones(len(x)))), axis=1)


def _catalog():
    rules = (
        {"family": f, "penalty": pen, "transport": mode, "share": w}
        for f, pen, mode, w in product(
            ("independent_control", *COMPONENTS),
            PENALTIES,
            ("direct", "anchored"),
            SHARES,
        )
        if f != "independent_control" or mode == "direct"
    )
    return {c.digest(rule)[:16]: rule for rule in rules}


def _fits(panel):
    return {
        (family, pen): _fit(panel, cols, pen)
        for (family, cols), pen in product(
            {"independent_control": (), **COMPONENTS}.items(), PENALTIES
        )
    }


def _predict(panel, rules, fits):
    context = {"independent_control": (), **COMPONENTS}
    direct = {}
    anchored = {}
    for key, rule in rules.items():
        family, penalty = rule["family"], rule["penalty"]
        terms = family, penalty
        if terms not in direct:
            direct[terms] = _marginals(panel, context[family], fits[terms])
        destination = direct[terms]
        if rule["transport"] == "anchored":
            if terms not in anchored:
                parent = "independent_control", penalty
                if parent not in direct:
                    direct[parent] = _marginals(panel, (), fits[parent])
                # Carry only the conditional interaction's incremental rank-mass
                # ratio onto the deployed forecasts, retaining both mass constraints.
                numerator = np.maximum(_mass(destination), 1e-13)
                denominator = np.maximum(_mass(direct[parent]), 1e-13)
                anchored[terms] = panel._balanced(
                    np.log(numerator / denominator).clip(-1.25, 1.25)
                )
            destination = anchored[terms]
        output = panel.p + rule["share"] * (destination - panel.p)
        panel.check(output)
        yield key, output


def _events(panel, rules, fits):
    events = {}
    for key, vectors in _predict(panel, rules, fits):
        events[key] = panel.base, prior._vector_scores(panel, vectors), panel.days
    return events


def _surface(archive, morning, rules, store, surface):
    # Project input columns explicitly. Official outcomes are used only to fit
    # earlier orders and to score an already constructed distribution.
    use = [*KEYS, *LABELS, *HEADS]
    frame = archive[use]
    saved = p.Panel(morning[use])
    first = p.Panel(frame.loc[frame.race_date.lt("2022-07-01")])
    dev = p.Panel(
        frame.loc[frame.race_date.ge("2022-07-01") & frame.race_date.lt("2023")]
    )
    fitted = _fits(first)
    dev_events = _events(dev, rules, fitted)

    def key_loss(key):
        base, new, _ = dev_events[key]
        old, changed = map(p.accuracy._summarize, (base, new))
        return max((changed[m] - old[m]) / old[m] for m in METRICS)

    groups = {(r["family"], r["transport"]) for r in rules.values()}
    locked = {
        min(
            (k for k, r in rules.items() if (r["family"], r["transport"]) == group),
            key=lambda k: (key_loss(k), k),
        )
        for group in groups
    }
    selected = {k: r for k, r in rules.items() if k in locked}
    registration = c.seal(
        {
            "period": "2022 H2",
            "coefficients_fit": "2022 H1",
            "family_settings_selected": sorted(locked),
            "development_worst_relative": {k: key_loss(k) for k in rules},
        },
        "selection_sha",
    )
    store.write_json(f"{surface}-selection.json", registration)
    print(surface, "frozen", len(locked), flush=True)
    collected, estimates, forecasts, folds = {}, {}, [], {}
    for year in PERIODS:
        cutoff = "2025-12-31" if year == "morning" else f"{int(year) - 1}-12-31"
        history = p.Panel(frame.loc[frame.race_date.le(cutoff)])
        panel = (
            saved
            if year == "morning"
            else p.Panel(frame.loc[frame.race_date.str.startswith(year)])
        )
        c.require(
            history.days.max() < panel.days.min(), "CONDITIONAL_ORDER_FOLD_OVERLAP"
        )
        if year != "morning":
            fitted = _fits(history)
        folds[year] = dict(
            fit_first=history.days.min(),
            fit_last=history.days.max(),
            evaluation_first=panel.days.min(),
            evaluation_last=panel.days.max(),
            evaluation_races=len(panel.sizes),
        )
        predictions = panel.rows[use].assign(cohort=year)
        collected[year], estimates[year] = {}, {}
        if year == "morning":
            # Probe the full model entry scope with irrelevant target-race price aliases.
            false_quotes = morning.assign(
                win_odds=1.01,
                place_odds=500.0,
                place_low=1.0,
                place_high=700.0,
                market_rank=1,
                odds10_win=333.0,
            )
            identical = p.Panel(false_quotes[use])
            mutated = dict(_predict(identical, rules, fitted))
        for key, prob in _predict(panel, rules, fitted):
            if year == "morning":
                np.testing.assert_array_equal(prob, mutated[key])
            collected[year][key] = (
                panel.base,
                prior._vector_scores(panel, prob),
                panel.days,
            )
            estimates[year][key] = scores._score(
                panel, prob, np.ones(len(panel.sizes), bool)
            )
            if key in selected:
                predictions[[f"{key}_{head}" for head in HEADS]] = prob
        forecasts.append(predictions)
        print(surface, year, len(panel.sizes), flush=True)
    board = {}
    for key in rules:
        event = {year: results[key] for year, results in collected.items()}
        teacher = prior._summary(event, ("2023", "2024"))
        morning = prior._summary(event, ("morning",))
        board[key] = {
            "teacher": teacher,
            "morning": morning,
            "also_passes": [
                y
                for y in PERIODS[:-1]
                if all(d < 0 for d in estimates[y][key]["delta"].values())
            ],
            "annual": {year: estimates[year][key] for year in PERIODS[:-1]},
        }
    name = f"{surface}-frozen-predictions.parquet"
    frozen = store.write_parquet(name, pd.concat(forecasts, ignore_index=True))
    passes = [
        k
        for k, r in board.items()
        if r["teacher"]["all_three_improved"] and r["morning"]["all_three_improved"]
    ]
    return {
        "selection_sha": registration["selection_sha"],
        "folds": folds,
        "all_results": board,
        "exploratory_passes_including_frozen": passes,
        "frozen_passes": [k for k in passes if k in locked],
        "frozen_prediction_sha": c.file_sha(frozen),
        "frozen_count": len(locked),
        "morning_quote_mutation_invariant": True,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(m)): c.file_sha(Path(m))
        for m in (__file__, prior.__file__, amplified.__file__, scores.__file__)
    }
    active, input_ = _inputs(pins)
    rules = _catalog()
    registration = c.seal(
        {
            "flat_release_sha": active["release_sha"],
            "model": active["model_version"],
            "inputs_sha": pins,
            "rules": rules,
            "same_day_odds_used": False,
            "scheme": "Fit on 2022 H1, choose per family and transport in 2022 H2, refit only on prior full years. "
            "Teacher pool 2023 plus 2024. 2025 and 2026 separately. Saved morning uses exact v14 "
            "baseline, and coefficients through 2025.",
            "method": "Learn second and third conditional on actual earlier finishers in fitting only. At inference "
            "sum over all possible first and second pairs. Compare direct distribution blending with "
            "transport of the conditional interaction's difference over same-class independent controls.",
            "scope": "Chronological v14 recipe reconstructions for historical periods; previously used AM snapshots. "
            "All settings' test results are retrospective diagnostics. Only previously selected settings count.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    estimates = {s: _surface(*input_[s], rules, store, s) for s in SURFACES}
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "flat_release_sha": active["release_sha"],
                "settings_per_surface": len(rules),
                "results": estimates,
                "production_changed": False,
                "same_day_odds_used": False,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
