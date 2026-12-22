"""Fit past-only combinations on the adopted turf rival-context foundation."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from . import stable_flat_adopted_base_ensembles as components
from . import stable_flat_rival_2023_confirmation as earlier
from . import stable_flat_rival_base_study as study

flat, c, policy = study.flat, study.c, study.train
KEYS, HEADS = study.KEYS, study.HEADS
OUT = flat.production.ROOT / "stable-turf-rival-meta-20261203-v1"
MAIN, PLAIN = "all_rival_and_pace", "both_rival_sources"
STREAMS = (MAIN, PLAIN, "small_leaves", "ordinal_cal")
FIXED = {
    "plain_12": (0.125, 0.0, 0.0),
    "plain_25": (0.25, 0.0, 0.0),
    "small_12": (0.0, 0.125, 0.0),
    "ordinal_12": (0.0, 0.0, 0.125),
    "ordinal_25": (0.0, 0.0, 0.25),
    "plain_ordinal_12": (0.125, 0.0, 0.125),
    "diversified_30": (0.10, 0.10, 0.10),
}
LEARNED = {
    "prior_simplex": ("pooled", 0.006),
    "prior_simplex_shrunk": ("pooled", 0.025),
    "prior_rival_disagreement": ("rival", 0.015),
    "prior_ordinal_disagreement": ("ordinal", 0.015),
    "prior_field_size": ("field", 0.015),
}
YEARS = ("2023", "2024", "2025", "2026")


def _prefix(name):
    return [f"{name}_{head}" for head in HEADS]


def _with(frame, name, numbers):
    return frame.assign(**dict(zip(_prefix(name), numbers.T, strict=True)))


def _score_replay(panel, values, reference):
    panel.check(values)
    event = flat.comparison._vector_scores(panel, values)
    for metric in flat.comparison.METRICS:
        numerator, denominator = event[metric]
        np.testing.assert_allclose(
            numerator.sum() / denominator.sum(), reference[metric], atol=5e-13, rtol=0
        )


def _load(pins):
    main, main_reg = components._source(study.OUT, pins)
    early, early_reg = components._source(earlier.OUT, pins)
    prior, prior_reg = components._source(components.OUT, pins)
    active, controls = flat.production.load(pins)
    archived, saved = controls["turf"]
    reference, reference_reg = components._source(
        policy.OUTPUT / "2026-07-01" / "rival-context-v1", pins
    )
    c.require(
        reference_reg["source_study_sha"] == main["report_sha"]
        and reference_reg["policy"]["arm"] == MAIN
        and reference["files"]
        == {Path(k).name: v for k, v in main["fits"]["2026-07-01"][MAIN].items()}
        and early_reg["source_study_sha"] == main["report_sha"]
        and main_reg["same_day_jra_odds_used"] is False
        and prior_reg["same_day_jra_odds_in_input"] is False
        and main["same_day_odds_mutation_invariance"] is True,
        "TURF_META_SIGNED_CONTROLS",
    )
    for name, sha in reference["files"].items():
        flat._checked_file(
            policy.OUTPUT / "2026-07-01" / "rival-context-v1" / name, sha, pins
        )
    tape = flat.production._table(
        components.OUT / "component-predictions.parquet", prior["prediction_sha"], pins
    )
    rows, _, form, _, _, _, _, _ = flat._inputs(pins)
    rows = rows.loc[
        rows.track_code.eq(1) & rows.race_date.between("2024-01-01", "2025-12-31")
    ].reset_index(drop=True)
    through = "2025-12-31"
    start = (
        "2022-06-30"  # Covers the longest 540-day query, with room for rival followups.
    )
    rows = rows.assign(
        **dict(
            zip(
                flat.CLOCK,
                flat._clock_history(
                    rows, form.loc[form.race_date.between(start, through)]
                ).T,
                strict=True,
            )
        )
    )
    raw_path = flat.refinement.RELEASE / "form.parquet"
    flat._checked_file(raw_path, main_reg["source_files"][str(raw_path)], pins)
    raw = pd.read_parquet(
        raw_path,
        columns=list(dict.fromkeys([*KEYS, *study.style.RAW])),
        filters=[
            ("track_code", "==", 1),
            ("race_date", ">=", start),
            ("race_date", "<=", through),
        ],
    )
    rows = study._project(rows, raw)
    development = {k: [] for k in (MAIN, PLAIN)}
    for year in (2024, 2025):
        for month in (1, 7):
            start_half = date(year, month, 1).isoformat()
            end_half = date(year + (month == 7), 1 if month == 7 else 7, 1).isoformat()
            part = rows.loc[rows.race_date.ge(start_half) & rows.race_date.lt(end_half)]
            for arm, forecasts in development.items():
                model, spec = components._load_model(
                    study.OUT, main["fits"][start_half][arm], pins
                )
                forecasts.append(flat._predict(model, part, spec))
    development = {
        arm: pd.concat(parts, ignore_index=True) for arm, parts in development.items()
    }
    result = {}
    for period in (*YEARS, "morning"):
        panel = flat.p.Panel(
            saved
            if period == "morning"
            else archived.loc[archived.race_date.str[:4].eq(period)]
        )
        keys = panel.rows[KEYS]
        values = flat._join(
            keys,
            tape.loc[tape.group.eq("morning" if period == "morning" else "archive")],
            _prefix("small_leaves") + _prefix("ordinal_cal"),
        )
        for name in (MAIN, PLAIN):
            if period == "2023":
                location = f"{name}.parquet"
                part = flat.production._table(
                    earlier.OUT / location, early["prediction_sha"][location], pins
                )
            elif period in ("2024", "2025"):
                part = development[name]
            else:
                role = "morning" if period == "morning" else "historic"
                location = f"predictions/{name}-{role}.parquet"
                part = flat.production._table(
                    study.OUT / location, main["prediction_sha"][location], pins
                )
            candidate = flat._join(keys, part, HEADS)[HEADS].to_numpy(float)
            if period in ("2024", "2025"):
                _score_replay(
                    panel,
                    candidate,
                    main["development"]["turf"][name]["vs_halfyear_foundation"][period][
                        "candidate"
                    ],
                )
            values = _with(values, name, candidate)
        result[period] = (
            panel,
            np.stack(
                [values[_prefix(name)].to_numpy(float) for name in STREAMS], axis=2
            ),
        )
    return result, main["report_sha"], reference["report_sha"], active


def _objective_tensor(panel, cube):
    _, winners, top2, paid, indices, depth = panel.labels
    return (
        cube[winners, 0],
        cube[:, 1] - top2[:, None],
        cube[indices, depth] - paid[:, None],
        indices,
    )


def _buckets(cube, panel, kind):
    if kind == "pooled":
        return np.zeros(len(cube), dtype=bool)
    if kind == "field":
        return (panel.sizes >= 13)[panel.races]
    column = 1 if kind == "rival" else 3
    threshold = 0.035 if kind == "rival" else 0.08
    disagreement = 0.5 * np.add.reduceat(
        np.abs(cube[:, 0, 0] - cube[:, 0, column]), panel.starts
    )
    return (disagreement >= threshold)[panel.races]


def _learn(data, cutoff, kind, penalty):
    winner, top2, place = [[], []], [[], []], [[], []]
    for panel, cube in data:
        _, winners, _, _, paid, _ = panel.labels
        win, top, plc, _ = _objective_tensor(panel, cube)
        known = panel.rows.race_date.lt(cutoff).to_numpy()
        bucket = _buckets(cube, panel, kind)
        for idx in range(2):
            visible = known & (bucket == bool(idx))
            winner[idx].append(win[visible[winners]])
            top2[idx].append(top[visible])
            place[idx].append(plc[visible[paid]])
    answer, races = [], []
    for idx in range(2 if kind != "pooled" else 1):
        w, t, p = (np.vstack(x[idx]) for x in (winner, top2, place))
        races.append(len(w))
        if len(w) < 120 or not len(p):
            answer.append([0.0, 0.0, 0.0])
            continue
        dw, dt, dp = (a[:, 1:] - a[:, :1] for a in (w, t, p))
        norm = [-np.log(w[:, 0]).mean(), (t[:, 0] ** 2).mean(), (p[:, 0] ** 2).mean()]

        def loss(x):
            win = w[:, 0] + dw @ x
            top = t[:, 0] + dt @ x
            paid = p[:, 0] + dp @ x
            value = (
                -np.log(win).mean() / norm[0]
                + np.mean(top**2) / norm[1]
                + np.mean(paid**2) / norm[2]
            )
            grad = -(dw / win[:, None]).mean(axis=0) / norm[0]
            grad += 2 * (dt * top[:, None]).mean(axis=0) / norm[1]
            grad += 2 * (dp * paid[:, None]).mean(axis=0) / norm[2]
            return value + penalty * (x @ x), grad + 2 * penalty * x

        fitted = minimize(
            loss,
            np.zeros(3),
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 0.75)] * 3,
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda x: 0.75 - x.sum(),
                    "jac": lambda x: -np.ones(3),
                }
            ],
            options={"ftol": 1e-12, "maxiter": 120},
        )
        c.require(
            fitted.success and fitted.x.sum() <= 0.75000000001, "TURF_META_CONVEX_FIT"
        )
        answer.append(fitted.x.tolist())
    return answer, races


def _apply(panel, cube, kind, weights):
    diff = cube[:, :, 1:] - cube[:, :, :1]
    if kind == "pooled":
        return cube[:, :, 0] + diff @ np.asarray(weights[0])
    gate = _buckets(cube, panel, kind)
    weight = np.asarray(weights)[gate.astype(int)]
    return cube[:, :, 0] + np.einsum("nci,ni->nc", diff, weight)


def _score(results, role):
    scopes = {str(y): [str(y)] for y in YEARS if y in results}
    if "2024" in results:
        scopes["2024-25"] = ["2024", "2025"]
    if role == "confirm":
        scopes["morning"] = ["morning"]
    arms = list(next(iter(results.values())))
    return {
        name: {
            key: {
                ref: flat.comparison._summary(
                    {y: (results[y][name][i], *results[y][name][2:]) for y in years},
                    years,
                )
                for ref, i in (("vs_adopted_turf", 0), ("vs_v16", 1))
            }
            for key, years in scopes.items()
        }
        for name in arms
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__).resolve()): c.file_sha(Path(__file__))}
    data, study_sha, training_sha, active = _load(pins)
    registration = c.seal(
        {
            "source_files": pins,
            "fixed": FIXED,
            "learned": LEARNED,
            "streams": STREAMS,
            "study_sha": study_sha,
            "adopted_training_sha": training_sha,
            "serving_reference": active,
            "same_day_jra_odds_in_input": False,
            "selection": "frozen using 2024-25, three point improvements required",
            "confirm": "2026 and actual saved 09:00",
            "learned_cutoff": "previous outcomes at least eight days before each half-year; saved 2026 uses 2026 H2 weights",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    fits = {}

    def evaluate(years, arms):
        events = {}
        for period in years:
            panel, cube = data[period]
            original = flat.comparison._vector_scores(panel, cube[:, :, 0])
            endpoint = panel.rows.race_date.str[:7].map(
                lambda stamp: stamp[:4] + ("-01-01" if stamp[5:] <= "06" else "-07-01")
            )
            forecasts = {}
            for name in arms:
                if name in FIXED:
                    values = _apply(panel, cube, "pooled", [FIXED[name]])
                else:
                    kind, penalty = LEARNED[name]
                    values = np.empty_like(cube[:, :, 0])
                    for anchor in endpoint.unique():
                        select = endpoint.eq(anchor).to_numpy()
                        sub = flat.p.Panel(panel.rows.loc[select])
                        cutoff = (
                            date.fromisoformat(anchor) - timedelta(days=7)
                        ).isoformat()
                        if (name, anchor) not in fits:
                            learning = [data[y] for y in YEARS if y <= anchor[:4]]
                            fits[name, anchor] = _learn(learning, cutoff, kind, penalty)
                        values[select] = _apply(
                            sub, cube[select], kind, fits[name, anchor][0]
                        )
                panel.check(values)
                forecasts[name] = (
                    original,
                    panel.base,
                    flat.comparison._vector_scores(panel, values),
                    panel.days,
                )
            events[period] = forecasts
        return events

    arms = [*FIXED, *LEARNED]
    development = _score(evaluate(["2024", "2025"], arms), "develop")
    finalists = [
        n
        for n in arms
        if development[n]["2024-25"]["vs_adopted_turf"]["all_three_improved"]
    ]
    decision = c.seal(
        {"registration_sha": registration["registration_sha"], "finalists": finalists},
        "selection_sha",
    )
    store.write_json("selection.json", decision)
    # Keep confirmation of rejected arms visible as a diagnostic, never as a selection basis.
    confirmation = _score(evaluate(["2026", "morning"], arms), "confirm")
    winners = [
        n
        for n in finalists
        if all(
            s["vs_adopted_turf"]["all_three_improved"] for s in confirmation[n].values()
        )
    ]
    tapes = []
    for period, (panel, cube) in data.items():
        frame = panel.rows[KEYS].assign(period=period)
        for col, name in enumerate(STREAMS):
            frame = _with(frame, name, cube[:, :, col])
        tapes.append(frame)
    path = store.write_parquet(
        "components.parquet", pd.concat(tapes, ignore_index=True)
    )
    return store.write_json(
        "report.json",
        c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "selection_sha": decision["selection_sha"],
                "development": development,
                "confirmation": confirmation,
                "confirmed": winners,
                "source_prediction_sha": c.file_sha(path),
                "learned_fits": {
                    f"{name}:{anchor}": {"weights": w, "races": support}
                    for (name, anchor), (w, support) in fits.items()
                },
                "development_probability_score_parity": True,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(run(parser.parse_args().output), flush=True)
