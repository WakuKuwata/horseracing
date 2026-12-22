"""Compare horse-specific rank dispersion with equal noise and the odds-free releases."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

from . import stable_obstacle_conditional_reliability as hurdle
from . import stable_probability_audit as vintage
from . import stable_v12_expanded_morning as morning
from . import stable_v12_v4_depth_calibration as baseline
from . import stable_v12_v4_joint_scores as scoring

p, c, audit = baseline.probe, baseline.common, baseline.audit
KEYS, HEADS, METRICS = p.KEYS, p.HEADS, p.METRICS
SURFACES = {"turf": 1, "dirt": 2, "obstacle": 3}
FIT_YEARS_HURDLE = range(2020, 2027)
SPLIT = "2024-07-01"
RESULT_LAG = 8
LOOKBACK = 900
HISTORICAL_TAIL = "2026-11-08"
RANK_UTILITY = np.array([1.0, 2 / 3, 1 / 3, 0.0])
HISTORY = {
    "centered_recent_same": (180, 0.0, True),
    "centered_recent_cross": (180, 0.30, True),
    "centered_long_same": (365, 0.0, True),
    "raw_recent_same": (180, 0.0, False),
}
AMPLITUDES = (0.40, 0.80)
SHARES = (0.25, 0.50, 1.0)
NODES, WEIGHTS = roots_legendre(96)
NOISE = -np.log(-np.log((NODES + 1.0) / 2.0)) - np.euler_gamma
MATCHES = p.ROOT / "stable-morning-matched-diagnostics-20261202-v2"


def _ordinal_mass(values):
    return np.column_stack((values[:, 0], np.diff(values, axis=1), 1 - values[:, 2]))


def _out_of_year(pins):
    """Use odds-free vintage forecasts to measure errors on previously unseen starts."""
    refined = baseline.serving.refined_release_path(baseline.ROOT)
    release = audit._sealed(refined, "release_sha", pins)
    report = audit._sealed(vintage.LONG / "report.json", "report_sha", pins)
    archive = vintage._probabilities(refined, release, report, pins)
    round_dir = vintage.core.PRIOR
    prior = audit._sealed(round_dir / "report.json", "report_sha", pins)
    chosen = prior["selected"]["winner_nll"]
    trial = {
        str(y): prior["historical_replays"][str(y)]["candidates"][chosen["id"]]
        for y in (2024, 2026)
    }
    trial["2025"] = chosen
    trial["2023"] = c.read(vintage.LONG / "model-refit/2023/result.json")
    pins[str(vintage.LONG / "model-refit/2023/result.json")] = report["outputs"][
        "model-refit/2023/result.json"
    ]
    chronology = {"flat": {}, "obstacle": {}}
    source = p.forecast.dirt.t.HISTORY
    cards = pd.read_parquet(source, columns=[*KEYS, "track_code"])
    table = []
    for year, frame in sorted(archive.items()):
        meta = trial[str(year)]
        chronology["flat"][str(year)] = _chronology(
            meta["training_last_day"], int(meta["calibration_year"]), frame
        )
        joined = frame.merge(cards, on=KEYS, how="left", validate="one_to_one")
        c.require(joined.track_code.isin((1, 2)).all(), "DISPERSION_FLAT_ROUTE")
        table.append(joined)

    live, _, evidence, dataset = hurdle._paths(pins)
    hurdle_rows, _ = hurdle.baseline._dataset_rows(hurdle.DATA, dataset)
    for year in FIT_YEARS_HURDLE:
        rows, predictions, proof = hurdle._historical(hurdle_rows, live, evidence, year)
        c.require(
            proof["train_last"] < proof["calibration_last"] < proof["eval_first"]
            and proof["eval_first"] == rows.race_date.min(),
            "DISPERSION_OBSTACLE_CHRONOLOGY",
        )
        chronology["obstacle"][str(year)] = {
            key: proof[key] for key in ("train_last", "calibration_last", "eval_first")
        }
        table.append(
            rows.assign(track_code=3, **dict(zip(HEADS, predictions.T, strict=True)))
        )
    return _residual_ledger(pd.concat(table, ignore_index=True)), chronology


def _chronology(train_end, calibration_year, rows):
    first = rows.race_date.min()
    c.require(
        int(train_end[:4]) < calibration_year < int(first[:4]),
        "DISPERSION_FLAT_CHRONOLOGY",
    )
    return {
        "train_last": train_end,
        "calibration_year": calibration_year,
        "eval_first": first,
        "eval_last": rows.race_date.max(),
    }


def _residual_ledger(frames):
    columns = [*KEYS, "track_code", "win", "top2", "top3", *HEADS]
    frame = frames[columns].copy()
    c.require(
        not frame.duplicated(KEYS).any()
        and not frame.duplicated(["horse_id", "race_date"]).any(),
        "DISPERSION_LEDGER_KEY",
    )
    rank_mass = _ordinal_mass(frame[HEADS].to_numpy(float))
    mean = rank_mass @ RANK_UTILITY
    risk = rank_mass @ (RANK_UTILITY**2) - mean**2
    observed = frame[["win", "top2", "top3"]].to_numpy(bool).sum(axis=1) / 3.0
    return (
        frame[[*KEYS, "track_code"]]
        .assign(error=observed - mean, risk=risk)
        .sort_values(["horse_id", "race_date"], kind="stable")
        .reset_index(drop=True)
    )


def _days(rows):
    return rows.race_date.to_numpy(dtype="datetime64[D]").astype("int64")


def _variance(panel, ledger, route, anchor_day=None):
    grouped = ledger.groupby("horse_id", sort=False).indices
    day, race_day = _days(ledger), _days(panel.rows)
    error, risk = ledger[["error", "risk"]].to_numpy(float).T
    track = ledger.track_code.to_numpy(int)
    count = np.zeros(len(panel.rows), dtype=int)
    result = np.zeros((len(panel.rows), len(HISTORY)))
    cutoff = np.datetime64(anchor_day, "D").astype("int64") if anchor_day else day.max()
    for i, (horse, date) in enumerate(zip(panel.rows.horse_id, race_day, strict=True)):
        index = grouped.get(horse)
        if index is None:
            continue
        first, last = np.searchsorted(
            day[index], (date - LOOKBACK, min(date - RESULT_LAG, cutoff) + 1)
        )
        prior = index[first:last]
        if len(prior) == 0:
            continue
        same = track[prior] == route
        count[i] = int(same.sum())
        age = date - day[prior]
        scores = error[prior]
        expected = risk[prior]
        for j, (half, cross, centered) in enumerate(HISTORY.values()):
            w = np.exp2(-age / half) * np.where(same, 1.0, cross)
            support = w.sum()
            if support <= 0:
                continue
            # Compare each horse's unexpected variability with its own predicted
            # ordinal variance. Shrink errors from sparse horses to the population.
            instant = np.dot(w, scores**2)
            expected_total = np.dot(w, expected)
            if centered:
                bias = np.dot(w, scores) / (support + 3.0)
                instant -= support * bias**2
            result[i, j] = np.clip(
                np.log((0.30 + max(0.0, instant)) / (0.30 + expected_total)), -1.0, 1.0
            )
    return result, count


def _kernel(panel, runner_scale):
    """Integrate independent location-scale utilities into the first three ranks."""
    result = np.empty_like(panel.p)
    for size, fields in panel.rows_by_size.items():
        for left in range(0, len(fields), 64):
            index = fields[left : left + 64]
            location = np.log(np.maximum(panel.p[index, 0], 1e-14))
            sigma = runner_scale[index]
            utility = (
                location[:, None, :, None]
                + NOISE[None, :, None, None] * sigma[:, None, :, None]
            )
            standardized = (utility - location[:, None, None, :]) / sigma[
                :, None, None, :
            ]
            cdf = np.exp(-np.exp(np.clip(-standardized - np.euler_gamma, -80.0, 80.0)))
            diagonal = np.arange(size)
            cdf[:, :, diagonal, diagonal] = 1.0
            first = np.ones(cdf.shape[:-1])
            second = np.zeros_like(first)
            third = np.zeros_like(first)
            for j in range(size):
                lower = cdf[..., j]
                higher = 1.0 - lower
                third = third * lower + second * higher
                second = second * lower + first * higher
                first *= lower
            averaged = [
                np.einsum("j,bji->bi", WEIGHTS / 2.0, value)
                for value in (first, second, third)
            ]
            result[index] = np.cumsum(np.stack(averaged, axis=-1), axis=-1)
    return result


def _normalize_scale(panel, raw):
    field_mean = np.add.reduceat(raw, panel.starts) / panel.sizes
    return raw / field_mean[panel.races]


def _log_mass(p):
    return np.log(np.maximum(_ordinal_mass(p), 1e-12))


def _projection(panel, raw_mass_delta):
    out = panel._balanced(raw_mass_delta)
    change = (
        np.maximum.reduceat(np.max(np.abs(raw_mass_delta), axis=1), panel.starts) != 0
    )
    out = np.where(change[panel.races, None], out, panel.p)
    panel.check(out)
    return out


def _vectors(panel, residual, selected, equal):
    anchor = _log_mass(equal)
    history_index = {name: index for index, name in enumerate(HISTORY)}
    kernels = {}
    for key, recipe in selected.items():
        family, scale = recipe["family"], recipe["amplitude"]
        group = family, scale
        if group not in kernels:
            sigma = _normalize_scale(
                panel, np.exp(scale * residual[:, history_index[family]])
            )
            hetero = _kernel(panel, sigma)
            kernels[group] = _log_mass(hetero) - anchor, hetero
        gain, hetero = kernels[group]
        yield key, _projection(panel, recipe["share"] * gain), hetero


def _status(panel, n):
    runners = n > 0
    return {
        "runners": len(n),
        "runners_same_surface_history": int(runners.sum()),
        "runners_three_same_surface": int(np.sum(n >= 3)),
        "races_with_at_least_two_supported_runners": int(
            np.sum(np.add.reduceat(runners.astype(int), panel.starts) >= 2)
        ),
    }


def _selection(dev, residual, rules, mask):
    equal = _kernel(dev, np.ones(len(dev.rows)))
    leaderboard = {
        key: scoring._score(dev, prediction, mask)
        for key, prediction, _ in _vectors(dev, residual, rules, equal)
    }
    picked = {
        min(
            (key for key, r in rules.items() if r["family"] == family),
            key=lambda key: (leaderboard[key]["worst_relative"], key),
        )
        for family in HISTORY
    }
    return {k: rules[k] for k in sorted(picked)}, leaderboard


def _diagnostic(panel, anchor, vectors, masks):
    equal = _projection(panel, _log_mass(anchor) - _log_mass(panel.p))
    variants = {"equal_direct": equal}
    diagnostics = {}
    for name, main, hetero in vectors:
        variants[name] = main
        direct = _projection(panel, _log_mass(hetero) - _log_mass(panel.p))
        comparator = baseline._panel(panel.rows, equal)
        diagnostics[name] = {
            scope: scoring._score(comparator, direct, mask, detail=True)
            for scope, mask in masks.items()
        }
    readings = {
        scope: {
            key: scoring._score(panel, values, mask, detail=True)
            for key, values in variants.items()
        }
        for scope, mask in masks.items()
    }
    return readings, diagnostics, variants


def _flags(period, panel, surface, extra, matching):
    scope = {period: np.ones(len(panel.sizes), dtype=bool)}
    if period == "morning" and extra is not None:
        scope["morning_original"] = ~extra
        scope["morning_additional"] = extra
    if period != "morning":
        matches = matching.loc[
            matching.surface.eq(surface)
            & matching.historical_date.str.startswith(period)
        ]
        mask = panel.rows.race_id.iloc[panel.starts].isin(matches.historical_race_id)
        if len(matches):
            c.require(
                int(mask.sum()) == matches.historical_race_id.nunique(),
                "DISPERSION_MATCH",
            )
            scope[f"{period}_matched"] = mask.to_numpy(bool)
    return scope


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {
        str(Path(f)): c.file_sha(Path(f))
        for f in (
            __file__,
            hurdle.__file__,
            vintage.__file__,
            baseline.__file__,
            scoring.__file__,
        )
    }
    flat, obstacle, panels = baseline._baselines(pins)
    extra, receipts = {}, {}
    for surface in ("turf", "dirt"):
        panel, _, extra[surface], receipts[surface] = morning.load(surface, pins)
        panels[surface]["morning"] = panel
    hurdle_manifest = audit._sealed(hurdle.DATA / "manifest.json", "manifest_sha", pins)
    receipts["obstacle"] = hurdle_manifest["morning_form"]
    pool, chronology = _out_of_year(pins)
    matched = audit._sealed(MATCHES / "report.json", "report_sha", pins)
    table = audit._table(
        MATCHES / "matched-fields.parquet", matched["match_pairs_sha"], pins
    )
    matching = table.loc[table.stage.eq("input_coverage")]
    rules = {
        c.digest(spec): spec
        for spec in (
            dict(family=family, amplitude=amp, share=share)
            for family in HISTORY
            for amp in AMPLITUDES
            for share in SHARES
        )
    }
    registration = c.seal(
        {
            "flat_release_sha": flat["release_sha"],
            "obstacle_release_sha": obstacle["release_sha"],
            "source_sha": pins,
            "recipes": rules,
            "history_definition": HISTORY,
            "lag_days": RESULT_LAG,
            "history_lookback_days": LOOKBACK,
            "morning_residual_ledger_end": HISTORICAL_TAIL,
            "historical_forecast_fit_chronology": chronology,
            "morning_input_receipts": receipts,
            "selection": "One setting per family per surface on H2 2024 only; no tuning on 2025, 2026, or morning.",
            "same_day_odds_used": False,
            "method": "Center Gumbel noise at zero and scale per runner with average field scale one; keep incumbent log-win location fixed. Transfer only log ordinal-mass ratios vs equal-scale kernel back to incumbent and restore rank marginals.",
            "limits": "Historical predictor cards replay reconstructed versions, not archived pre-race snapshots. Year-vintage model coefficients and calibrations precede scored races; baseline recipe selection is retrospective. Saved morning residual input is capped at the separately archived formal history date.",
        },
        "registration_sha",
    )
    store.write_json("registration.json", registration)
    reports = {}
    for surface, route in SURFACES.items():
        panel = panels[surface]["2024"]
        dev_signal, counts = _variance(panel, pool, route)
        picked, leaderboard = _selection(panel, dev_signal, rules, panel.days >= SPLIT)
        selection = c.seal(
            {
                "registration_sha": registration["registration_sha"],
                "fixed": picked,
                "delayed_observations": _status(panel, counts),
                "development": leaderboard,
            },
            "selection_sha",
        )
        store.write_json(f"{surface}-selection.json", selection)
        print(surface, f"{len(rules)} settings, {len(picked)} fixed", flush=True)
        coverage, scores, direct = {}, {}, {}
        for span in ("2025", "2026", "morning"):
            panel = panels[surface][span]
            limit = HISTORICAL_TAIL if span == "morning" else None
            residual, prior = _variance(panel, pool, route, limit)
            coverage[span] = _status(panel, prior)
            equal = _kernel(panel, np.ones(len(panel.rows)))
            np.testing.assert_allclose(equal[:, 0], panel.p[:, 0], rtol=0, atol=2e-4)
            masks = _flags(span, panel, surface, extra.get(surface), matching)
            gates, comparisons, vectors = _diagnostic(
                panel, equal, _vectors(panel, residual, picked, equal), masks
            )
            scores.update(gates)
            direct[span] = comparisons
            if span == "morning":
                changed = baseline._panel(
                    panel.rows.assign(win_odds=987.0, place_low=1.02, place_high=590.0),
                    panel.p,
                )
                poisoned_pool = pool.assign(
                    win_odds=988.0, place_low=1.01, place_high=392.0
                )
                changed_residual, changed_prior = _variance(
                    changed, poisoned_pool, route, limit
                )
                np.testing.assert_array_equal(changed_residual, residual)
                np.testing.assert_array_equal(changed_prior, prior)
                for key, val, _ in _vectors(changed, changed_residual, picked, equal):
                    np.testing.assert_array_equal(val, vectors[key])
                labels = panel.rows[[*KEYS, *p.forecast.LABELS]]
                vectors["incumbent"] = panel.p
                evidence = labels.assign(same_surface_observations=prior)
                for key, val in vectors.items():
                    for j, head in enumerate(HEADS):
                        evidence[f"{key}_{head}"] = val[:, j]
                path = store.write_parquet(
                    f"{surface}-morning-vectors.parquet", evidence
                )
        passed = [
            key
            for key in picked
            if all(max(group[key]["delta"].values()) < 0 for group in scores.values())
        ]
        reports[surface] = {
            "screened": len(rules),
            "fixed": picked,
            "coverage": coverage,
            "selection_sha": selection["selection_sha"],
            "scores_against_incumbent": scores,
            "direct_against_equal_dispersion": direct,
            "passes_all_three_all_cohorts": passed,
            "morning_vectors_sha": c.file_sha(path),
        }
        print(surface, "passing", len(passed), flush=True)
    return store.write_json(
        "report.json",
        c.seal(
            {
                "flat_release_sha": flat["release_sha"],
                "obstacle_release_sha": obstacle["release_sha"],
                "registration_sha": registration["registration_sha"],
                "same_day_odds_used": False,
                "quote_mutation_invariant": True,
                "production_changed": False,
                "results": reports,
            },
            "report_sha",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
