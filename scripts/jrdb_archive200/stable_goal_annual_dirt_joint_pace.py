"""Test a single pace-similarity parameter on the v19 joint podium law."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from . import stable_goal_annual_dirt_connection_peer_2023 as witness
from . import stable_v15_running_style_graph as style

prior, protocol = witness.prior, witness.protocol
c, flat, peer, fitting = witness.c, witness.flat, witness.peer, witness.fitting
KEYS, LABELS, HEADS = witness.KEYS, witness.LABELS, witness.HEADS
CURRENT, CANDIDATE = "v19_annual", "joint_pace_25"
SHARE, BOUNDS, RIDGE = 0.25, (-0.5, 0.5), 0.01
FOLDS = ("2023-01-01", "2023-07-01")
OUT = witness.OUT.with_name("stable-goal-annual-dirt-joint-pace-20261205-v1")


@dataclass(frozen=True)
class Race:
    rows: slice
    triple: np.ndarray
    probability: np.ndarray
    interaction: np.ndarray


@lru_cache(maxsize=16)
def _podium(size):
    ident = np.arange(size)
    first, second, third = np.asarray(list(permutations(range(size), 3))).T
    exclude = ident[None, :] != ident[:, None]
    third_risk = exclude[:, None, :] & exclude[None, :, :]
    return np.stack((first, second, third)), exclude, third_risk


def _joint(score, temperature):
    ordered, eligible, remaining = _podium(len(score))
    first, second, third = ordered
    logits = score[:, None] / np.asarray(temperature)[None, :]
    weights = np.exp(logits - logits.max(axis=0, keepdims=True))
    first_weight, second_weight, third_weight = weights.T
    second_denominator = eligible @ second_weight
    third_denominator = np.sum(remaining * third_weight[None, None, :], axis=2)
    probability = (
        first_weight[first] / first_weight.sum()
        * second_weight[second] / second_denominator[first]
        * third_weight[third] / third_denominator[first, second]
    )
    np.testing.assert_allclose(probability.sum(), 1.0, atol=1e-14, rtol=0)
    return probability


def _marginals(triple, probability, size):
    masses = np.column_stack([np.bincount(slot, weights=probability, minlength=size) for slot in triple])
    return np.clip(np.cumsum(masses, axis=1), 0, 1)


def _signal(values, support, order):
    valid = (support > 0)[:, None]
    similarity = np.where(valid & valid.T, 1 - 2 * np.abs(values[:, None] - values[None, :]), 0)
    first, second, third = order
    return (similarity[first, second] + similarity[first, third] + similarity[second, third]) / 3


def _tilt(race, theta):
    probability = race.probability * np.exp(theta * race.interaction)
    return _marginals(race.triple, probability / probability.sum(), race.rows.stop - race.rows.start)


def _forecast(races, baseline, theta):
    # The equality of the independent joint enumeration is checked separately.
    # Preserve the installed numerical evaluator at the zero parameter and
    # whenever a complete field has no nonconstant supported interaction.
    result = baseline.copy()
    if theta == 0:
        return result
    for race in races:
        if np.ptp(race.interaction) > 0:
            result[race.rows] = (1 - SHARE) * baseline[race.rows] + SHARE * _tilt(race, theta)
    return result


def _availability_proof(cards, facts):
    witness_days = cards.groupby(cards.race_date.str[:4]).race_date.agg(["min", "max"])
    dates = sorted(set(witness_days.to_numpy().reshape(-1)))
    for stamp in dates:
        target = cards.loc[cards.race_date.eq(stamp)].reset_index(drop=True)
        ceiling = (date.fromisoformat(stamp) - timedelta(days=style.LAG)).isoformat()
        truncated = facts.loc[facts.race_date.le(ceiling)].reset_index(drop=True)
        for full, permitted in zip(style._traits(target, facts), style._traits(target, truncated), strict=True):
            np.testing.assert_array_equal(full, permitted)
    return dates


def _load_models(directory, files, pins):
    result = {}
    for component in peer.parent.adopted.COMPONENTS:
        chosen = {
            Path(name).name: flat._checked_file(directory / name, sha, pins)
            for name, sha in files.items() if Path(name).parent.name == component
        }
        booster = lgb.Booster(model_file=str(chosen["stage-1.txt"]))
        spec = c.read(chosen["model-inputs.json"])
        columns = spec["numeric"] + spec["categorical"]
        c.require(
            booster.num_trees() == 82
            and booster.feature_name() == columns
            and set(peer.FEATURES) <= set(columns)
            and set(prior.connection.CONNECTIONS).isdisjoint(columns)
            and set(peer.parent.ODDS_PROBES).isdisjoint(columns)
            and set(LABELS).isdisjoint(columns),
            "DIRT_JOINT_PACE_FROZEN_V19_COMPONENT",
        )
        result[component] = booster, spec
    return result


def _sources(store):
    read, table = flat.production._doc, flat.production._table
    pins = {str(Path(module.__file__).resolve()): c.file_sha(module.__file__) for module in (
        witness, prior, style, protocol, protocol.correction, protocol.correction_source, peer,
    )}
    pins[str(Path(__file__).resolve())] = c.file_sha(__file__)
    forecast_inputs = read(fitting.OUT / "inputs.json", "inputs_sha", pins)
    name = "training_full.parquet"
    all_inputs = table(fitting.OUT / name, forecast_inputs["files"][name], pins)
    with patch.object(peer, "HOLDOUT_YEARS", (2022, 2023)):
        cards, coverage = peer._holdout_rosters(all_inputs, pins)
    raw, models, cutoffs = {}, {}, {}
    reports = {}
    for year, source in (("2022", prior.OUT), ("2023", witness.OUT)):
        plan = read(source / "registration.json", "registration_sha", pins)
        report = read(source / "report.json", "report_sha", pins)
        c.require(
            plan["registration_sha"] == report["registration_sha"]
            and plan["saved_morning_used"] is False and report["saved_morning_used"] is False,
            "DIRT_JOINT_PACE_BASELINE_SOURCE",
        )
        files = report["tapes"] if year == "2022" else report["files"]
        raw[year] = table(source / "raw.parquet", files["raw.parquet"], pins)
        reports[year] = report["report_sha"]
        pd.testing.assert_frame_equal(
            cards.loc[cards.race_date.str.startswith(year), [*KEYS, *LABELS]].reset_index(drop=True),
            raw[year][[*KEYS, *LABELS]], check_dtype=False, check_exact=True,
        )
        phases = plan["halfyear_folds"] if year == "2022" else plan["chronological_folds"]
        for phase in phases:
            anchor = phase["anchor"]
            if year == "2022":
                detail = report["halfyear_refits"][anchor]
                learn, calibration = detail["trained_through"], detail["calibrated_through"]
            else:
                detail = read(source / "fits" / anchor / "receipt.json", "fit_sha", pins)
                c.require(detail["fit_sha"] == report["fit_receipts"][anchor], "DIRT_JOINT_PACE_VINTAGE_RECEIPT")
                learn, calibration = detail["training_last"], detail["calibration_last"]
            c.require(learn < calibration <= phase["results_through"] < anchor, "DIRT_JOINT_PACE_MODEL_OUT_OF_TIME")
            models[anchor] = _load_models(source, detail["files"][witness.CANDIDATE], pins)
            cutoffs[anchor] = {**phase, "trained_through": learn, "calibrated_through": calibration}
    original = root_form = flat.refinement.RELEASE / "form.parquet"
    release = read(original.with_name("manifest.json"), "release_sha", pins)
    path = flat._checked_file(root_form, release["files"][original.name], pins)
    history = pd.read_parquet(
        path, columns=[*KEYS, *style.RAW],
        filters=[("race_date", ">=", "2020-11-01"), ("race_date", "<=", "2023-12-21")],
    )
    graph, graph_plan, signed, weights = protocol._graph_sources(pins)
    replay_report = read(witness.OUT / "report.json", "report_sha", pins)
    replay = table(witness.OUT / "corrected.parquet", replay_report["files"]["corrected.parquet"], pins)
    registration = c.seal(
        {
            "fixed_rule": "Globally tilt all ordered podium triples by their mean pairwise early-position similarity under the two exact, dated, 50:50 v19 trees.",
            "pace": "Signed formal JRDB history seven days before each race. Existing running-style same-surface, distance-weighted first-known-corner trait; use the single early-position coordinate. Neutral pairs if either runner has no support.",
            "fit": "One bounded ridge-regularized scalar using equally baseline-scaled winner NLL, top-two Brier, and certified HJC paid-place Brier. Use only genuine OOF 2022 v19 readouts known by the respective 2023 anchor cutoff, including no 2023 results in either scalar fit.",
            "theta_bounds": list(BOUNDS), "ridge": RIDGE, "candidate_probability_share": SHARE,
            "years": {"learning": 2022, "candidate_specific_holdout": 2023},
            "holdout_scope": "Complete official comparison roster from signed archive; previous campaigns used 2023 for other candidates, not for this parameter.",
            "race_coverage": coverage, "folds": cutoffs, "signed_v19_witnesses": reports,
            "signed_correction_report_sha": graph["report_sha"],
            "formal_history_release_sha": release["release_sha"],
            "same_day_market_input": False, "saved_morning_used": False, "sources": dict(pins),
        }, "registration_sha",
    )
    store.write_json("registration.json", registration)
    return registration, cards, raw, models, cutoffs, history, signed, graph_plan, weights, replay, pins


def _prepare(cards, facts, models, cutoffs, raw):
    projected = peer._project_verified(cards)
    results, numerical, support_by_year = {}, {}, {}
    for anchor, model in models.items():
        rules = cutoffs[anchor]
        rows = fitting._rows_for_fold(projected, rules)
        base = peer.parent.adopted._predict_blend(rows, model, 2)
        expect_cols = [f"{witness.CANDIDATE}_{head}" for head in HEADS]
        expected = flat._join(rows[KEYS], raw[anchor[:4]], expect_cols)[expect_cols].to_numpy(float)
        np.testing.assert_array_equal(base[HEADS].to_numpy(float), expected)
        poisoned = rows.assign(**peer.parent.ODDS_PROBES)
        np.testing.assert_array_equal(peer.parent.adopted._predict_blend(poisoned, model, 2)[HEADS].to_numpy(float), expected)
        layout = rows[[*KEYS, *LABELS]].assign(**dict(zip(HEADS, expected.T, strict=True)))
        cohort = peer.parent.scoring.Cohort(layout)
        traits, _ = style._traits(rows, facts)
        v19 = peer.parent.adopted.WEIGHTS
        utility = {
            name: (
                booster.predict(flat.design_matrix(rows, spec), raw_score=True, num_threads=1)
                + flat.refinement._offset(rows), spec["temperatures"],
            )
            for name, (booster, spec) in model.items()
        }
        races, differences = [], []
        for start, length in zip(cohort.starts, cohort.sizes, strict=True):
            extent = slice(start, start + length)
            triple = _podium(length)[0]
            probability = sum(v19[name] * _joint(score[extent], temps) for name, (score, temps) in utility.items())
            interaction = _signal(traits[extent, 0], traits[extent, 8], triple)
            raw_marginals = _marginals(triple, probability, length)
            np.testing.assert_allclose(raw_marginals, expected[extent], atol=1e-12, rtol=0)
            differences.append(float(np.max(np.abs(raw_marginals - expected[extent]))))
            races.append(Race(extent, triple, probability, interaction))
        np.testing.assert_array_equal(_forecast(races, expected, 0.0), expected)
        numerical[anchor] = max(differences)
        support_by_year[anchor] = {
            "races": len(races), "supported_nonconstant": sum(bool(np.ptp(race.interaction) > 0) for race in races),
            "runners_with_style": int((traits[:, 8] > 0).sum()), "runners": len(rows),
        }
        results[anchor] = (cohort, races)
    return results, numerical, support_by_year


def _fit(archive, cutoff):
    selections = [cohort.days <= cutoff for cohort, _ in archive]
    base_counts = [cohort.measure(cohort.p) for cohort, _ in archive]
    magnitude = sum(scores[mask].sum(axis=0) for (scores, _), mask in zip(base_counts, selections, strict=True))
    c.require((magnitude > 0).all(), "DIRT_JOINT_PACE_THETA_LEARNING_SCOPE")

    def objective(theta):
        scores = []
        for (cohort, races), mask in zip(archive, selections, strict=True):
            # Only learning rows permitted before this anchor can contribute.
            supported = [race for race, keep in zip(races, mask, strict=True) if keep]
            forecast = _forecast(supported, cohort.p, theta)
            losses, _ = cohort.measure(forecast)
            scores.append(losses[mask].sum(axis=0))
        return float(np.mean(sum(scores) / magnitude) + RIDGE * theta * theta)

    result = minimize_scalar(objective, method="bounded", bounds=BOUNDS, options={"xatol": 1e-8})
    c.require(result.success and result.fun <= objective(0) + 1e-12, "DIRT_JOINT_PACE_THETA_FIT")
    return float(result.x), {
        "races": sum(int(mask.sum()) for mask in selections),
        "last_day": max(str(cohort.days[mask].max()) for (cohort, _), mask in zip(archive, selections, strict=True) if mask.any()),
        "objective_at_zero": objective(0), "objective_after_fit": float(result.fun),
        "objective_calls": int(result.nfev),
    }


@threadpool_limits.wrap(limits=1)
def run(output, *, register_only=False):
    store = ArtifactStore(output.resolve())
    plan, cards, raw, models, cutoffs, history, signed, graph_plan, weights, replay, pins = _sources(store)
    if register_only:
        return store.root / "registration.json"
    facts = style._facts(history)
    cutoff_proof = _availability_proof(cards, facts)
    data, numerical, coverage = _prepare(cards, facts, models, cutoffs, raw)
    archive = [value for anchor, value in data.items() if anchor.startswith("2022")]
    parts, theta_receipts = [], {}
    for anchor in FOLDS:
        cutoff = min("2022-12-31", cutoffs[anchor]["results_through"])
        theta, receipt = _fit(archive, cutoff)
        cohort, races = data[anchor]
        c.require(receipt["last_day"] <= cutoff < str(cohort.days.min()), "DIRT_JOINT_PACE_THETA_CUTOFF")
        result = cohort.rows[[*KEYS, *LABELS]].copy()
        for name, prediction in ((CURRENT, cohort.p), (CANDIDATE, _forecast(races, cohort.p, theta))):
            protocol.correction._append(result, name, prediction)
        parts.append(result)
        theta_receipts[anchor] = {"theta": theta, "fit_cutoff": cutoff, **receipt}
        print(anchor, theta_receipts[anchor], flush=True)
    joined = flat._order(pd.concat(parts, ignore_index=True))
    pd.testing.assert_frame_equal(joined[[*KEYS, *LABELS]], signed[[*KEYS, *LABELS]], check_dtype=False, check_exact=True)
    state = (None, None, None, None, None, signed, graph_plan, weights)
    payload = joined.assign(**{f"{protocol.CURRENT}_{head}": signed[f"raw_{protocol.correction.CANDIDATE}_{head}"].to_numpy(float) for head in HEADS})
    with patch.object(protocol, "ARMS", (protocol.CURRENT, CURRENT, CANDIDATE)):
        corrected, parity = protocol._correct(payload, state, pins)
    c.require(not any(parity.values()), "DIRT_JOINT_PACE_CORRECTION_STOCK_WITNESS")
    incumbent = [f"{CURRENT}_{head}" for head in HEADS]
    previous = [f"{witness.CANDIDATE}_{head}" for head in HEADS]
    np.testing.assert_array_equal(corrected[incumbent].to_numpy(), replay[previous].to_numpy())
    scores = {
        name: {
            "full_2023": fitting.measure(frame, reference=CURRENT, arms=(CURRENT, CANDIDATE)),
            **{anchor: fitting.measure(fitting._rows_for_fold(frame, cutoffs[anchor]), reference=CURRENT, arms=(CURRENT, CANDIDATE)) for anchor in FOLDS},
        }
        for name, frame in (("raw", joined), ("corrected", corrected))
    }
    files = {
        name: c.file_sha(store.write_parquet(name, data))
        for name, data in (("raw.parquet", joined), ("corrected.parquet", corrected))
    }
    return store.write_json("report.json", c.seal({
        "registration_sha": plan["registration_sha"], "theta_fits": theta_receipts,
        "scores": scores, "feature_coverage": coverage, "d_minus_7_history_removal_checks": cutoff_proof,
        "zero_tilt_enumeration_max_absolute_difference": numerical,
        "theta_zero_is_bitwise_v19": True, "corrected_v19_is_bitwise": True,
        "stock_correction_a_a_bitwise": not any(parity.values()),
        "same_day_odds_input_mutation_bitwise": True, "saved_morning_used": False,
        "production_changed": False, "new_tree_fits": 0, "files": files,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    print(run(args.output, register_only=args.register_only), flush=True)
