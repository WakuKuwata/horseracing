"""Chronological ensembles fitted to the race-balanced finishing probabilities."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from scipy.optimize import minimize

from . import stable_v7_probability_reliability as prev
from . import stable_v7_dirt_transfer_replay as dirt

probe, residual, common, roi = prev.probe, prev.residual, prev.common, prev.roi
ROOT, KEYS, HEADS = probe.ROOT, probe.KEYS, probe.HEADS
VINTAGE = ROOT / "stable-v7-reliability-2022-20261202-v1"
PREVIOUS = ROOT / "stable-v7-probability-reliability-20261202-v1"
DIRT_ORIGINAL = ROOT / "stable-v7-dirt-transfer-search-20261202-v1"
DIRT_VINTAGE = ROOT / "stable-v7-dirt-transfer-replay-20261202-v2"
BLOCKS = ("context", "context_and_form")
LOSSES = ("exclusive", "ordinal_log", "ordinal_brier")
PENALTIES = (0.06, 0.24)
POOLS = {
    "latest": (1.0,),
    "two_equal": (0.5, 0.5),
    "two_recent": (0.25, 0.75),
    "three_equal": (1.0, 1.0, 1.0),
    "three_recent": (0.25, 0.5, 1.0),
}
SHARES = (0.20, 0.45, 0.75)
ANCHORS = ("v7", "foundation")
METRICS = probe.METRICS


def _interaction(panel, horse_term, race_term):
    """Keep race-level magnitude after normalizing horse-level contrasts."""
    centered = horse_term - (np.add.reduceat(horse_term, panel.starts) / panel.sizes)[panel.races]
    return centered * race_term[panel.races]


def _design(panel, raw):
    fields, _ = prev._features(panel, raw)
    matched = panel.rows[KEYS].merge(raw, on=KEYS, how="left", validate="one_to_one")
    n = panel.sizes
    tone = fields["race_shape"]
    cross = fields["probability_disagreement"]
    model = np.column_stack([tone[:, :4], cross[:, :3]])
    win = panel.p[:, 0]
    entropy = -np.add.reduceat(win * np.log(np.maximum(win, 1e-10)), panel.starts) / np.log(n)
    distance = matched.distance.to_numpy(dtype=float, na_value=np.nan)[panel.starts]
    race = np.column_stack([(n - 13) / 5, (entropy - 0.82) * 5,
                            np.nan_to_num((distance - 1650) / 600).clip(-1.5, 1.5)])
    context = np.column_stack([
        model, *(_interaction(panel, model[:, i], scale) for i in (0, 1, 2, 4) for scale in race.T),
    ])
    history = np.column_stack([fields["form_support"][:, :5], fields["ability_agreement"][:, :2]])
    surface_runs = matched.form_surface_starts.to_numpy(dtype=float, na_value=np.nan)
    available = np.isfinite(surface_runs)
    coverage = np.add.reduceat(available, panel.starts) / n
    form = np.column_stack([
        context, history, *(_interaction(panel, history[:, i], coverage - 0.6) for i in (0, 1, 5)),
        *(_interaction(panel, history[:, i], race[:, 2]) for i in (0, 1, 2)),
    ])
    return {"context": context, "context_and_form": form}


class Transport:
    """Differentiable runner and race mass constraints for four finishing categories."""

    def __init__(self, panel):
        self.panel = panel
        self.reference = np.log(np.maximum(panel.mass, 1e-15))

    def project(self, shifts):
        logits = self.reference + shifts
        out = np.zeros_like(logits)
        for size, keys in self.panel.rows_by_size.items():
            columns = 3 if size == 3 else 4
            target = np.array([1, 1, 1, size - 3], dtype=float)[:columns]
            raw = logits[keys, :columns]
            offsets = np.zeros((len(keys), columns))
            free = columns - 1
            eye = np.eye(free)[None, :, :]
            for iteration in range(160):
                moved = raw + offsets[:, None, :]
                mass = np.exp(moved - moved.max(axis=2, keepdims=True))
                mass /= mass.sum(axis=2, keepdims=True)
                sums = mass.sum(axis=1)
                error = sums - target
                if np.max(np.abs(error)) < 3e-12:
                    break
                if iteration < 4:
                    step = np.log(target / sums)
                    offsets += step - step[:, -1, None]
                else:
                    partial = mass[:, :, :free]
                    hessian = eye * (sums[:, :free, None] + 1e-12) - np.einsum("rni,rnj->rij", partial, partial)
                    move = np.linalg.solve(hessian, error[:, :free, None])[..., 0]
                    offsets[:, :free] -= move / np.maximum(1.0, np.max(np.abs(move), axis=1, keepdims=True) / 1.5)
            common.require(np.max(np.abs(error)) < 1e-9, "V7_ORDINAL_TRANSPORT_DID_NOT_CONVERGE")
            out[keys, :columns] = mass
        return out

    def backprop(self, mass, derivative):
        centered = mass * (derivative - (mass * derivative).sum(axis=1, keepdims=True))
        result = centered.copy()
        # Solve the constraint derivative in each field. The last category fixes the gauge.
        for size, keys in self.panel.rows_by_size.items():
            free = 2 if size == 3 else 3
            partial = mass[keys, :free]
            gram = np.einsum("rni,rnj->rij", partial, partial)
            hessian = np.eye(free)[None, :, :] - gram
            column_gradient = centered[keys, :free].sum(axis=1)
            dual = np.linalg.solve(hessian, column_gradient[..., None])[..., 0]
            full = np.zeros((len(keys), 1, 4))
            full[:, 0, :free] = dual
            shape = mass[keys]
            result[keys] -= shape * (full - (shape * full).sum(axis=2, keepdims=True))
        return result


def _proper_loss(mode, observed, mass, weight):
    if mode == "exclusive":
        safe = np.maximum(mass, 1e-15)
        derivative = np.where(mass > 1e-15, -observed / safe, 0.0)
        return -float((observed * np.log(safe) * weight[:, None]).sum()), derivative * weight[:, None]
    y = np.cumsum(observed, axis=1)[:, :3]
    p = np.cumsum(mass, axis=1)[:, :3]
    if mode == "ordinal_log":
        safe = np.clip(p, 1e-9, 1 - 1e-9)
        terms = -(y * np.log(safe) + (1 - y) * np.log1p(-safe))
        partial = (safe - y) / (safe * (1 - safe))
        partial[(p <= 1e-9) | (p >= 1 - 1e-9)] = 0.0
    else:
        safe = np.maximum(p[:, 0], 1e-15)
        terms = np.column_stack([-y[:, 0] * np.log(safe), np.square(p[:, 1:] - y[:, 1:]) * 4])
        first = np.where(p[:, 0] > 1e-15, -y[:, 0] / safe, 0.0)
        partial = np.column_stack([first, 8 * (p[:, 1:] - y[:, 1:])])
    gradient = np.zeros_like(mass)
    gradient[:, :3] = np.cumsum(partial[:, ::-1], axis=1)[:, ::-1] * weight[:, None]
    return float((terms * weight[:, None]).sum()), gradient


def _fit(panel, features, mode, penalty):
    opt = Transport(panel)
    # Each race has the same training weight. The held-out production metrics retain their exact definitions.
    weights = 1.0 / (panel.sizes[panel.races] * len(panel.sizes))

    def cost(flat):
        coef = flat.reshape(-1, 4)
        rank_mass = opt.project(features @ coef)
        loss, grad = _proper_loss(mode, panel.outcomes, rank_mass, weights)
        gradient = features.T @ opt.backprop(rank_mass, grad) + penalty * coef
        return loss + 0.5 * penalty * (flat @ flat), gradient.ravel()

    fit = minimize(cost, np.zeros(features.shape[1] * 4), jac=True, method="L-BFGS-B")
    common.require(fit.success and np.isfinite(fit.x).all(), "V7_ORDINAL_FIT_FAILED")
    return fit.x.reshape(-1, 4)


def _grid():
    rows = [
        dict(block=block, objective=loss, penalty=penalty, pool=pool, share=share, anchor=anchor)
        for block, loss, penalty, pool, share, anchor in product(BLOCKS, LOSSES, PENALTIES, POOLS, SHARES, ANCHORS)
    ]
    return [{**r, "id": common.digest(r), "family": r["block"] + "/" + r["objective"]} for r in rows]


def _predict(panel, features, annual, previous, cases, *, peer=None):
    controls = {"v7": panel, "foundation": prev._anchor(panel, previous)}
    pools, singles, result = {}, {}, []
    comparator = None
    if peer is not None:
        comparator = probe.accuracy._events(panel.rows, peer, panel.labels)
        prior = probe.accuracy._summarize(comparator)
    for case in cases:
        fit_key = case["block"], case["objective"], case["penalty"]
        key = fit_key, case["pool"], case["anchor"]
        anchor = controls[case["anchor"]]
        recency = POOLS[case["pool"]]
        years = list(annual)[-len(recency):]
        if key not in pools:
            matrix = features[case["block"]]
            forecasts = []
            for year in years:
                annual_key = fit_key, case["anchor"], year
                if annual_key not in singles:
                    singles[annual_key] = anchor._balanced(matrix @ annual[year][fit_key])
                forecasts.append(singles[annual_key])
            pools[key] = np.average(forecasts, axis=0, weights=recency[-len(years):])
        values = anchor.p + case["share"] * (pools[key] - anchor.p)
        panel.check(values)
        row = probe._score_values(panel, case, values, detail=peer is not None)
        row["coefficient_years"] = years
        if comparator is not None:
            events = probe.accuracy._events(panel.rows, values, panel.labels)
            row["delta_vs_previous_lead"] = {m: row["metrics"][m] - prior[m] for m in METRICS}
            bounds = probe.accuracy._day_bounds(events, comparator, panel.days)
            row["day95_vs_previous_lead"] = {m: bounds[m] for m in METRICS}
        result.append(row)
    return result


def _strong_anchors(panels, raw, selected_base, study, vintage):
    reliability = roi._sealed(PREVIOUS / "report.json", "report_sha")
    selection = roi._sealed(roi._pinned(PREVIOUS, reliability, "selection.json"), "selection_sha")
    turf = next(r for r in selection["rules"]["turf"] if r["family"] == "combined")
    fit_key = turf["family"], turf["focus"], turf["penalty"]
    book = json.loads(roi._pinned(PREVIOUS, reliability, "turf/coefficients.json").read_bytes())
    fixed = np.asarray(next(r["coefficients"] for r in book if (r["family"], r["focus"], r["penalty"]) == fit_key))
    historical = panels["turf", "2021"]
    design, weight = prev._features(historical, raw[0])
    vintage_coef = prev._fit(historical, design[fit_key[0]], weight[fit_key[1]], fit_key[2])
    best = {}
    for period in ("2022", "2026", "morning"):
        part = panels["turf", period]
        matrix = prev._features(part, raw[period == "morning"])[0][fit_key[0]]
        foundation = prev._anchor(part, selected_base["turf", period])
        coef = vintage_coef if period == "2022" else fixed
        probability = foundation.p + turf["share"] * (foundation._balanced(matrix @ coef) - foundation.p)
        truth = (
            vintage["results"]["turf"]["finalists"] if period == "2022"
            else reliability["surfaces"]["turf"]["periods"][period]["finalists"]
        )
        verified = next(r for r in truth if r["id"] == turf["id"])
        common.require(
            probe._score_values(part, turf, probability)["prediction_sha"] == verified["prediction_sha"],
            "V7_ORDINAL_TURF_ANCHOR_DIFFERS",
        )
        best["turf", period] = probability
    transfer = roi._sealed(DIRT_ORIGINAL / "report.json", "report_sha")
    early = roi._sealed(DIRT_VINTAGE / "report.json", "report_sha")
    for period in ("2022", "2026", "morning"):
        artifact = (
            roi._pinned(DIRT_VINTAGE, {"outputs": {"predictions.parquet": early["forecasts_sha"]}}, "predictions.parquet")
            if period == "2022" else roi._pinned(DIRT_ORIGINAL, transfer, f"{period}/predictions.parquet")
        )
        col = [f"{dirt.RULE}_{p}" for p in HEADS]
        raw_dirt = pd.read_parquet(artifact, columns=KEYS + col)
        part = panels["dirt", period]
        joined = part.rows[KEYS].merge(raw_dirt, on=KEYS, how="left", validate="one_to_one")
        common.require(len(joined) == len(raw_dirt), "V7_ORDINAL_DIRT_ANCHOR_ROSTER")
        values = joined[col].to_numpy()
        part.check(values)
        best["dirt", period] = values
    return best, {
        "foundation_report_sha": study["report_sha"], "turf_first_candidate_sha": reliability["report_sha"],
        "dirt_candidate_sha": transfer["report_sha"], "dir_vintage_candidate_sha": early["report_sha"],
    }


def run(output):
    store = ArtifactStore(output.resolve())
    raw, pins, source = prev._source()
    prior_rules, original_slopes, foundation = prev.previous._frozen_rules()
    base_features, _ = residual._feature_inputs()
    panels = dict(probe._prepared())
    early, sources, old_feature_sha = prev.older._older_panels()
    panels.update(early)
    vintage = roi._sealed(VINTAGE / "report.json", "report_sha")
    for surface in probe.SURFACES:
        frame = pd.read_parquet(roi._pinned(VINTAGE, vintage, f"{surface}/forecasts.parquet"))
        panels[surface, "2022"] = probe.Panel(frame)
    earliest = min(panels[s, "2026"].rows.race_date.min() for s in probe.SURFACES)
    final_training_day = (date.fromisoformat(earliest) - timedelta(days=8)).isoformat()
    grid = _grid()
    protocol = common.seal({
        "forecasts_sha": source["report_sha"], "vintage_2022_sha": vintage["report_sha"],
        "early_forecasts": sources, "early_features_sha": old_feature_sha, "source_pins": pins,
        "fit": "Independent yearly offsets fitted through race-balanced projection. Compare exclusive, cumulative log loss and winner NLL with cumulative Brier. No market data in inputs or objectives.",
        "final_training_cutoff_inclusive": final_training_day,
        "pool": POOLS, "selection": "Top three unique predictions per block/loss in 2024, then one per block/loss selected on 2025. Rolling chronological coefficients only. Final 2026/November morning/earlier 2022 replay.",
        "validation": "Frozen rules evaluated against v7 and 641687d2/8f741815. All historical results were available before this iteration, no new future outcomes.",
        "code_sha": {Path(p).name: common.file_sha(Path(p)) for p in (__file__, prev.__file__, residual.__file__, probe.__file__)},
    }, "registration_sha")
    store.write_json("registration.json", protocol)
    store.write_json("rules.json", grid)
    designs, bases, annual, reports, selections = {}, {}, {}, {}, {}
    for surface, rule in prior_rules.items():
        for period in ("2020", "2021", "2022", *probe.SPLITS):
            part = panels[surface, period]
            designs[surface, period] = _design(part, raw[period == "morning"])
            if period not in ("2020", "2021", "2023"):
                feature = base_features["morning" if period == "morning" else "historical"]
                coefficients = original_slopes[surface]
                if period == "2022":
                    older = panels[surface, "2021"]
                    coefficients = residual._fit(
                        older, residual._design(older, base_features["historical"])[rule["family"]], rule["penalty"],
                    )
                bases[surface, period] = prev.previous._probabilities(
                    part, residual._design(part, feature)[rule["family"]], rule, coefficients,
                )
        yearly = annual[surface] = {}
        for y in ("2020", "2021", "2022", "2023", "2024"):
            panel = panels[surface, y]
            next_seen = panels[surface, str(int(y) + 1)].rows.race_date.min()
            common.require(
                date.fromisoformat(panel.rows.race_date.max()) <= date.fromisoformat(next_seen) - timedelta(days=8),
                "V7_ORDINAL_EARLIER_TRAINING_GAP",
            )
            yearly[y] = {
                (block, loss, penalty): _fit(panel, designs[surface, y][block], loss, penalty)
                for block, loss, penalty in product(BLOCKS, LOSSES, PENALTIES)
            }
            print(surface, "ordinal fit", y, len(yearly[y]), flush=True)
        chosen = {r["id"]: r for r in grid}
        screening = _predict(
            panels[surface, "2024"], designs[surface, "2024"],
            {y: f for y, f in yearly.items() if y < "2024"}, bases[surface, "2024"], grid,
        )
        store.write_json(f"{surface}/2024-board.json", screening)
        nominations = []
        for group in dict.fromkeys(r["family"] for r in grid):
            unique = {}
            for row in sorted((r for r in screening if r["family"] == group), key=probe._order):
                unique.setdefault(row["prediction_sha"], row)
            nominations.extend(chosen[s["id"]] for s in list(unique.values())[:3])
        scored = _predict(
            panels[surface, "2025"], designs[surface, "2025"], yearly, bases[surface, "2025"], nominations,
        )
        selections[surface] = [
            chosen[min((r for r in scored if r["family"] == n), key=probe._order)["id"]]
            for n in dict.fromkeys(r["family"] for r in nominations)
        ]
        reports[surface] = {"unique_2024": len({r["prediction_sha"] for r in screening}), "2025": scored}
    seal = common.seal({"registration_sha": protocol["registration_sha"], "candidates": selections}, "selection_sha")
    store.write_json("selection.json", seal)
    peers, peer_pins = _strong_anchors(panels, raw, bases, foundation, vintage)
    current = {key: value for key, value in panels.items() if key[1] in ("2026", "morning")}
    diagnostic = probe._attach_tickets(current)
    for surface, candidates in selections.items():
        needed = {(r["block"], r["objective"], r["penalty"]) for r in candidates}
        fit_rows = panels[surface, "2025"].rows
        fit_panel = probe.Panel(fit_rows.loc[fit_rows.race_date.le(final_training_day)])
        fit_design = _design(fit_panel, raw[0])
        annual[surface]["2025"] = {
            k: _fit(fit_panel, fit_design[k[0]], k[1], k[2])
            for k in needed
        }
        reports[surface]["latest_coefficient_fit"] = {
            "races": len(fit_panel.sizes), "date_last": fit_panel.rows.race_date.max(),
        }
        for period in ("2022", "2026", "morning"):
            part = panels[surface, period]
            years = {y: f for y, f in annual[surface].items() if period == "morning" or y < period}
            strongest = peers[surface, period]
            prior = probe.accuracy._summarize(probe.accuracy._events(part.rows, strongest, part.labels))
            values = _predict(part, designs[surface, period], years, bases[surface, period], candidates, peer=strongest)
            reports[surface][period] = {
                "races": len(part.sizes), "days": len(set(part.days)), "training_seasons_available": list(years),
                "v7": probe.accuracy._summarize(part.base), "previous_lead": prior,
                "v7_tickets": part.readouts(part.p), "previous_lead_tickets": part.readouts(strongest),
                "candidates": values,
            }
        store.write_json(f"{surface}/coefficients.json", [
            {"year": year, "block": k[0], "objective": k[1], "penalty": k[2], "coefficients": v.tolist()}
            for year, fits in annual[surface].items() for k, v in fits.items() if k in needed
        ])
        print(surface, "ordinal evaluation complete", flush=True)
    return store.write_json("report.json", common.seal({
        "registration_sha": protocol["registration_sha"], "selection_sha": seal["selection_sha"],
        "settings_per_surface": len(grid), "comparison_evidence": peer_pins, "ticket_evidence": diagnostic,
        "fresh_future_holdout": False, "surfaces": reports,
        "outputs": {str(p.relative_to(store.root)): common.file_sha(p) for p in store.root.rglob("*.json")},
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
