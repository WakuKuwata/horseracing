"""Screen grouped JRDB information combinations on the frozen dirt v7 forecasts."""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_probability_search as bands
from . import stable_v7_dirt_transfer_search as transfer

probe, residual, common = transfer.probe, transfer.residual, transfer.common
METRICS = probe.METRICS
PERIODS = ("2023", "2024", "2025", "2026", "morning")
GROUPS = tuple(name for name in residual.GROUPS if name not in ("speed_and_form", "all"))
TRANSFER = tuple(name for name in transfer.FAMILIES if name != "combined_transfer")
SHARES = (0.20, 0.40)
PENALTY = 0.12


def _interactions(panel, values):
    def center(array):
        frame = np.column_stack(array)
        return transfer._standardize(pd.DataFrame(frame), panel)

    distance = values["distance_and_recency"]
    workout = values["early_workout"]
    experience = values["observed_experience"]
    pace = values["pace_transfer"]
    return {
        "clock_with_distance_fit": center((
            values["dirt_only_form"][:, 1] * distance[:, 4],
            values["turf_only_form"][:, 1] * distance[:, 5],
        )),
        "draw_with_pace": center(tuple(
            values["draw_and_weight"][:, 0] * pace[:, i] for i in (0, 1, 2, 3, 5)
        )),
        "workout_with_sparse_history": center((
            workout[:, 0] * experience[:, 2], workout[:, 1] * experience[:, 3],
            values["workout"][:, 2] * experience[:, 3],
        )),
        "people_pedigree_with_surface_experience": center(tuple(
            values[name][:, i] * experience[:, 0]
            for name in ("people", "pedigree") for i in (1, 2, 4, 5)
        )),
    }


def _matrix(panel, period, sources, cards, past):
    surface_forms, _, coverage = transfer._design(panel, cards, past)
    base = residual._design(panel, sources)
    design = {name: base[name] for name in GROUPS}
    design.update({name: surface_forms[name] for name in TRANSFER})
    # Keep the five workout signals and omit the no-history IDM proxy.
    design["early_workout"] = design["early_workout"][:, :5]
    design.update(_interactions(panel, design))
    joined = panel.rows[probe.KEYS].merge(cards, on=probe.KEYS, validate="one_to_one")
    common.require(len(joined) == len(panel.rows) and
                   np.array_equal(joined[probe.KEYS].to_numpy(), panel.rows[probe.KEYS].to_numpy()),
                   "DIRT_COMBINATIONS_CARD_ROWS_CHANGED")
    masks = bands._fields(joined.assign(track_code=2), panel.sizes)
    finite = panel.rows[probe.KEYS].merge(sources, on=probe.KEYS, validate="one_to_one")
    common.require(len(finite) == len(panel.rows), "DIRT_COMBINATIONS_SOURCE_ROWS_CHANGED")
    readouts = {name: {
        "race_count": int(take.sum()),
        "runner_count": int(panel.sizes[take].sum()),
        "day_count": int(len(np.unique(panel.days[take]))),
        "feature_present": {
            col: int(finite.loc[take[panel.races], col].notna().sum()) for col in residual.GROUPS["all"]
        },
        "group_has_variation": {
            key: int(np.count_nonzero(np.logical_or.reduceat(np.any(value != 0, axis=1), panel.starts) & take))
            for key, value in design.items()
        },
    } for name, take in masks.items()}
    return design, masks, {"period": period, "groups": readouts, "past_form": coverage}


def _events(panel, values):
    sizes, win, top2, paid, ids, slots = panel.labels
    winner = np.zeros(len(values))
    winner[win] = -np.log(np.maximum(values[win, 0], 1e-15))
    place = np.zeros(len(values))
    place[ids] = np.square(values[ids, slots] - paid)
    denominators = np.zeros(len(values))
    denominators[ids] = 1
    return dict(zip(METRICS, (
        (np.add.reduceat(winner, panel.starts), np.ones(len(sizes))),
        (np.add.reduceat(np.square(values[:, 1] - top2), panel.starts), sizes),
        (np.add.reduceat(place, panel.starts), np.add.reduceat(denominators, panel.starts)),
    ), strict=True))


def _summaries(events, masks):
    return {
        name: {metric: float(loss[gate].sum() / count[gate].sum()) if count[gate].sum() else None
               for metric, (loss, count) in events.items()}
        for name, gate in masks.items()
    }


def _alternative(panel, shifts, groups):
    # Each group has an independently fit regularized effect. Pair effects are additive
    # in log rank mass, with a single final probability normalization.
    shift = sum(shifts[group] for group in groups) / np.sqrt(len(groups))
    return panel._balanced(shift)


def _details(panel, masks, events, base):
    both = {}
    for scope, gate in masks.items():
        _, inverse = np.unique(panel.days[gate], return_inverse=True)
        cells = {}
        for name, (loss, count) in events.items():
            denom = np.bincount(inverse, weights=count[gate])
            delta = np.bincount(inverse, weights=(loss - base[name][0])[gate])
            cells[name] = {
                "delta": float(delta.sum() / denom.sum()) if denom.sum() else None,
                "paired_day95": probe.roi._resample(delta, denom) if denom.sum() else None,
            }
        both[scope] = cells
    return both


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    baseline = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    release = probe.forecast.live.serving.turf_identity_release_path(common.ROOT)
    activation = probe.forecast.live.serving.turf_identity_activation_path(common.ROOT)
    released = probe.roi._sealed(release, "release_sha")
    active = probe.roi._sealed(activation, "active_sha")
    common.require(active["release_sha"] == released["release_sha"] and
                   baseline["sources"][str(release)] == common.file_sha(release) and
                   baseline["sources"][str(activation)] == common.file_sha(activation),
                   "DIRT_COMBINATIONS_ACTIVE_V7_CHANGED")
    panels = {period: panel for (surface, period), panel in probe._prepared() if surface == "dirt"}
    common.require(tuple(panels) == PERIODS, "DIRT_COMBINATIONS_PERIODS_CHANGED")
    features, feature_pins = residual._feature_inputs()
    raw_form, archive, historical, morning, pins = transfer._raw_features()
    sides, observed, morning_evidence = transfer._prepare_form(raw_form, archive, panels)
    matrices, masks, coverage = {}, {}, {}
    for period, panel in panels.items():
        is_morning = period == "morning"
        cards = morning if is_morning else historical
        matrices[period], masks[period], coverage[period] = _matrix(
            panel, period, features["morning" if is_morning else "historical"], cards,
            observed if is_morning else sides,
        )
    groups = tuple(matrices["2023"])
    specs = [(g,) for g in groups] + list(combinations(groups, 2))
    rules = [{"groups": list(g), "share": share} for g, share in product(specs, SHARES)]
    candidates = {common.digest(rule): rule for rule in rules}
    reg = common.seal({
        "v7_forecast_sha": baseline["report_sha"], "v7_release_sha": active["release_sha"],
        "v7_effective_date": active["effective_date"], "fit": "2023", "select": "2024",
        "fixed_checks": ["2025", "2026", "morning"], "groups": list(groups), "penalty": PENALTY,
        "rules": candidates, "race_bands_m": ["≤1400", "1401–1800", ">1800"],
        "timing": "Historical reconstructed with D−7 results. Morning input and appended SED editions verified by original capture cutoff. Reused panels, no fresh future races.",
        "actual_same_day_win_place_prices_used": False, "source_pins": pins | feature_pins,
        "morning_evidence": morning_evidence, "code_sha": common.file_sha(Path(__file__)),
    }, "registration_sha")
    store.write_json("registration.json", reg)
    print(f"fitting {len(groups)} feature groups", flush=True)
    coef = {g: residual._fit(panels["2023"], matrices["2023"][g], PENALTY) for g in groups}
    train_artifact = store.write_json("coefficients.json", {key: value.tolist() for key, value in coef.items()})
    based = {p: _events(panel, panel.p) for p, panel in panels.items()}
    base_scores = {p: _summaries(e, masks[p]) for p, e in based.items()}
    val = panels["2024"]
    shifts = {g: matrices["2024"][g] @ coef[g] for g in groups}
    scores = {}
    print(f"screening {len(candidates)} candidates on 2024", flush=True)
    for combo in specs:
        movement = _alternative(val, shifts, combo) - val.p
        for share in SHARES:
            key = common.digest({"groups": list(combo), "share": share})
            values = val.p + share * movement
            val.check(values)
            scores[key] = _summaries(_events(val, values), masks["2024"])

    def order(key, scope):
        base = base_scores["2024"][scope]
        relative = [scores[key][scope][m] / base[m] - 1 for m in METRICS]
        return max(relative), sum(relative), key

    chosen = {
        scope: {
            size: min((key for key, spec in candidates.items() if len(spec["groups"]) == length),
                      key=lambda key: order(key, scope))
            for size, length in (("individual", 1), ("pair", 2))
        }
        for scope in masks["2024"] if all(x is not None for x in base_scores["2024"][scope].values())
    }
    result = common.seal({
        "registration_sha": reg["registration_sha"], "coefficients_sha": common.file_sha(train_artifact),
        "screen_2024": scores, "baseline_2024": base_scores["2024"], "chosen": chosen,
        "method": "Minimize largest relative loss difference in 2024 separately for each grouped or two-group choice and band. Fit uses 2023 only.",
    }, "selection_sha")
    store.write_json("selection.json", result)
    retained = {key: candidates[key] for key in sorted({x for kinds in chosen.values() for x in kinds.values()})}

    evaluations = {}
    for period in ("2025", "2026", "morning"):
        panel = panels[period]
        moves = {g: matrices[period][g] @ coef[g] for g in groups}
        out = {}
        for key, spec in retained.items():
            alternative = _alternative(panel, moves, spec["groups"])
            vals = panel.p + spec["share"] * (alternative - panel.p)
            panel.check(vals)
            out[key] = _details(panel, masks[period], _events(panel, vals), based[period])
        evaluations[period] = out
    return store.write_json("report.json", common.seal({
        "selection_sha": result["selection_sha"], "candidate_count": len(candidates),
        "retained": retained, "chosen_by_band": chosen, "baseline": base_scores,
        "coverage": coverage, "frozen_checks": evaluations,
        "scope": "The available signed v7 feature groups, strict past surface-form groups and their listed interactions. No retraining or deployment of the production v7 tree.",
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
