"""Freeze the selected research candidates and validate the comparison evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_v4_pair_confirmations as hurdle
from . import stable_v12_flat_surface_pooling as pooling

p, c, base = pooling.p, pooling.c, pooling.base
KEYS, HEADS = p.KEYS, p.HEADS
CORE = p.METRICS
POOLING = p.ROOT / "stable-v12-flat-surface-pooling-20261202-v1"
OPPOSITION = p.ROOT / "stable-obstacle-v4-pair-confirmations-20261202-v1"
FLAT_RULE = "1dd9a7643f1e96c85009283593262408238769ee7cb236b27153e3ff2259d8c7"
JUMP_RULE = "dual_veto"


def _signed(path, seal, pins):
    return base.audit._sealed(path, seal, pins)


def _morning_inventory(after):
    kinds = publisher.KINDS
    observed = defaultdict(dict)
    for member in publisher.candidate_sources.morning_members(
        base.ROOT,
        kinds,
        lambda _: False,
    ):
        if member.day <= after or member.variant != "morning":
            continue
        cutoff = datetime.combine(member.day, time(9), base.serving.JST)
        if publisher.morning.available(member) <= cutoff:
            prior = observed[member.day].get(member.kind)
            if prior is None or publisher.morning.available(
                prior
            ) < publisher.morning.available(member):
                observed[member.day][member.kind] = member
    days = {
        day.isoformat(): {
            "present": sorted(members),
            "missing": sorted(kinds - members.keys()),
            "first_09h_reference": {
                kind: publisher.morning.reference(member)
                for kind, member in sorted(members.items())
            },
        }
        for day, members in sorted(observed.items())
    }
    return days, [stamp for stamp, row in days.items() if not row["missing"]]


def _compare(panel, result, use):
    new = p.accuracy._events(panel.rows, result, panel.labels)
    win = panel.rows.win.to_numpy(float)
    brier = np.add.reduceat(
        np.square(result[:, 0] - win) - np.square(panel.p[:, 0] - win), panel.starts
    )
    daily = {}
    totals = {}
    for name in (*CORE, "runner_win_brier"):
        if name == "runner_win_brier":
            change, counts = brier, panel.sizes
        else:
            values, counts = new[name]
            change = values - panel.base[name][0]
        total = float(change[use].sum() / counts[use].sum())
        rows = {}
        for day in np.unique(panel.days[use]):
            scope = use & (panel.days == day)
            retained = use & ~scope
            rows[day] = {
                "races": int(scope.sum()),
                "delta": float(change[scope].sum() / counts[scope].sum()),
                "without_day_delta": float(
                    change[retained].sum() / counts[retained].sum()
                )
                if retained.any()
                else None,
            }
        daily[name], totals[name] = rows, total
    return {"races": int(use.sum()), "delta": totals, "by_day": daily}


def _flat(pins):
    report = _signed(POOLING / "report.json", "report_sha", pins)
    chosen = _signed(POOLING / "dirt-selection.json", "selection_sha", pins)
    base.audit._sealed(POOLING / "audit.json", "audit_sha", pins)
    rule = chosen["fixed"][FLAT_RULE]
    c.require(
        rule == report["results"]["dirt"]["fixed"][FLAT_RULE]
        and c.digest(rule) == FLAT_RULE
        and chosen["selection_sha"] == report["results"]["dirt"]["selection_sha"],
        "FROZEN_CHECKS_DIRT_SELECTION",
    )
    flat, _, sources, additions, _ = pooling.panels._data(pins)
    c.require(
        flat["release_sha"] == report["v12_release_sha"], "FROZEN_CHECKS_DIRT_RELEASE"
    )
    archive, saved = pooling._sources(pins)
    p24 = pooling._combined(sources, "2024")
    first = pooling._cut(p24, p24.days < pooling.CUTOFF)
    x, track, trip = pooling._features(first, archive)
    population = {code: float((track == code).mean()) for code in p.SURFACES.values()}
    c.require(
        {str(k): v for k, v in population.items()} == chosen["fitting_surface_share"],
        "FROZEN_CHECKS_DIRT_FIT_SUPPORT",
    )
    key = tuple(rule[k] for k in ("family", "model", "penalty"))
    design = pooling._model_matrix(x[key[0]], track, trip, key[1], population)
    fit = pooling.residual._fit(first, design, key[2])
    panel = sources["dirt"]["morning"]
    shape = pooling._features(panel, saved)
    identifier, candidate = next(
        pooling._forecast(panel, shape, {FLAT_RULE: rule}, {key: fit}, population)
    )
    assert identifier == FLAT_RULE
    signed = base.audit._table(
        POOLING / "dirt-morning-vectors.parquet",
        report["results"]["dirt"]["morning_prediction_sha"],
        pins,
    )
    expected = signed.loc[signed.candidate.eq(FLAT_RULE)]
    np.testing.assert_array_equal(
        expected[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object)
    )
    np.testing.assert_array_equal(base._p(expected, "base"), panel.p)
    np.testing.assert_array_equal(base._p(expected, "candidate"), candidate)
    extra = additions["dirt"]
    cohorts = {
        "original": _compare(panel, candidate, ~extra),
        "additional": _compare(panel, candidate, extra),
        "all": _compare(panel, candidate, np.ones(len(panel.sizes), bool)),
    }
    summary = {
        "rule_sha": FLAT_RULE,
        "rule": rule,
        "release_sha": flat["release_sha"],
        "coefficient_matrix": fit.tolist(),
        "training_surface_share": {str(k): v for k, v in population.items()},
        "fit_first_day": str(first.days.min()),
        "fit_last_day": str(first.days.max()),
        "recipe_source_sha": chosen["selection_sha"],
        "verified_existing_saved_bit_exact": True,
        "latest_saved_date": str(panel.days.max()),
        "saved_day_diagnostics": cohorts,
    }
    return flat, summary


def _obstacle(pins):
    source = _signed(OPPOSITION / "report.json", "report_sha", pins)
    select = _signed(OPPOSITION / "selection.json", "selection_sha", pins)
    verify = _signed(OPPOSITION / "audit.json", "audit_sha", pins)
    c.require(
        source["selection_sha"] == select["selection_sha"]
        and verify["report_sha"] == source["report_sha"]
        and select["fixed"][JUMP_RULE] == list(hurdle.RULES[JUMP_RULE])
        and verify["verified_saved_v4_exact"] is True,
        "FROZEN_CHECKS_OBSTACLE_SELECTION",
    )
    previous = _signed(hurdle.STUDY / "selection.json", "selection_sha", pins)
    former = _signed(hurdle.STUDY / "report.json", "report_sha", pins)
    c.require(
        former["selection_sha"] == previous["selection_sha"]
        and source["reference_report_sha"] == former["report_sha"],
        "FROZEN_CHECKS_OBSTACLE_PARENT",
    )
    container = hurdle.previous.PRIOR
    hierarchy_select = _signed(container / "selection.json", "selection_sha", pins)
    hierarchy = _signed(container / "report.json", "report_sha", pins)
    c.require(
        hierarchy["selection_sha"] == hierarchy_select["selection_sha"],
        "FROZEN_CHECKS_HIERARCHY_PARENT",
    )
    anchor = hurdle.previous.FROZEN
    return {
        "recipe_name": JUMP_RULE,
        "recipe": list(hurdle.RULES[JUMP_RULE]),
        "release_sha": source["v4_release_sha"],
        "history_lag_days": hurdle.LAG,
        "evidence_threshold": hurdle.EVIDENCE_THRESHOLD,
        "source_support_coefficients": previous["coefficients"][hurdle.SUPPORT],
        "source_support_meta": previous["support"],
        "hierarchy_coefficients": hierarchy_select["fitted_rank_coefficients"][anchor],
        "hierarchy_meta": hierarchy_select["fit_support"],
        "saved_affected_fields": source["results"]["morning"][JUMP_RULE]["counts"][
            "changed_fields"
        ],
        "verified_existing_signed_v4_bit_exact": True,
    }


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {
        str(Path(path)): c.file_sha(Path(path))
        for path in (
            __file__,
            pooling.__file__,
            hurdle.__file__,
            hurdle.previous.__file__,
            pooling.residual.__file__,
        )
    }
    flat, dirt = _flat(pins)
    jump = _obstacle(pins)
    earliest = date.fromisoformat(dirt["latest_saved_date"])
    time_now = datetime.now(UTC)
    scheduled = date.fromisoformat(flat["effective_date"])
    release = base.serving.obstacle_release_for(base.ROOT, scheduled, now=time_now)
    c.require(
        release["release_sha"] == jump["release_sha"], "FROZEN_CHECKS_ACTIVE_OBSTACLE"
    )
    inventory, complete = _morning_inventory(earliest)
    store = ArtifactStore(output.resolve())
    print(
        store.write_json(
            "frozen-comparison.json",
            c.seal(
                {
                    "recorded_at": time_now.isoformat(),
                    "evaluation": {
                        "capture_cutoff_jst": "09:00",
                        "strictly_after": earliest.isoformat(),
                        "primary_metrics": CORE,
                        "additional_metric": "runner_win_brier",
                        "place_truth": "Actual official paid slot count and settled paid runners",
                        "expected_order": "Score frozen forecasts against signed incumbent on the same complete fields.",
                        "obstacle_effect_group": "Fields where the frozen veto actually changes the support_shrink win probabilities.",
                    },
                    "same_day_jra_odds_used_for_prediction": False,
                    "production_changed": False,
                    "dirt": dirt,
                    "obstacle": jump,
                    "new_capture_inventory": inventory,
                    "new_complete_morning_days": complete,
                    "source_sha": pins,
                },
                "plan_sha",
            ),
        ),
        flush=True,
    )
    print("new complete dates", complete, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
