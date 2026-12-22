"""Test weighting the deployed dirt pace expert by pre-race field coverage."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_draw_release as draw
from . import stable_dirt_pace_release as pace
from . import stable_pace_clock_baseline_audit as audit

ROOT, common, serving, probe = audit.ROOT, audit.common, audit.serving, audit.probe
SPLITS = ("2024", "2025", "2026", "morning")
WEIGHTS = (0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.85)
SCOPES = ("all_middle", "1401_1600", "1601_1800", "small", "large", "pace_well_observed", "pace_sparse")


def _scope(panel, fields):
    eligible = fields.distance.between(*pace.LIMITS).to_numpy()[panel.starts]
    short = fields.distance.to_numpy()[panel.starts] <= 1600
    measured = np.isfinite(fields[list(pace.RAW_FEATURES[3:])].to_numpy(float, na_value=np.nan)).all(axis=1)
    coverage = np.add.reduceat(measured, panel.starts) / panel.sizes
    return dict(zip(SCOPES, (eligible, eligible & short, eligible & ~short, eligible & (panel.sizes <= 11),
                             eligible & (panel.sizes >= 15), eligible & (coverage >= .80),
                             eligible & (coverage < .80)), strict=True))


def _values(panel, v8, v9, scope, weight):
    result = v9.copy()
    runners = scope[panel.races]
    result[runners] = v8[runners] + (weight / pace.SHARE) * (v9[runners] - v8[runners])
    panel.check(result)
    return result


def _evaluate(panel, v9, result, scope, *, detail):
    old, new = (probe.accuracy._events(panel.rows, value, panel.labels) for value in (v9, result))
    kept = ({k: (v[scope], n[scope]) for k, (v, n) in e.items()} for e in (old, new))
    old, new = kept
    bs, cs = (probe.accuracy._summarize(e) for e in (old, new))
    delta = {m: cs[m] - bs[m] for m in probe.METRICS}
    data = {"races": int(scope.sum()), "days": len(set(panel.days[scope])), "delta": delta,
            "relative_delta": {m: delta[m] / bs[m] for m in probe.METRICS}}
    if detail:
        days = panel.days[scope]
        data["paired_day95"] = {m: v for m, v in probe.accuracy._day_bounds(new, old, days).items() if m in probe.METRICS}
    return data


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    deployment = audit._sealed(ROOT / audit.DEPLOYMENT, "receipt_sha", pins)
    now, use = datetime.now(UTC), date.fromisoformat(deployment["effective_date"])
    v9 = serving.release_for(ROOT, use, now=now)
    v8 = serving.dirt_draw_activation(ROOT, now=now)
    v7 = serving.turf_identity_activation(ROOT, now=now)
    common.require(v9 == deployment["dirt"] and v8 == deployment["previous"]["dirt"], "PACE_WEIGHT_ROUTE_CHANGED")
    draw_coefficient, pace_coefficient = draw.load(ROOT, v8, v7), pace.load(ROOT, v9, v8)
    archived = audit._sealed(audit.DIRT_PARITY / "historical-report.json", "report_sha", pins)
    saved = audit._sealed(audit.DIRT_PARITY / "report.json", "report_sha", pins)
    common.require(all(proof["release_sha"] == v9["release_sha"] and proof["current_jra_prices_used"] is False
                       for proof in (archived, saved)), "PACE_WEIGHT_BASELINE_MISMATCH")
    history = probe.forecast.dirt.t.HISTORY
    common.require(common.file_sha(history) == archived["research_feature_parquet_sha"], "PACE_WEIGHT_HISTORY_CHANGED")
    pins[str(history)] = common.file_sha(history)
    fields = pd.read_parquet(history, columns=[*probe.KEYS, "distance", "track_code", *pace.RAW_FEATURES])
    morning = audit._table(audit.DIRT_PARITY / "morning-vectors.parquet", saved["morning_vectors_parquet_sha"], pins)
    rules = {common.digest([s, a]): {"scope": s, "weight": a} for s, a in product(SCOPES, WEIGHTS)}
    registration = common.seal({"source_sha": pins, "production_release_sha": v9["release_sha"], "rules": rules,
                                "selection_split": "2024", "holdouts": list(SPLITS[1:]),
                                "same_day_win_or_place_odds_used": False}, "registration_sha")
    store.write_json("weight-registration.json", registration)
    selected, screened, all_results = {}, {}, {}
    for (surface, split), panel in probe._prepared():
        if surface != "dirt" or split not in SPLITS:
            continue
        if split == "morning":
            pd.testing.assert_frame_equal(panel.rows[probe.KEYS], morning[probe.KEYS], check_exact=True)
            data = morning
            before, baseline = (morning[[f"{v}_{k}" for k in probe.HEADS]].to_numpy() for v in ("v8", "v9"))
        else:
            data = panel.rows[probe.KEYS].merge(fields, on=probe.KEYS, how="left", validate="one_to_one")
            common.require(data.distance.gt(0).all() and data.track_code.eq(2).all(), "PACE_WEIGHT_CARD_MISSING")
            fallbacks = {}
            before = draw.apply(data, panel.sizes, panel.p, draw_coefficient, on_fallback=fallbacks.update)
            baseline = pace.apply(data, panel.sizes, before, pace_coefficient, on_fallback=fallbacks.update)
            common.require(not fallbacks, "PACE_WEIGHT_ARCHIVE_FALLBACK")
        masks = _scope(panel, data)
        if split != "2024":
            proof = saved if split == "morning" else archived["scope"][f"{split}-dirt"]
            parity = _evaluate(panel, before, baseline, masks["all_middle"], detail=False)
            common.require(proof["adjusted_races"] == parity["races"]
                           and all(abs(parity["delta"][m] - proof["middle_loss_delta"][m]) < 1e-12 for m in probe.METRICS),
                           "PACE_WEIGHT_PRODUCTION_PARITY")
        board = {}
        for key in (rules if split == "2024" else selected.values()):
            rule = rules[key]
            scope = masks[rule["scope"]]
            trial = _values(panel, before, baseline, scope, rule["weight"])
            board[key] = _evaluate(panel, baseline, trial, scope, detail=split != "2024")
        if split == "2024":
            screened = board
            for scope in SCOPES:
                available = (k for k, r in rules.items() if r["scope"] == scope)
                selected[scope] = min(available, key=lambda k: (max(board[k]["relative_delta"].values()), k))
            store.write_json("weight-selection.json", common.seal({"registration_sha": registration["registration_sha"],
                             "selected": selected, "development": screened}, "selection_sha"))
        else:
            all_results[split] = board
    common.require(set(all_results) == set(SPLITS[1:]), "PACE_WEIGHT_SPLITS_MISSING")
    pass_all = [k for k in selected.values()
                if all(max(all_results[s][k]["delta"].values()) < 0 for s in SPLITS[1:])]
    return store.write_json("weight-report.json", common.seal({"registration_sha": registration["registration_sha"],
                            "production_release_sha": v9["release_sha"], "selected": selected, "rules": rules,
                            "results": all_results, "improve_three_on_every_holdout": pass_all}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
