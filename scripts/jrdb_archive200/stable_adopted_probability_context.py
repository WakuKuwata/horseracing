"""Check context-dependent race probability calibration on the adopted JRDB baselines."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_cross_surface_feature_transfer as transfer
from . import stable_dirt_draw_release as draw
from . import stable_obstacle_idm_release as idm
from . import stable_obstacle_reliability_morning_replay as replay
from . import stable_obstacle_shared_inputs as cards
from . import stable_v7_probability_reliability as reliability

probe, common = transfer.probe, transfer.common
ref, v1, serving = replay.frozen, replay.baseline, replay.baseline.serving
METRICS = probe.METRICS
FAMILIES = ("concentration", "competitive_field", "rank_agreement", "field_size", "sparse_history", "joint_context")
PENALTIES = (.035, .12, .50)
SHARES = (.125, .25, .50, .75)
GATES = ("all", "competitive", "sparse")


def with_p(rows, probabilities):
    return probe.Panel(rows.assign(**dict(zip(probe.HEADS, probabilities.T, strict=True))))


def adopted_flat(receipt):
    evidence = probe.roi._sealed(probe.INPUT / "report.json", "report_sha")
    sources, pins = transfer.matrices(evidence)
    parent = serving.turf_identity_activation(common.ROOT, now=datetime.now(UTC))
    coefficients = draw.load(common.ROOT, receipt["dirt"], parent)
    history = probe.ROOT / "stable-v7-dirt-draw-production-parity-20261202-v1"
    frozen = probe.roi._sealed(history / "report.json", "report_sha")
    annual = probe.roi._sealed(history / "historical-report.json", "report_sha")
    common.require(frozen["production_code_sha"] == annual["production_code_sha"] == common.file_sha(Path(draw.__file__)),
                   "ADOPTED_CONTEXT_DRAW_REPLAY_CODE")
    output, original, notes = {}, {}, {}
    for key, panel in probe._prepared():
        surface, period = key
        source = sources["morning" if period == "morning" else "archive"]
        metadata = panel.rows[probe.KEYS].merge(source[[*probe.KEYS, "distance", "track_code", *draw.FEATURES, "last5_runs"]],
                                               on=probe.KEYS, validate="one_to_one", how="left")
        common.require(metadata.distance.notna().all(), "ADOPTED_CONTEXT_CARD_MISSING")
        fallbacks = {}
        values = draw.apply(metadata, panel.sizes, panel.p, coefficients, on_fallback=fallbacks.update)
        applied = np.logical_or.reduceat(np.any(np.abs(values - panel.p) > 1e-12, axis=1), panel.starts)
        if surface == "turf":
            common.require(np.array_equal(panel.p, values) and not fallbacks, "ADOPTED_CONTEXT_TURF_CHANGED")
        elif period in ("2025", "2026", "morning"):
            expected = {"2025": 757, "2026": 662, "morning": 21}[period]
            common.require(applied.sum() == expected and not fallbacks, "ADOPTED_CONTEXT_DRAW_COVERAGE_CHANGED")
        rows = panel.rows.assign(experience=metadata.last5_runs.to_numpy())
        output[key] = with_p(rows, values)
        original[key] = with_p(rows, panel.p)
        notes[f"{surface}/{period}"] = {"races": len(panel.sizes), "adjusted_fields": int(applied.sum()),
                                        "fallback_fields": len(fallbacks)}
    pins.update({str(p): common.file_sha(p) for p in (history / "report.json", history / "historical-report.json")})
    return output, original, notes, pins


def adopted_obstacle(receipt, pins):
    release, folder, evidence, source = ref._paths(pins)
    path = serving.obstacle_idm_release_path(common.ROOT)
    active = v1._read(path, "release_sha")
    common.require(active["release_sha"] == receipt["obstacle"]["release_sha"], "ADOPTED_CONTEXT_OBSTACLE_BINDING")
    parent, c7, slopes = idm.verify_release(common.ROOT, active)
    common.require(parent == release, "ADOPTED_CONTEXT_OBSTACLE_PARENT")
    rows, _ = v1._dataset_rows(ref.DATA, source)
    year_cards, morning_cards = cards.verified_cards(source, pins)
    rows = cards.attach(rows, year_cards)
    train, output, notes = [], {}, {}
    for year in (*ref.FIT_YEARS, 2023, *ref.HOLDOUT_YEARS):
        frame, base, _ = ref._historical(rows, release, evidence, year)
        frame = frame.assign(experience=frame.jump_starts)
        if year in ref.FIT_YEARS:
            train.append(with_p(frame, base).rows)
            continue
        p, fallback = idm.apply(frame, base, frame.idm, c7, slopes)
        common.require(not fallback, "ADOPTED_CONTEXT_UNEXPECTED_HISTORIC_IDM_FALLBACK")
        output[str(year)] = with_p(frame, p)
        notes[str(year)] = {"races": len(output[str(year)].sizes), "idm_fallback_fields": len(fallback)}
    original = pd.read_parquet(v1._manifest_file(ref.DATA, source, "morning-features.parquet"))
    original = cards.attach(original.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True), morning_cards)
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    p, fallback = idm.apply(original, v1._probabilities(model, original, spec), original.idm, c7, slopes)
    saved_path = v1._manifest_file(path.parent, active, "morning-predictions.parquet")
    saved = pd.read_parquet(saved_path)
    common.require(saved[v1.KEYS].equals(original[v1.KEYS]) and not fallback, "ADOPTED_CONTEXT_IDM_MORNING_ROSTER")
    after = [f"candidate_{column}" for column in probe.HEADS]
    common.require(np.allclose(p, saved[after].to_numpy(), atol=1e-12, rtol=0.), "ADOPTED_CONTEXT_IDM_MORNING_DRIFT")
    official, settlement = replay._outcomes(source, pins)
    morning = original.merge(official, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(len(morning) == len(original) == 65 and morning.training_eligible.all(), "ADOPTED_CONTEXT_IDM_SETTLEMENT")
    output["morning"] = with_p(morning.assign(experience=morning.jump_starts), p)
    notes["morning"] = {"races": len(output["morning"].sizes), "runners": len(morning), "idm_fallback_fields": 0}
    pins.update({str(path): common.file_sha(path), str(saved_path): common.file_sha(saved_path)})
    return output, probe.Panel(pd.concat(train, ignore_index=True)), notes, settlement["manifest_sha"]


def geometry(panel):
    p = panel.p
    bounds = panel.sizes[panel.races]
    log_mass = np.log(np.maximum(panel.mass * bounds[:, None], .000001)).clip(-4, 4)
    first, second, third = log_mass[:, 0], log_mass[:, 1], log_mass[:, 2]
    entropy = -(np.add.reduceat(p[:, 0] * np.log(np.maximum(p[:, 0], 1e-12)), panel.starts) / np.log(panel.sizes))[panel.races]
    ordered = np.lexsort((panel.rows.horse_number.to_numpy(), -p[:, 0], panel.races))
    lead = (p[ordered[panel.starts], 0] - p[ordered[panel.starts + 1], 0])[panel.races]
    experience = pd.to_numeric(panel.rows.experience, errors="coerce").fillna(0.).to_numpy()
    low = (experience <= 2).astype(float)
    sparse = (np.add.reduceat(low, panel.starts) / panel.sizes)[panel.races]
    size = (bounds - 12) / 6
    data = {
        "concentration": (first, second, third, first**2, second * third),
        "competitive_field": (first * (entropy - .85), second * (lead - .08), third * (lead - .08), first * (lead - .08)),
        "rank_agreement": (first - second, second - third, (first - second) * entropy, (second - third) * (lead - .08)),
        "field_size": (first * size, second * size, third * size, (bounds <= 7) * (third - second)),
        "sparse_history": (low, first * low, second * low, first * (sparse - .4), third * (sparse - .4)),
    }
    data["joint_context"] = (*data["competitive_field"], *data["rank_agreement"], *data["sparse_history"])
    design = {}
    for family, values in data.items():
        mat = np.column_stack(values)
        average = np.add.reduceat(mat, panel.starts, axis=0) / panel.sizes[:, None]
        design[family] = mat - average[panel.races]
    gates = {"all": np.ones(len(p), dtype=bool), "competitive": lead <= .08, "sparse": sparse >= .4}
    return design, gates


def forecasts(panel, fitted, rules):
    design, gates = geometry(panel)
    cached = {}
    for key, case in rules.items():
        family, penalty, share, gate = (case[k] for k in ("family", "penalty", "share", "gate"))
        if (family, penalty) not in cached:
            cached[family, penalty] = panel._balanced(design[family] @ fitted[family, penalty])
        p = np.where(gates[gate][:, None], panel.p + share * (cached[family, penalty] - panel.p), panel.p)
        panel.check(p)
        yield key, p


def score(panel, p, rule, *, intervals=False):
    out = probe._score_values(panel, rule, p, detail=False)
    trimmed = {k: out[k] for k in ("prediction_sha", "affected_races")}
    trimmed["delta"] = {k: out["delta"][k] for k in METRICS}
    trimmed["metrics"] = {k: out["metrics"][k] for k in METRICS}
    if intervals:
        events = probe.accuracy._events(panel.rows, p, panel.labels)
        trimmed["paired_day95"] = {k: q for k, q in probe.accuracy._day_bounds(events, panel.base, panel.days).items() if k in METRICS}
    return trimmed


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    path = serving.artifact_root(common.ROOT)/"deployment/draw-idm-20261202-v1/receipt.json"
    receipt = probe.roi._sealed(path, "receipt_sha")
    day = date.fromisoformat(receipt["effective_date"])
    now = datetime.now(UTC)
    common.require(serving.release_for(common.ROOT, day, now=now) == receipt["dirt"] and
                   serving.obstacle_release_for(common.ROOT, day, now=now) == receipt["obstacle"], "ADOPTED_CONTEXT_RECEIPT_DRIFT")
    flat, old, flat_stats, pins = adopted_flat(receipt)
    jump, old_jump, jump_stats, settlement = adopted_obstacle(receipt, pins)
    settings = [dict(family=f, penalty=p, share=s, gate=g) for f, p, s, g in product(FAMILIES, PENALTIES, SHARES, GATES)]
    rules = {common.digest(z): {**z, "id": common.digest(z)} for z in settings}
    registry = common.seal({
        "code_sha": common.file_sha(Path(__file__)), "adoption_receipt_sha": receipt["receipt_sha"],
        "pins": pins, "settings": rules, "odds_features": [], "pre_race_inputs": ["frozen probabilities", "field size", "verified prior starts"],
        "preoutcome_splits": "Fit on parent vintage predictions (flat 2023 v7, obstacle v1 2018–22) to avoid using a forecast trained on its own metrics. Selection uses 2024 flat v8 and 2023 obstacle IDM v2. The checks use adopted baselines on matched fields.",
        "archive_limit": "Reused reconstructed seasons and original saved morning predictions; no post-adoption race outcomes.",
    }, "registration_sha")
    store.write_json("registration.json", registry)
    all_reports, selections = {}, {}
    for surface in ("turf", "dirt", "obstacle"):
        train = old_jump if surface == "obstacle" else old[surface, "2023"]
        development = jump["2023"] if surface == "obstacle" else flat[surface, "2024"]
        periods = ("2024", "2025", "2026", "morning") if surface == "obstacle" else ("2025", "2026", "morning")
        boards = jump if surface == "obstacle" else {y: flat[surface, y] for y in periods}
        design, _ = geometry(train)
        weights = 1 / train.sizes[train.races]
        fitted = {(name, penalty): reliability._fit(train, design[name], weights, penalty)
                  for name, penalty in product(FAMILIES, PENALTIES)}
        board = {key: score(development, p, rules[key]) for key, p in forecasts(development, fitted, rules)}
        baseline = probe.accuracy._summarize(development.base)

        def order(key):
            change = [board[key]["delta"][m] / baseline[m] for m in METRICS]
            return max(change), sum(change), key

        chosen = {family: min((k for k, rule in rules.items() if rule["family"] == family), key=order)
                  for family in FAMILIES}
        lock = {k: rules[k] for k in chosen.values()}
        selection = common.seal({"registration_sha": registry["registration_sha"], "selected_by_family": chosen,
                                 "training_races": len(train.sizes), "development_races": len(development.sizes),
                                 "distinct": len({record["prediction_sha"] for record in board.values()})}, "selection_sha")
        selections[surface] = selection["selection_sha"]
        store.write_json(f"{surface}/selection.json", selection)
        store.write_json(f"{surface}/development.json", board)
        print(surface, len(rules), "settings", flush=True)
        entries = {}
        panels, predictions = [], []
        for y in periods:
            panel = boards[y]
            p = dict(forecasts(panel, fitted, lock))
            entries[y] = {"races": len(panel.sizes), "reports": {k: score(panel, x, rules[k], intervals=True) for k, x in p.items()}}
            if y != "morning":
                panels.append(panel.rows)
                predictions.append(p)
        pooled = probe.Panel(pd.concat(panels, ignore_index=True))
        entries["archive_pooled"] = {"races": len(pooled.sizes), "reports": {
            key: score(pooled, np.concatenate([p[key] for p in predictions]), rules[key], intervals=True) for key in lock}}
        all_reports[surface] = {"fixed": lock, "checks": entries,
                                "all_periods_all_three": [key for key in lock if all(
                                    max(period["reports"][key]["delta"].values()) < 0 for period in entries.values())]}
    return store.write_json("report.json", common.seal({
        "registration_sha": registry["registration_sha"], "selections": selections, "models": all_reports,
        "settings_per_surface": len(rules), "flat_baseline_scope": flat_stats,
        "obstacle_baseline_scope": jump_stats, "obstacle_settlement_sha": settlement,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
