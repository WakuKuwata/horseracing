"""Screen pre-race JRDB residuals against the adopted obstacle IDM release."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_clock_study as clock
from . import stable_obstacle_idm_release as production
from . import stable_obstacle_shared_inputs as shared

ref, v1, common, replay = shared.ref, shared.v1, shared.common, shared.replay
KYI = ("kyusha_index", "chokyo_index")
FAMILIES = (
    "clock", "passing_order", "clock_and_idm", "jockey_history", "kyi_stable", "kyi_workout",
    "kyi_stable_and_workout", "kyi_and_experience", "people_and_bloodline", "course_conditions",
    "clock_and_kyi",
)
PENALTIES = (.025, .12, .48)
SHARES = (.125, .35, .65)


class Fold(NamedTuple):
    rows: pd.DataFrame
    probabilities: np.ndarray
    clock: np.ndarray
    pedigree: np.ndarray


def _comparison_cards(dataset, pins):
    link = dataset["original_long_manifest"]
    path = replay._hashed(Path(link["path"]), link["sha256"], pins)
    manifest = v1._read(path, "manifest_sha")
    common.require(set(KYI) <= set(manifest["comparison_only"]), "OBSTACLE_IDM_FOLLOWUP_KYI_SCHEMA")
    parts = []
    for year, entry in sorted(manifest["years"].items()):
        req = entry["files"]["comparison"]
        raw = replay._hashed(path.parent / req["path"], req["sha256"], pins)
        part = pd.read_parquet(raw, columns=[*v1.KEYS, *KYI])
        common.require(part.race_date.str.startswith(year).all(), "OBSTACLE_IDM_FOLLOWUP_KYI_DATE")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _design(panel, form, pedigree):
    rows = panel.rows
    normalize = ref.adjustment._scale
    relative = normalize(rows[["idm"]].to_numpy(float, na_value=np.nan), panel)
    low_exposure = rows.jump_starts.le(2).fillna(False).to_numpy(float)[:, None]
    kyi = normalize(rows[list(KYI)].to_numpy(float, na_value=np.nan), panel)
    people_raw = rows[["jockey_jump_top3_rate50", "trainer_jump_top3_rate50"]].to_numpy(float, na_value=np.nan)
    people = normalize(people_raw, panel)
    condition_raw = rows[["relative_weight", "relative_age", "jump_last_distance_delta", "relative_jump_rank_score3"]]
    condition = normalize(condition_raw.to_numpy(float, na_value=np.nan), panel)
    distance = (rows.distance.to_numpy(float, na_value=np.nan)[:, None] - 3100.) / 700.
    open_race = rows.open_race.fillna(0).to_numpy(float)[:, None]
    clock_only = clock.designs(panel, form, "clock")
    passing = clock.designs(panel, form, "positions")
    blocked = {
        "clock": clock_only,
        "passing_order": passing,
        "clock_and_idm": np.column_stack([clock_only, passing, clock_only[:, :1] * relative,
                                          clock_only[:, :1] * low_exposure, passing[:, :2] * relative]),
        "jockey_history": people[:, :1],
        "kyi_stable": kyi[:, :1],
        "kyi_workout": kyi[:, 1:2],
        "kyi_stable_and_workout": kyi,
        "kyi_and_experience": np.column_stack([kyi, kyi * low_exposure, kyi * relative]),
        "people_and_bloodline": np.column_stack([people, pedigree, people[:, :1] * pedigree[:, :3],
                                                 people[:, 1:] * pedigree[:, 4:7]]),
        "course_conditions": np.column_stack([condition, condition * distance, condition * open_race]),
        "clock_and_kyi": np.column_stack([clock_only, passing, kyi, clock_only[:, :1] * kyi]),
    }
    return {name: value - (np.add.reduceat(value, panel.starts, axis=0) / panel.sizes[:, None])[panel.races]
            for name, value in blocked.items()}


def _assemble(items):
    return Fold(pd.concat([x.rows for x in items], ignore_index=True), *(
        np.concatenate([x[i] for x in items]) for i in (1, 2, 3)
    ))


def _fit_earlier_base(fold, c7_rule):
    panel = ref._panel(fold.rows, fold.probabilities)
    weight = 1 / panel.sizes[panel.races]
    starts = fold.rows.jump_starts.to_numpy(float)
    idm = fold.rows.idm.to_numpy(float)
    matrices = [
        production._idm_matrix(idm[lo:hi], starts[lo:hi])
        for lo, hi in zip(panel.starts, panel.starts + panel.sizes, strict=True)
    ]
    c7 = ref.adjustment._fit(panel, ref._design(panel)[c7_rule["family"]], weight, c7_rule["penalty"])
    idx = ref.adjustment._fit(panel, np.concatenate(matrices), weight, production.IDM_PENALTY)
    return c7, idx


def _rebased(fold, coefficients):
    p, fallback = production.apply(fold.rows, fold.probabilities, fold.rows.idm, *coefficients)
    common.require(not fallback, "OBSTACLE_IDM_FOLLOWUP_UNEXPECTED_FALLBACK")
    return fold._replace(probabilities=p)


def _fit(fold):
    panel = ref._panel(fold.rows, fold.probabilities)
    weight = 1 / panel.sizes[panel.races]
    features = {i: _design(panel, fold.clock[:, i], fold.pedigree) for i in range(len(clock.HALF_LIVES))}
    return {(family, i, penalty): ref.adjustment._fit(panel, features[i][family], weight, penalty)
            for family in FAMILIES for i in _clock_options(family) for penalty in PENALTIES}


def _clock_options(family):
    return range(len(clock.HALF_LIVES)) if family in ("clock", "passing_order", "clock_and_idm", "clock_and_kyi") else (0,)


def _forecast(fold, fit, rules):
    panel = ref._panel(fold.rows, fold.probabilities)
    matrices = {i: _design(panel, fold.clock[:, i], fold.pedigree) for i in range(len(clock.HALF_LIVES))}
    candidates, cached = {}, {}
    for rule in rules:
        family, i, penalty, share = (rule[k] for k in ("family", "clock_version", "penalty", "share"))
        k = family, i, penalty
        if k not in cached:
            cached[k] = panel._balanced(matrices[i][family] @ fit[k])
        p = panel.p + share * (cached[k] - panel.p)
        panel.check(p)
        candidates[common.digest(rule)] = p
    return candidates


def _evaluate(fold, predictions):
    return {k: v1._quality(fold.rows, p, {"adopted_idm_v2": fold.probabilities}) for k, p in predictions.items()}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module.__file__)): common.file_sha(Path(module.__file__))
            for module in (clock, shared, production, ref, ref.adjustment)}
    pins[str(Path(__file__))] = common.file_sha(Path(__file__))
    base, _, evidence, dataset = ref._paths(pins)
    released = ref._read_input(production.release_path(v1.ROOT), "release_sha", pins)
    installed = ref._read_input(production.serving.obstacle_idm_activation_path(v1.ROOT), "active_sha", pins)
    future = date.fromisoformat(installed["effective_date"])
    common.require(production.serving.obstacle_release_for(v1.ROOT, future, now=datetime.now(UTC)) == installed
                   and installed["release_sha"] == released["release_sha"]
                   and released["base_release_sha"] == base["release_sha"], "OBSTACLE_IDM_FOLLOWUP_RELEASE")
    checked, c7, idm = production.verify_release(v1.ROOT, released)
    common.require(checked == base, "OBSTACLE_IDM_FOLLOWUP_V1_CHECK")
    deployment = v1._read(v1._manifest_file(production.release_path(v1.ROOT).parent, released, "evaluation.json"),
                          "evaluation_sha")
    _, c7_rule, _ = replay._recipe(pins)
    cards, morning_cards = shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = shared.attach(shared.attach(rows, cards), _comparison_cards(dataset, pins))
    hist, history_proof = clock.archive(dataset)
    print(f"verified {len(rows)} historical runners and {len(hist)} past hurdle clock rows", flush=True)
    mx = clock.project(rows, hist)
    pedigree = shared.pedigrees(rows, rows)

    def vintage(y):
        fields, p, _ = ref._historical(rows, base, evidence, y)
        mask = rows.race_date.str.startswith(str(y))
        common.require(fields[v1.KEYS].equals(rows.loc[mask, v1.KEYS].reset_index(drop=True)),
                       "OBSTACLE_IDM_FOLLOWUP_ARCHIVE_KEYS")
        return Fold(fields, p, mx[mask], pedigree[mask])

    earlier = _fit_earlier_base(_assemble([vintage(y) for y in clock.OLD_FIT]), c7_rule)
    training = _rebased(_assemble([vintage(y) for y in ref.FIT_YEARS]), earlier)
    settings = [dict(family=family, clock_version=i, penalty=p, share=share)
                for family in FAMILIES for i, p, share in product(_clock_options(family), PENALTIES, SHARES)]
    registration = common.seal({
        "adopted_release_sha": released["release_sha"], "activation_sha": installed["active_sha"],
        "source_pins": pins, "clock_proof": history_proof, "settings": settings,
        "historical_fit_years": list(ref.FIT_YEARS), "training_base_fit_years": list(clock.OLD_FIT),
        "selection": "2023 same rosters; choose within each family by worst relative change across all three losses",
        "evaluation_years": list(ref.HOLDOUT_YEARS), "inputs": list(KYI),
        "forbidden_inputs": ["actual or reference win/place odds", "combined and information scores",
                             "JRDB jockey index derived from reference odds"],
        "target_market_prices_used": False, "history_lag_days": clock.src.LAG_DAYS,
        "note": "Historical pre-race KYI columns are signed reconstructions; morning cutoffs use real archives.",
    }, "registration_sha")
    store.write_json("registration.json", registration)
    fitted = _fit(training)
    dev = _rebased(vintage(2023), (c7, idm))
    layout = v1.labels._fast_layout(dev.rows)
    baseline_loss = v1.labels._scores(dev.probabilities, layout)
    losses = {k: v1.labels._scores(p, layout) for k, p in _forecast(dev, fitted, settings).items()}

    def priority(rule):
        k = common.digest(rule)
        relative = [losses[k][head] / baseline_loss[head] - 1 for head in v1.METRICS]
        return max(relative), sum(relative), k

    chosen = [min((r for r in settings if r["family"] == f), key=priority) for f in FAMILIES]
    selection = common.seal({"registration_sha": registration["registration_sha"], "chosen": chosen,
                             "development_base": baseline_loss, "development_losses": losses}, "selection_sha")
    store.write_json("selection.json", selection)
    periods = {str(y): _rebased(vintage(y), (c7, idm)) for y in ref.HOLDOUT_YEARS}
    original = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    original = original.sort_values(["race_date", "race_id", "horse_number"], kind="stable").reset_index(drop=True)
    original = shared.attach(original, morning_cards[[*v1.KEYS, *shared.INPUTS, *KYI]])
    copied = pd.read_parquet(v1._manifest_file(production.release_path(v1.ROOT).parent, released,
                                               "morning-predictions.parquet"))
    original = shared.attach(original, copied)
    saved_v1 = original[[f"baseline_{name}" for name in v1.serving.PROBABILITIES]].to_numpy(float)
    saved_v2 = original[[f"candidate_{name}" for name in v1.serving.PROBABILITIES]].to_numpy(float)
    am_clock, morning_proof = clock.morning_features(original, hist, dataset)
    am_pedigree = shared.pedigrees(rows, original)
    settled, settlement = replay._outcomes(dataset, pins)
    field = original.merge(settled, on=v1.KEYS, validate="one_to_one", sort=False)
    common.require(field[v1.KEYS].equals(original[v1.KEYS]) and len(field) == 65
                   and field.race_id.nunique() == 6 and field.training_eligible.all(),
                   "OBSTACLE_IDM_FOLLOWUP_MORNING_ROSTER")
    morning = _rebased(Fold(field, saved_v1, am_clock, am_pedigree), (c7, idm))
    common.require(np.array_equal(morning.probabilities, saved_v2), "OBSTACLE_IDM_FOLLOWUP_MORNING_V2_DRIFT")
    periods["morning"] = morning._replace(probabilities=saved_v2)
    for key, fold in periods.items():
        actual = v1.labels._scores(fold.probabilities, v1.labels._fast_layout(fold.rows))
        expected = deployment["holdouts"][key]["metrics"]["candidate"]
        common.require(all(abs(actual[head] - expected[head]) < 1e-12 for head in v1.METRICS),
                       "OBSTACLE_IDM_FOLLOWUP_BASE_SCORE_DRIFT")
    periods["recent_pooled"] = _assemble([periods[str(y)] for y in ref.HOLDOUT_YEARS])
    reports = {period: _evaluate(fold, _forecast(fold, fitted, chosen)) for period, fold in periods.items()}
    delta = {period: {k: {head: cell["metrics"]["candidate"][head] - cell["metrics"]["adopted_idm_v2"][head]
                         for head in v1.METRICS} for k, cell in results.items()} for period, results in reports.items()}
    scored_candidates = {common.digest(rule): rule for rule in chosen}
    return store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "evaluated_settings": len(settings),
        "registered_candidates": scored_candidates, "morning_proof": morning_proof,
        "settlement_sha": settlement["manifest_sha"],
        "archive_and_morning_release_scores_verified": True,
        "coverage": {p: {col: int(fold.rows[col].notna().sum()) for col in KYI} for p, fold in periods.items()},
        "reports": reports, "delta": delta,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
