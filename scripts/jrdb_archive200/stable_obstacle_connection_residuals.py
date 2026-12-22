"""Research-only obstacle connection residuals from causal JRDB history."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_completion_study as cards_source
from . import stable_obstacle_reliability_morning_replay as replay
from . import stable_obstacle_shrunk_form as form

v1, common, reference = replay.baseline, replay.common, replay.frozen
FIELDS = ("jockey_id", "trainer_id", "venue_code", "distance")
HALF_LIVES = (180, 540, 1080)
POOLS = (8, 24, 64)
STRENGTHS = (.125, .35, .75)
FAMILIES = (
    "jockey", "trainer", "balanced_people", "venue_specialization", "distance_specialization",
    "novice_specialization", "stable_and_jockey", "horse_and_jockey", "horse_and_trainer",
)
EXPECTED_PRIOR = np.array([1 / 12, 1 / 12, 1 / 12, 3 / 4])
ANCHOR_ARCHIVE_YEARS = (2009, 2010, 2011, 2012, 2013)
OLDER = (2015, 2016, 2017)


def _targets(frame, cards):
    target = frame[v1.KEYS + ["jump_starts"]].merge(cards, on=v1.KEYS, how="left", validate="one_to_one")
    common.require(target[v1.KEYS].equals(frame[v1.KEYS]) and target.venue_code.notna().all(),
                   "OBSTACLE_CONNECTION_CARD_ROSTER")
    target["distance_band"] = pd.cut(target.distance, (0, 2899, 3199, np.inf), labels=False).astype("Int64")
    target["experience_band"] = np.minimum(2, target.jump_starts.fillna(0).astype(int))
    return target


def _events(frame, p, target, official):
    verified = official.rename(columns={"jockey_id": "official_jockey", "trainer_id": "official_trainer"})
    source = target.merge(verified, on=v1.KEYS, how="left", validate="one_to_one")
    common.require(source[v1.KEYS].equals(frame[v1.KEYS]), "OBSTACLE_CONNECTION_RESULT_ROSTER")
    p = np.column_stack((p[:, 0], p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], 1 - p[:, 2]))
    actual = np.column_stack((frame.win, frame.top2 & ~frame.win, frame.top3 & ~frame.top2, ~frame.top3)).astype(float)
    columns = [f"e{i}" for i in range(4)] + [f"a{i}" for i in range(4)] + ["n"]
    for role in ("jockey", "trainer"):
        key = f"{role}_id"
        source[key] = source[key].where(source[key].eq(source[f"official_{role}"]).fillna(False))
    source = source.drop(columns=["official_jockey", "official_trainer"])
    source[columns] = np.column_stack((p, actual, np.ones(len(p))))
    return source


def _query_dates(frame):
    return pd.to_datetime(frame.race_date).to_numpy(dtype="datetime64[D]").astype(np.int64)


class Book:
    def __init__(self, archive, target):
        self.events = archive
        self.target = target
        self.days = _query_dates(archive)
        self.boundary = _query_dates(target) - v1.inputs.LAG_DAYS
        self.origin = int(self.days.min())
        self.marks = archive[[f"e{i}" for i in range(4)] + [f"a{i}" for i in range(4)] + ["n"]].to_numpy(float)
        self.cache = {}

    def read(self, columns, half_life):
        key = columns, half_life
        if key not in self.cache:
            rate = np.log(2.) / half_life
            prior = self.events.groupby(list(columns), sort=False, observed=True).indices
            targets = self.target.groupby(list(columns), sort=False, observed=True).indices
            weighted = self.marks * np.exp((self.days - self.origin) * rate)[:, None]
            discount = np.exp((self.origin - self.boundary) * rate)
            answer = np.zeros((len(self.target), 9))
            for name, there in targets.items():
                here = prior.get(name)
                if here is None:
                    continue
                start = np.searchsorted(self.days[here], self.boundary[there], side="right")
                take = start > 0
                answer[there[take]] = weighted[here].cumsum(axis=0)[start[take] - 1] * discount[there[take], None]
            self.cache[key] = answer
        return self.cache[key]


def _estimate(ledger, prior, parent=0.):
    pseudocount = prior * EXPECTED_PRIOR
    ratio = (ledger[:, 4:8] + pseudocount * np.exp(parent)) / (ledger[:, :4] + pseudocount)
    return np.log(ratio).clip(-.8, .8)


def _adjustments(book, half_life, prior):
    jockey = ("jockey_id",)
    trainer = ("trainer_id",)
    j = _estimate(book.read(jockey, half_life), prior)
    t = _estimate(book.read(trainer, half_life), prior)
    roles = (jockey, trainer)
    parents = (j, t)
    families = {"jockey": j, "trainer": t, "balanced_people": (j + t) / 2}
    for context, column in (("venue", "venue_code"), ("distance", "distance_band"), ("novice", "experience_band")):
        increments = [_estimate(book.read((*key, column), half_life), prior, parent) - parent
                      for key, parent in zip(roles, parents, strict=True)]
        families[f"{context}_specialization"] = sum(increments) / 2
    families["stable_and_jockey"] = _estimate(book.read((*jockey, *trainer), half_life), prior, (j + t) / 2) - (j + t) / 2
    families["horse_and_jockey"] = _estimate(book.read(("horse_id", *jockey), half_life), prior, j) - j
    families["horse_and_trainer"] = _estimate(book.read(("horse_id", *trainer), half_life), prior, t) - t
    return families


def _rules():
    return [{"family": family, "half_life_days": half, "prior_count": prior, "strength": strength}
            for family, half, prior, strength in product(FAMILIES, HALF_LIVES, POOLS, STRENGTHS)]


def _predict(archive, target, rows, c7, rules):
    book = Book(archive, target)
    panel = reference._panel(rows, c7)
    coefs, result = {}, {}
    for rule in rules:
        key = rule["half_life_days"], rule["prior_count"]
        if key not in coefs:
            coefs[key] = _adjustments(book, *key)
        shifts = rule["strength"] * coefs[key][rule["family"]]
        p = panel._balanced(shifts)
        panel.check(p)
        result[common.digest(rule)] = p
    return result


def _summary(rows, case, controls):
    out = v1._quality(rows, case, controls)
    metric = out["metrics"]
    out["delta"] = {base: {name: metric["candidate"][name] - metric[base][name] for name in v1.METRICS}
                    for base in controls}
    return out


def _older_coefficients(vintages, recipe):
    frame = pd.concat([vintages[year][0] for year in ANCHOR_ARCHIVE_YEARS], ignore_index=True)
    base = np.concatenate([vintages[year][1] for year in ANCHOR_ARCHIVE_YEARS])
    panel = reference._panel(frame, base)
    measure = 1 / panel.sizes[panel.races] if recipe["focus"] == "field" else np.ones(len(frame))
    return reference.adjustment._fit(panel, reference._design(panel)[recipe["family"]], measure, recipe["penalty"])


def _run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, source = reference._paths(pins)
    v1._verified_release(v1.ROOT, release)
    _, fixed, frozen_coef = replay._recipe(pins)
    archive, _ = v1._dataset_rows(reference.DATA, source)
    historical = cards_source._historical_cards(source)
    hfile = v1._manifest_file(reference.DATA, source, "history.parquet")
    official = pd.read_parquet(hfile, columns=v1.KEYS + ["track_code", "jockey_id", "trainer_id"])
    official = official.loc[official.track_code.eq(3), v1.KEYS + ["jockey_id", "trainer_id"]]
    pins[str(hfile)] = common.file_sha(hfile)
    rules = _rules()
    store = ArtifactStore(output.resolve())
    reg = common.seal({
        "release_sha": release["release_sha"], "anchor": fixed["id"], "seen_source": pins,
        "keys": list(v1.KEYS), "person_ids": "Require card and actual official JRDB identities agree before crediting prior outcomes.",
        "candidates": rules, "selection": "2023 only; least worst relative loss vs frozen c7 within each family.",
        "target_market_prices_used": False, "history_start": 2009, "history_lag_days": v1.inputs.LAG_DAYS,
        "early_checks": list(OLDER), "early_fit_for_c7": list(ANCHOR_ARCHIVE_YEARS),
        "notes": "Past effects summarize official finishing categories minus contemporaneous OOF v1 prediction. Archive is reconstructed. Morning uses the signed pre-race cards, installed v1, and archived history only; the archive was ready before every cutoff. The later cohorts were used in earlier research and are not fresh prospective samples.",
    }, "registration_sha")
    store.write_json("registration.json", reg)
    vintage, ledgers = {}, []

    def annual(year):
        frame, p, _ = reference._historical(archive, release, evidence, year)
        cards = _targets(frame, historical)
        vintage[year] = frame, p, cards
        ledgers.append(_events(frame, p, cards, official))
        return frame, p, cards

    for year in range(2009, 2023):
        annual(year)
    dev, p, target = annual(2023)
    c7 = replay.apply_frozen_overlay(dev, p, frozen_coef, fixed["share"], fixed["family"])
    dev_book = pd.concat(ledgers, ignore_index=True)
    variants = _predict(dev_book, target, dev, c7, rules)
    layout = v1.labels._fast_layout(dev)
    base_loss = v1.labels._scores(c7, layout)
    dev_loss = {rid: v1.labels._scores(values, layout) for rid, values in variants.items()}

    def order(rule):
        rid = common.digest(rule)
        delta = [dev_loss[rid][m] / base_loss[m] - 1 for m in v1.METRICS]
        return max(delta), sum(delta), rid

    choice = [min((item for item in rules if item["family"] == name), key=order) for name in FAMILIES]
    distinct = len({hashlib.sha256(p.round(12).tobytes()).hexdigest() for p in variants.values()})
    selection = common.seal({
        "registration_sha": reg["registration_sha"], "rules": choice, "development_loss": dev_loss,
        "development_c7_loss": base_loss, "distinct_2023_predictions": distinct,
    }, "selection_sha")
    store.write_json("selection.json", selection)
    print(f"2023: {distinct}/{len(rules)} distinct; {len(choice)} frozen", flush=True)
    for year in reference.HOLDOUT_YEARS:
        annual(year)
    book = pd.concat(ledgers, ignore_index=True)
    reports, later, earlier = {}, [], []
    old_coef = _older_coefficients(vintage, fixed)
    for year in (*reference.HOLDOUT_YEARS, *OLDER):
        frame, values, target = vintage[year]
        coef = old_coef if year in OLDER else frozen_coef
        c7 = replay.apply_frozen_overlay(frame, values, coef, fixed["share"], fixed["family"])
        result = _predict(book, target, frame, c7, choice)
        baseline = {"v1": values, "c7": c7}
        reports[str(year)] = {k: _summary(frame, p, baseline) for k, p in result.items()}
        (earlier if year in OLDER else later).append((frame, baseline, result))

    def pooled(report):
        frame = pd.concat([item[0] for item in report], ignore_index=True)
        base = {k: np.concatenate([item[1][k] for item in report]) for k in ("v1", "c7")}
        return {k: _summary(frame, np.concatenate([item[2][k] for item in report]), base) for k in report[0][2]}

    reports["recent_pooled"] = pooled(later)
    reports["older_pooled"] = pooled(earlier)
    morning_file = v1.inputs.MORNING / "manifest.json"
    morning_manifest = v1._read(morning_file, "manifest_sha")
    common.require(common.file_sha(morning_file) == source["original_morning_manifest"]["sha256"],
                   "OBSTACLE_CONNECTION_MORNING_MANIFEST")
    morning_cards = v1.inputs._read(v1.inputs.MORNING, morning_manifest["files"]["features.parquet"])
    morning_cards = morning_cards.loc[morning_cards.track_code.eq(3) & morning_cards.entry_status.eq("started"), v1.KEYS + list(FIELDS)]
    morning, p = form._morning_inputs(folder, release, evidence, source)
    common.require(all(datetime.fromisoformat(source["archive_ready_at"]) <= datetime.fromisoformat(source["morning_form"][day]["cutoff"])
                       for day in morning.race_date.unique()), "OBSTACLE_CONNECTION_HISTORY_ARCHIVE_NOT_AVAILABLE")
    settlement_rows, settlement = replay._outcomes(source, pins)
    frame = morning.merge(settlement_rows, on=v1.KEYS, validate="one_to_one")
    common.require(frame.training_eligible.all() and len(frame) == len(morning) and frame.race_id.nunique() == 6,
                   "OBSTACLE_CONNECTION_MORNING_OFFICIAL_NOT_COMPLETE")
    target = _targets(frame, morning_cards)
    c7 = replay.apply_frozen_overlay(frame, p, frozen_coef, fixed["share"], fixed["family"])
    controls = {"v1": p, "c7": c7}
    reports["morning"] = {k: _summary(frame, values, controls) for k, values in _predict(book, target, frame, c7, choice).items()}
    morning_ref = replay.frozen.ROOT / "stable-obstacle-reliability-morning-replay-20261202-v1/report.json"
    expected = v1._read(morning_ref, "replay_sha")["all_six_fields"]["delta"]
    comparison = next(iter(reports["morning"].values()))["metrics"]
    common.require(all(abs(comparison["c7"][m] - comparison["v1"][m] - expected[m]) < 1e-12 for m in v1.METRICS),
                   "OBSTACLE_CONNECTION_MORNING_C7_REPLAY_CHANGED")
    path = store.write_json("report.json", common.seal({
        "selection_sha": selection["selection_sha"], "registration_sha": reg["registration_sha"],
        "morning_settlement_sha": settlement["manifest_sha"], "archive_evidence_rows": len(book),
        "archive_jockey_verified": int(book.jockey_id.notna().sum()), "archive_trainer_verified": int(book.trainer_id.notna().sum()),
        "distinct_2023_predictions": distinct, "reports": reports,
    }, "report_sha"))
    return path


def run(output):
    with threadpool_limits(limits=1):
        return _run(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
