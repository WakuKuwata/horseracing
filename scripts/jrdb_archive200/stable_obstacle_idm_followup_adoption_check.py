"""Stress the three frozen obstacle follow-ups on their original morning cards."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_forecast as publisher
from . import stable_obstacle_idm_followup as study
from .stable_v7_residual_morning_parity import _morning_raw

v1, ref, clock, prod, common = study.v1, study.ref, study.clock, study.production, study.common
SOURCE = ref.ROOT / "stable-obstacle-idm-v2-followup-20261202-v2"
CASES = ("0769acd4f", "9d89bba01", "b4562f9ed")
LAGS = (0, 7, 14, 28, 56)


def configure(pins):
    registered = ref._read_input(SOURCE / "registration.json", "registration_sha", pins)
    choice = ref._read_input(SOURCE / "selection.json", "selection_sha", pins)
    report = ref._read_input(SOURCE / "report.json", "report_sha", pins)
    common.require(registered["registration_sha"] == choice["registration_sha"]
                   and choice["selection_sha"] == report["selection_sha"], "IDM_ADOPTION_RESEARCH_LINK")
    source = Path(study.__file__)
    study.replay._hashed(source, registered["source_pins"][str(source)], pins)
    picked = {common.digest(r): r for r in choice["chosen"] if common.digest(r).startswith(CASES)}
    common.require(len(picked) == len(CASES) and all(report["registered_candidates"][k] == r
                   for k, r in picked.items()), "IDM_ADOPTION_FROZEN_CASES")
    return registered, report, picked


def coefficients(rows, cards, comparison, history, parent, evidence, pins, rules):
    _, c7_rule, _ = study.replay._recipe(pins)
    attached = study.shared.attach(study.shared.attach(rows, cards), comparison)

    def fold(year, with_form=False):
        frame, p, _ = ref._historical(attached, parent, evidence, year)
        zeros = np.zeros((len(frame), len(clock.HALF_LIVES), 8))
        form = clock.project(frame, history) if with_form else zeros
        return study.Fold(frame, p, form, np.zeros((len(frame), 8)))

    earlier = study._fit_earlier_base(study._assemble([fold(y) for y in clock.OLD_FIT]), c7_rule)
    training = study._rebased(study._assemble([fold(y, with_form=True) for y in ref.FIT_YEARS]), earlier)
    panel = ref._panel(training.rows, training.probabilities)
    weight = 1 / panel.sizes[panel.races]
    design = {i: study._design(panel, training.clock[:, i], training.pedigree)
              for i in {r["clock_version"] for r in rules.values()}}
    return {k: ref.adjustment._fit(panel, design[r["clock_version"]][r["family"]], weight, r["penalty"])
            for k, r in rules.items()}


def forecast(rows, p, form, fitted, rules, guard=False):
    sizes = v1.ranking.race.sizes_from_ids(rows.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    panel = SimpleNamespace(rows=rows, p=p, sizes=sizes, starts=starts, races=np.repeat(np.arange(len(sizes)), sizes),
                            mass=np.diff(np.column_stack([np.zeros(len(p)), p, np.ones(len(p))]), axis=1),
                            rows_by_size={n: starts[sizes == n, None] + np.arange(n) for n in np.unique(sizes)})
    design = {i: study._design(panel, form[:, i], np.zeros((len(rows), 8)))
              for i in {r["clock_version"] for r in rules.values()}}
    output = {}
    for k, rule in rules.items():
        correction = study.replay.probe.Panel._balanced(panel, design[rule["clock_version"]][rule["family"]] @ fitted[k])
        adjusted = p + rule["share"] * (correction - p)
        if guard:
            cols = ["kyusha_index"] if rule["family"] == "kyi_stable" else list(study.KYI)
            valid = np.isfinite(rows[cols].to_numpy(float, na_value=np.nan)).all(axis=1)
            adjusted = np.where(np.logical_and.reduceat(valid, starts)[panel.races, None], adjusted, p)
        study.replay.probe.Panel.check(panel, adjusted)
        output[k] = adjusted
    return output


@threadpool_limits.wrap(limits=1)
def run(output):
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    registered, report, rules = configure(pins)
    base, folder, evidence, dataset = ref._paths(pins)
    released = ref._read_input(prod.release_path(v1.ROOT), "release_sha", pins)
    installed = ref._read_input(prod.serving.obstacle_idm_activation_path(v1.ROOT), "active_sha", pins)
    common.require(released["release_sha"] == registered["adopted_release_sha"] == installed["release_sha"]
                   and installed["active_sha"] == registered["activation_sha"], "IDM_ADOPTION_DEPLOYED_SOURCE")
    _, c7, idm = prod.verify_release(v1.ROOT, released)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    cards, morning_cards = study.shared.verified_cards(dataset, pins)
    comp = study._comparison_cards(dataset, pins)
    past_clocks, history_proof = clock.archive(dataset)
    fitted = coefficients(rows, cards, comp, past_clocks, base, evidence, pins, rules)

    native = dataset["original_morning_manifest"]
    path = study.replay._hashed(Path(native["path"]), native["sha256"], pins)
    manifest = publisher.rank._manifest(path, "jrdb-morning-dataset-v1")
    saved_path = v1._manifest_file(prod.release_path(v1.ROOT).parent, released, "morning-predictions.parquet")
    saved = pd.read_parquet(saved_path)
    original = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    days = sorted(original.race_date.unique())
    members = _morning_raw(manifest, days)
    history = pd.read_parquet(v1._manifest_file(folder, base, "history.parquet"))
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, base, "model.txt")))
    spec = common.read(v1._manifest_file(folder, base, "model-inputs.json"))
    parts = {lag: [] for lag in LAGS}
    source_days = {}
    for stamp in days:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest["days"][stamp]["cutoff"])
        raw = publisher.morning.build_features(day, members[stamp], cutoff)
        cards_on_day = raw.loc[raw.track_code.eq(3) & raw.entry_status.eq("started")].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        expected = morning_cards.loc[morning_cards.race_date.eq(stamp)].sort_values(
            ["race_date", "race_id", "horse_number"], kind="stable"
        ).reset_index(drop=True)
        cols = [*v1.KEYS, "idm", *study.KYI]
        pd.testing.assert_frame_equal(cards_on_day[cols], expected[cols], check_exact=True)
        available, receipts = v1.inputs.production_history(
            v1.ROOT, day, cutoff, history, archive_ready_at=datetime.fromisoformat(base["archive_ready_at"]),
        )
        native_members = clock.src._recent_members(v1.ROOT, day - timedelta(days=clock.src.LAG_DAYS), cutoff)
        common.require(receipts == dataset["morning_form"][stamp]["formal_sed"]
                       == [clock.src.morning.reference(x) for x in native_members], "IDM_ADOPTION_FORMAL_RECEIPT")
        added = []
        for member in native_members:
            ledger = clock.src._history_frame(clock.src.sed_history(member))
            finishers = ledger.loc[ledger.track_code.eq(3) & ledger.result_status.eq("finished")]
            added.extend(clock.decode_finishers(member, clock.keys(finishers)))
        times = pd.concat([past_clocks, clock.enrich(added)], ignore_index=True) if added else past_clocks
        source_days[stamp] = {"cutoff": cutoff.isoformat(), "signed_formal_members": len(receipts),
                             "raw_index_coverage": {k: int(cards_on_day[k].notna().sum()) for k in study.KYI}}
        for lag in LAGS:
            until = (day - timedelta(days=v1.inputs.LAG_DAYS + lag)).isoformat()
            projected = v1.inputs.project(cards_on_day, available.loc[available.race_date.le(until)])
            frame = study.shared.attach(projected, cards_on_day[cols])
            form = clock.project(frame, times.loc[times.race_date.le(until)])
            p, fallback = prod.apply(frame, v1._probabilities(model, frame, spec), frame.idm, c7, idm)
            common.require(not fallback, "IDM_ADOPTION_BASE_FALLBACK")
            parts[lag].append((frame, p, form))

    def combine(items):
        return (pd.concat([x[0] for x in items], ignore_index=True),
                np.concatenate([x[1] for x in items]), np.concatenate([x[2] for x in items]))

    reference, baseline, form = combine(parts[0])
    pd.testing.assert_frame_equal(reference[v1.KEYS], saved[v1.KEYS], check_exact=True)
    np.testing.assert_array_equal(baseline, saved[[f"candidate_{x}" for x in v1.serving.PROBABILITIES]].to_numpy(float))
    promised = {}
    for lag, items in parts.items():
        frame, p, x = combine(items)
        promised[str(lag)] = frame, p, forecast(frame, p, x, fitted, rules)
    for field in study.KYI:
        malformed = reference.copy()
        malformed.loc[malformed.groupby("race_id").head(1).index, field] = np.nan
        guarded = forecast(malformed, baseline, form, fitted, rules, guard=True)
        for k, rule in rules.items():
            if field == "kyusha_index" or rule["family"] != "kyi_stable":
                np.testing.assert_array_equal(guarded[k], baseline)
        promised[f"missing_{field}"] = malformed, baseline, guarded

    official, settlement = study.replay._outcomes(dataset, pins)
    common.require(settlement["manifest_sha"] == report["settlement_sha"], "IDM_ADOPTION_SETTLEMENT_CHANGED")
    result = {}
    for scenario, (frame, p, candidates) in promised.items():
        matched = frame.merge(official, on=v1.KEYS, validate="one_to_one")
        common.require(matched[v1.KEYS].equals(frame[v1.KEYS]) and matched.training_eligible.all()
                       and len(matched) == 65 and matched.race_id.nunique() == 6, "IDM_ADOPTION_ROSTER")
        quality = study._evaluate(study.Fold(matched, p, form, np.empty((len(frame), 8))), candidates)
        for k, readout in quality.items():
            if scenario == "0":
                expected = report["reports"]["morning"][k]["metrics"]
                for model_name, scores in expected.items():
                    np.testing.assert_allclose([readout["metrics"][model_name][m] for m in v1.METRICS],
                                               [scores[m] for m in v1.METRICS], rtol=0, atol=1e-12)
            readout["deltas"] = {m: readout["metrics"]["candidate"][m] - readout["metrics"]["adopted_idm_v2"][m]
                                 for m in v1.METRICS}
            excluded_days = {}
            for stamp in days:
                keep = matched.race_date.ne(stamp).to_numpy()
                still = v1._quality(matched.loc[keep].reset_index(drop=True), candidates[k][keep], {"v2": p[keep]})
                excluded_days[stamp] = {m: still["metrics"]["candidate"][m] - still["metrics"]["v2"][m]
                                         for m in v1.METRICS}
            readout["exclude_one_day"] = excluded_days
        result[scenario] = quality

    store = ArtifactStore(output.resolve())
    return store.write_json("report.json", common.seal({
        "scope": "Original six saved morning races; no new independent outcomes. Positive extra lags trim both v2 and trial SED histories. Missing required KYI fields use v2 for the whole race.",
        "v2_release_sha": released["release_sha"], "research_sha": report["report_sha"], "rules": rules,
        "source_days": source_days, "clock_proof": history_proof, "pinned_inputs": pins,
        "same_day_odds_used": False, "settlement_sha": settlement["manifest_sha"], "results": result,
    }, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
