"""Test odds-free obstacle features derived from prior official SED clocks and passing order."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as replay

ref, v1, common = replay.frozen, replay.baseline, replay.common
src = v1.inputs
OLD_FIT = tuple(range(2009, 2014))
OLD_CHECK = tuple(range(2015, 2018))
CORNERS = tuple(f"corner_{i}" for i in range(1, 5))
FIELDS = {f.name: f for f in src.LAYOUT.fields if f.name in ("finish_time", *CORNERS)}
FAMILIES = ("clock", "positions", "clock_positions", "clock_positions_form")
HALF_LIVES = (120, 365)
MIXES = (.25, .5, 1.)
PENALTY = .025


def decode_finishers(member, accepted):
    records, rejects, _ = src.split_records(member.raw, src.LAYOUT.data_length)
    common.require(not rejects, "OBSTACLE_CLOCK_SED_FRAMING")
    stamp = member.day.isoformat()
    matched = {}
    for number, _, raw in records:
        if raw[66:67] != b"3":
            continue
        race = src.race_id_from_key(raw[:8].decode("ascii"), file_year=member.day.year)
        horse = src.horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=member.day.year)
        key = race, horse, int(raw[8:10])
        if key not in accepted:
            continue
        common.require(key not in matched and raw[18:26] == member.day.strftime("%Y%m%d").encode(),
                       "OBSTACLE_CLOCK_SED_KEY")
        rank, distance, size, venue = accepted[key]
        clock = src.decode_field(raw, FIELDS["finish_time"], number)
        time = clock.total_seconds() if clock is not None else np.nan
        stations = [src.decode_field(raw, FIELDS[c], number) for c in CORNERS]
        positions = [1 - (pos - 1) / (size - 1) for pos in stations if pos is not None and 1 <= pos <= size]
        matched[key] = [stamp, race, horse, rank, distance, venue, time,
                        positions[0] if positions else np.nan,
                        positions[-1] if positions else np.nan,
                        positions[-1] - positions[0] if len(positions) >= 2 else np.nan]
    common.require(matched.keys() == accepted.keys(), "OBSTACLE_CLOCK_SED_FINISHERS_CHANGED")
    return list(matched.values())


def keys(rows):
    return {(row.race_id, row.horse_id, row.horse_number):
            (row.finish_order, row.distance, row.field_size, row.venue_code) for row in rows.itertuples()}


def enrich(records):
    frame = pd.DataFrame(records, columns=("race_date", "race_id", "horse_id", "rank", "distance", "venue",
                                           "seconds", "early", "late", "passing_gain"))
    seconds = frame.seconds.where(frame.seconds.between(140, 430))
    winner = seconds.where(frame["rank"].eq(1))
    by_race = winner.groupby(frame.race_id)
    reference = by_race.transform("min").where(by_race.transform("count").eq(1))
    clock_delta = seconds - reference
    gap = (clock_delta / (frame.distance / 1000)).where(clock_delta.ge(0))
    frame["clock_quality"] = np.exp(-gap / 3)
    return frame


def archive(dataset):
    h = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "history.parquet"))
    finished = h.loc[h.track_code.eq(3) & h.result_status.eq("finished")]
    inventory, proof = src.long_dataset._inventory(src.ROOT, src.ARCHIVE_START, src.ARCHIVE_END)
    refs = json.loads(v1._manifest_file(ref.DATA, dataset, "formal-sed-sources.json").read_bytes())
    sealed = {record["day"]: record["sha256"] for record in refs}
    records = []
    for stamp, rows in finished.groupby("race_date", sort=True):
        day = date.fromisoformat(stamp)
        [entry] = [r for r in inventory[day]["SED"] if r["sha256"] == sealed[stamp]]
        records.extend(decode_finishers(src.long_dataset._member(src.ROOT, entry, day), keys(rows)))
    common.require(len(records) == len(finished), "OBSTACLE_CLOCK_HISTORY_SIZE")
    return enrich(records), proof


def project(rows, history):
    animals = {horse: group.sort_values("race_date", kind="stable") for horse, group in history.groupby("horse_id")}
    output = np.zeros((len(rows), len(HALF_LIVES), 8))
    for i, row in enumerate(rows.itertuples(index=False)):
        prior = animals.get(row.horse_id)
        if prior is None:
            continue
        day = date.fromisoformat(row.race_date)
        prior = prior.loc[prior.race_date.le((day - timedelta(days=src.LAG_DAYS)).isoformat())].tail(5)
        if prior.empty:
            continue
        gaps = [(day - date.fromisoformat(stamp)).days for stamp in prior.race_date]
        vals = prior[["clock_quality", "early", "late", "passing_gain"]].to_numpy(float)
        observed = np.isfinite(vals)
        filled = np.where(observed, vals, 0.)
        same_venue = prior.venue.astype(float).eq(row.venue).to_numpy()
        route = np.maximum(1 - np.abs(prior.distance.to_numpy() - row.distance) / 700, 0.)
        for j, half_life in enumerate(HALF_LIVES):
            weights = np.exp2(-np.array(gaps) / half_life)
            coverage = weights @ observed
            # Neutral residual encoding of missing or poorly supported inputs.
            center = np.array([.48, .5, .5, 0.])
            scores = (weights @ (filled - observed * center)) / (coverage + .5)
            match = weights * (.3 + .7 * same_venue) * route * observed[:, 0]
            matched_clock = (match @ (filled[:, 0] - .48)) / (match.sum() + .5)
            output[i, j] = [*scores, min(1., coverage[0]), min(1., coverage[3]), matched_clock,
                            min(1., match.sum())]
    return output


def morning_features(rows, history, dataset):
    parts, receipts = [], {}
    for stamp, field in rows.groupby("race_date", sort=True):
        draw = dataset["morning_form"][stamp]
        cutoff = datetime.fromisoformat(draw["cutoff"])
        day = date.fromisoformat(stamp)
        common.require(datetime.fromisoformat(dataset["archive_ready_at"]) <= cutoff, "OBSTACLE_CLOCK_ARCHIVE_CUTOFF")
        members = src._recent_members(src.ROOT, day - timedelta(days=src.LAG_DAYS), cutoff)
        proofs = [src.morning.reference(member) for member in members]
        common.require(proofs == draw["formal_sed"], "OBSTACLE_CLOCK_MORNING_RECEIPTS")
        extension = []
        for member in members:
            official = src._history_frame(src.sed_history(member))
            finish = official.loc[official.track_code.eq(3) & official.result_status.eq("finished")]
            extension.extend(decode_finishers(member, keys(finish)))
        use = pd.concat([history, enrich(extension)], ignore_index=True) if extension else history
        parts.append(project(field, use))
        receipts[stamp] = proofs
    return np.concatenate(parts), receipts


def designs(panel, features, family):
    clock, early, late, gain, clock_seen, corner_seen, course_clock, course_seen = features.T
    matrix = {
        "clock": (clock, clock_seen, course_clock, course_seen),
        "positions": (early, late, gain, corner_seen),
        "clock_positions": (clock, clock_seen, course_clock, course_seen, early, late, gain, corner_seen),
        "clock_positions_form": (clock, clock_seen, course_clock, early, late, gain, corner_seen,
                                  clock * panel.rows.jump_top3_rate3.fillna(0).to_numpy(),
                                  clock_seen * panel.rows.flat_top3_rate3.fillna(0).to_numpy(),
                                  gain * clock, course_clock * course_seen),
    }[family]
    design = np.column_stack(matrix)
    race_mean = np.add.reduceat(design, panel.starts, axis=0) / panel.sizes[:, None]
    return design - race_mean[panel.races]


def concatenate(panels):
    return (pd.concat([row[0] for row in panels], ignore_index=True),
            np.concatenate([row[1] for row in panels]), np.concatenate([row[2] for row in panels]))


def coefficients(source, plans):
    rows, base, data = concatenate(source)
    panel = ref._panel(rows, base)
    weight = 1 / panel.sizes[panel.races]
    return {(index, fam): ref.adjustment._fit(panel, designs(panel, data[:, index], fam), weight, PENALTY)
            for index, fam in plans}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = ref._paths(pins)
    v1._verified_release(v1.ROOT, release)
    c7_report, rule, slopes = replay._recipe(pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    settings = [dict(half_life=index, family=fam, share=share) for index, fam, share in
                product(range(len(HALF_LIVES)), FAMILIES, MIXES)]
    reg = common.seal({"source_pins": pins, "cutoff_lag_days": src.LAG_DAYS, "trial_settings": settings,
                       "half_lives_days": HALF_LIVES, "penalty": PENALTY, "development_year": 2023,
                       "fit_years": list(ref.FIT_YEARS), "no_price_inputs": True,
                       "decision": "Choose each family minimum worst relative change vs c7 in 2023; older controls and slopes separately fit in 2009–13. Holdouts were previously seen by other studies."},
                      "registration_sha")
    store.write_json("registration.json", reg)
    clocks, history_proof = archive(dataset)
    x = project(rows, clocks)
    print(f"Built historical features from {len(clocks)} finishers", flush=True)

    def vintage(year):
        field, base, _ = ref._historical(rows, release, evidence, year)
        selector = rows.race_date.str[:4].eq(str(year))
        common.require(field[v1.KEYS].equals(rows.loc[selector, v1.KEYS].reset_index(drop=True)), "OBSTACLE_CLOCK_ROW_KEYS")
        return field, base, x[selector.to_numpy()]

    def c7(frame, p, coef):
        return replay.apply_frozen_overlay(frame, p, coef, rule["share"], rule["family"])

    def predict(item, coeff, c7_slopes, choices):
        field, base, values = item
        panel = ref._panel(field, base)
        anchor = c7(field, base, c7_slopes)
        overlay = ref.adjustment._anchor(panel, anchor)
        options = {}
        for case in choices:
            fam, i, a = (case[k] for k in ("family", "half_life", "share"))
            change = designs(panel, values[:, i], fam) @ coeff[i, fam]
            p = anchor + a * (overlay._balanced(change) - anchor)
            panel.check(p)
            options[common.digest(case)] = p
        return field, {"v1": base, "c7": anchor}, options

    fit = coefficients([vintage(y) for y in ref.FIT_YEARS], product(range(len(HALF_LIVES)), FAMILIES))
    dev, ctl, obs = predict(vintage(2023), fit, slopes, settings)
    labels = v1.labels._fast_layout(dev)
    losses = {k: v1.labels._scores(p, labels) for k, p in obs.items()}
    base_loss = v1.labels._scores(ctl["c7"], labels)

    def priority(case):
        k = common.digest(case)
        ds = [losses[k][m] / base_loss[m] - 1 for m in v1.METRICS]
        return max(ds), sum(ds), k

    chosen = [min((s for s in settings if s["family"] == group), key=priority) for group in FAMILIES]
    selection = common.seal({"registration_sha": reg["registration_sha"], "chosen": chosen,
                             "development_metrics": losses, "development_c7": base_loss}, "selection_sha")
    store.write_json("selection.json", selection)

    def score(item):
        field, control, preds = item
        return {key: v1._quality(field, p, control) for key, p in preds.items()}

    def pooled(items):
        return score((pd.concat([item[0] for item in items], ignore_index=True),
                      {k: np.concatenate([z[1][k] for z in items]) for k in ("v1", "c7")},
                      {k: np.concatenate([z[2][k] for z in items]) for k in items[0][2]}))

    recent = [predict(vintage(y), fit, slopes, chosen) for y in ref.HOLDOUT_YEARS]
    reports = {str(y): score(item) for y, item in zip(ref.HOLDOUT_YEARS, recent, strict=True)}
    for y, (field, controls, _) in zip(ref.HOLDOUT_YEARS, recent, strict=True):
        saved = c7_report["results"][str(y)]["trials"][replay.CANDIDATE]["prediction_sha"]
        actual = ref._score(ref._panel(field, controls["v1"]), controls["c7"])["prediction_sha"]
        common.require(actual == saved, "OBSTACLE_CLOCK_ARCHIVE_C7_DRIFT")
    reports["recent_pooled"] = pooled(recent)
    original = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    original = original.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True)
    model = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    p = v1._probabilities(model, original, spec)
    common.require(hashlib.sha256(p.tobytes()).hexdigest() == evidence["morning"]["original_morning"]["output_sha256"],
                   "OBSTACLE_CLOCK_MORNING_V1_DRIFT")
    mx, receipts = morning_features(original, clocks, dataset)
    outcome, supplement = replay._outcomes(dataset, pins)
    official = original.merge(outcome, on=v1.KEYS, how="left", validate="one_to_one", sort=False)
    common.require(official.training_eligible.all() and len(official) == 65, "OBSTACLE_CLOCK_MORNING_SETTLEMENT")
    morning = predict((official, p, mx), fit, slopes, chosen)
    reports["morning"] = score(morning)
    older_source = [vintage(y) for y in OLD_FIT]
    of, op, _ = concatenate(older_source)
    panel = ref._panel(of, op)
    older_slopes = ref.adjustment._fit(panel, ref._design(panel)[rule["family"]], 1 / panel.sizes[panel.races], rule["penalty"])
    older_fit = coefficients(older_source, ((s["half_life"], s["family"]) for s in chosen))
    older = [predict(vintage(y), older_fit, older_slopes, chosen) for y in OLD_CHECK]
    reports.update({str(y): score(z) for y, z in zip(OLD_CHECK, older, strict=True)})
    reports["older_pooled"] = pooled(older)
    delta = {scope: {key: {name: {m: z["metrics"]["candidate"][m] - z["metrics"][name][m] for m in v1.METRICS}
                           for name in ("v1", "c7")} for key, z in panel.items()} for scope, panel in reports.items()}
    return store.write_json("report.json", common.seal({"selection_sha": selection["selection_sha"], "trials": len(settings),
                            "proof": history_proof, "history_rows": len(clocks), "clock_quality_rows": int(clocks.clock_quality.notna().sum()),
                            "morning_clock_runners": int((mx[:, 0, 4] > 0).sum()), "morning_receipts": receipts,
                            "settlement_sha": supplement["manifest_sha"], "scores": reports, "delta": delta}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
