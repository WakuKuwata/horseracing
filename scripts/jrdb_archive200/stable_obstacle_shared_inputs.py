"""Test transferable JRDB KYI IDM and UKC bloodline features in the obstacle model."""

from __future__ import annotations

import argparse
import hashlib
from datetime import date, datetime
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_reliability_morning_replay as replay

ref, v1, common = replay.frozen, replay.baseline, replay.common
KEYS = v1.KEYS
LINES = ("sire_line", "damsire_line")
INPUTS = ("idm", *LINES)
AM_ONLY = ("jockey_index", "info_index", "sogo_index", "chokyo_index", "kyusha_index",
           "cha_workout_days_ago", "cha_workout_index", "cyb_workout_index", "cyb_finish_index")
FAMILIES = ("idm", "sire", "pedigree", "idm_pedigree", "idm_pedigree_by_exposure")
SHARES = (.125, .25, .5, 1.)
DECAY_DAYS, SHRINK = 730, 40.


def verified_cards(dataset, pins):
    columns = [*KEYS, "track_code", "entry_status", *INPUTS]
    archive = dataset["original_long_manifest"]
    path = replay._hashed(Path(archive["path"]), archive["sha256"], pins)
    manifest = v1._read(path, "manifest_sha")
    parts = []
    for year, data in sorted(manifest["years"].items()):
        entry = data["files"]["features"]
        f = replay._hashed(path.parent / entry["path"], entry["sha256"], pins)
        frame = pd.read_parquet(f, columns=columns)
        part = frame.loc[frame.track_code.eq(3) & frame.entry_status.eq("started"), [*KEYS, *INPUTS]]
        common.require(part.race_date.str.startswith(year).all(), "OBSTACLE_SHARED_YEAR_KEYS")
        parts.append(part)
    am = dataset["original_morning_manifest"]
    path = replay._hashed(Path(am["path"]), am["sha256"], pins)
    morning = v1._read(path, "manifest_sha")
    entry = morning["files"]["features.parquet"]
    frame = pd.read_parquet(replay._hashed(path.parent / entry["path"], entry["sha256"], pins),
                            columns=[*columns, *AM_ONLY])
    am_cards = frame.loc[frame.track_code.eq(3) & frame.entry_status.eq("started"), [*KEYS, *INPUTS, *AM_ONLY]]
    for stamp, row in dataset["morning_form"].items():
        cutoff = datetime.fromisoformat(row["cutoff"])
        common.require(cutoff.isoformat() == datetime.fromisoformat(morning["days"][stamp]["cutoff"]).isoformat()
                       and datetime.fromisoformat(dataset["archive_ready_at"]) <= cutoff,
                       "OBSTACLE_SHARED_CUTOFF_CHANGED")
    return pd.concat(parts, ignore_index=True), am_cards


def attach(rows, cards):
    matched = rows.merge(cards.assign(found=True), on=KEYS, how="left", validate="one_to_one", sort=False)
    common.require(matched.found.all() and matched[KEYS].equals(rows[KEYS]), "OBSTACLE_SHARED_CARD_KEYS")
    return matched.drop(columns="found")


def group_stats(table, key, day):
    value = table.get(key)
    return value[1] * np.exp2((value[0] - day) / DECAY_DAYS) if value is not None else np.zeros(4)


def pedigrees(history, targets):
    order = history.finish_order.to_numpy(float, na_value=np.nan)
    obs = np.column_stack([order == 1, order <= 2, order <= 3])
    residuals = obs - np.arange(1, 4) / history.field_size.to_numpy(float)[:, None]
    updates = np.column_stack([np.ones(len(history)), residuals])
    dates = np.array([date.fromisoformat(x).toordinal() for x in history.race_date])
    common.require((np.diff(dates) >= 0).all(), "OBSTACLE_SHARED_HISTORY_ORDER")
    history_lines = history[list(LINES)].fillna("").to_numpy()
    horses = history.horse_id.to_numpy()
    states, horse_state = [{}, {}], [{}, {}]
    result = np.zeros((len(targets), 8))
    index = 0
    for day_str, group in targets.groupby("race_date", sort=True):
        day = date.fromisoformat(day_str).toordinal()
        while index < len(history) and dates[index] <= day - v1.inputs.LAG_DAYS:
            h, when = horses[index], dates[index]
            for j, line in enumerate(history_lines[index]):
                if line and line != "0000":
                    for store, key in ((states[j], line), (horse_state[j], (line, h))):
                        store[key] = when, group_stats(store, key, when) + updates[index]
            index += 1
        for row in group.itertuples():
            for j, name in enumerate(LINES):
                line = getattr(row, name)
                if pd.isna(line) or line in ("", "0000"):
                    continue
                totals = group_stats(states[j], line, day) - group_stats(horse_state[j], (line, row.horse_id), day)
                count = max(0., totals[0])
                result[row.Index, 4 * j:4 * (j + 1)] = np.r_[totals[1:] / (count + SHRINK), count / (count + SHRINK)]
    return result


def design(panel, families, family):
    raw = panel.rows.idm.to_numpy(float, na_value=np.nan)
    known = np.isfinite(raw) & (raw > 0)
    count = np.add.reduceat(known, panel.starts)
    mean = np.add.reduceat(np.where(known, raw, 0.), panel.starts) / np.maximum(count, 1)
    relative = np.where(known, np.clip((raw - mean[panel.races]) / 4, -4, 4), 0.)
    ranks = pd.Series(raw).where(known).groupby(panel.races).rank(pct=True).fillna(.5).to_numpy() - .5
    idm = np.column_stack([relative, ranks, known])
    sparse = panel.rows.jump_starts.fillna(0).le(2).to_numpy(float)
    by_family = {
        "idm": idm, "sire": families[:, :4], "pedigree": families,
        "idm_pedigree": np.column_stack([idm, families]),
        "idm_pedigree_by_exposure": np.column_stack([idm, families, idm * sparse[:, None], families * sparse[:, None]]),
    }
    x = by_family[family]
    return x - (np.add.reduceat(x, panel.starts, axis=0) / panel.sizes[:, None])[panel.races]


def coverage(rows):
    idm_range = rows.groupby("race_id").idm.agg(lambda x: x.max() - x.min())
    return {"races": int(rows.race_id.nunique()), "rows": len(rows), "idm_varying_fields": int(idm_range.gt(0).sum()),
            "idm_positive": int(rows.idm.gt(0).sum()),
            "source_presence": {key: int(rows[key].notna().sum()) for key in (*INPUTS, *AM_ONLY) if key in rows},
            "value_count": {key: int(rows[key].nunique()) for key in INPUTS}}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    release, folder, evidence, dataset = ref._paths(pins)
    v1._verified_release(v1.ROOT, release)
    previous, rule, slopes = replay._recipe(pins)
    cards, am_cards = verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = attach(rows, cards)
    original = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, "morning-features.parquet"))
    original = attach(original.sort_values(["race_date", "race_id", "horse_number"]).reset_index(drop=True), am_cards)
    settings = [dict(family=f, share=s) for f, s in product(FAMILIES, SHARES)]
    registration = common.seal({"source_pins": pins, "settings": settings, "odds_inputs": [],
                               "pedigree_history_lag_days": v1.inputs.LAG_DAYS,
                               "history_half_life_days": DECAY_DAYS, "pedigree_shrink_runners": SHRINK,
                               "fit_years": list(ref.FIT_YEARS), "selection_year": 2023,
                               "coverage": {"archive": coverage(rows), "morning": coverage(original)},
                               "scope": "Historical KYI/UKC are reconstructed. Morning uses the actual signed originals. Pedigree estimates use completed archive races through D−7, excluding each target horse's own starts. No post-archive charts used for pedigree. Additional KYI and training data lack corresponding historical modeled columns for this analysis."},
                              "registration_sha")
    store.write_json("registration.json", registration)
    attributes = pedigrees(rows, rows)
    am_attributes = pedigrees(rows, original)

    def annual(year):
        subset, p, _ = ref._historical(rows, release, evidence, year)
        match = rows.race_date.str[:4].eq(str(year)).to_numpy(bool)
        common.require(subset[KEYS].equals(rows.loc[match, KEYS].reset_index(drop=True)), "OBSTACLE_SHARED_VINTAGE_KEYS")
        return subset, p, attributes[match]

    fit = [annual(y) for y in ref.FIT_YEARS]
    panel = ref._panel(pd.concat([p[0] for p in fit], ignore_index=True), np.concatenate([p[1] for p in fit]))
    x = np.concatenate([p[2] for p in fit])
    weight = 1 / panel.sizes[panel.races]
    coef = {f: ref.adjustment._fit(panel, design(panel, x, f), weight, .025) for f in FAMILIES}

    def predictions(item, choices):
        frame, p, attrs = item
        context = ref._panel(frame, p)
        c7 = replay.apply_frozen_overlay(frame, p, slopes, rule["share"], rule["family"])
        anchor = ref.adjustment._anchor(context, c7)
        values = {f: anchor._balanced(design(context, attrs, f) @ coef[f]) for f in {r["family"] for r in choices}}
        trial = {common.digest(z): c7 + z["share"] * (values[z["family"]] - c7) for z in choices}
        for cand in trial.values():
            anchor.check(cand)
        return frame, {"v1": p, "c7": c7}, trial

    dev, base, trials = predictions(annual(2023), settings)
    layout = v1.labels._fast_layout(dev)
    losses, control = {k: v1.labels._scores(p, layout) for k, p in trials.items()}, v1.labels._scores(base["c7"], layout)

    def priority(case):
        rel = [losses[common.digest(case)][n] / control[n] - 1 for n in v1.METRICS]
        return max(rel), sum(rel), common.digest(case)

    chosen = [min((x for x in settings if x["family"] == f), key=priority) for f in FAMILIES]
    selection = common.seal({"registration_sha": registration["registration_sha"], "chosen": chosen,
                             "dev_losses": losses, "dev_c7": control}, "selection_sha")
    store.write_json("selection.json", selection)

    def evaluate(item):
        frame, baselines, candidates = item
        return {key: v1._quality(frame, p, baselines) for key, p in candidates.items()}

    holdouts = [predictions(annual(y), chosen) for y in ref.HOLDOUT_YEARS]
    reports = {}
    for year, item in zip(ref.HOLDOUT_YEARS, holdouts, strict=True):
        frame, ctl, _ = item
        actual = ref._score(ref._panel(frame, ctl["v1"]), ctl["c7"])["prediction_sha"]
        expected = previous["results"][str(year)]["trials"][replay.CANDIDATE]["prediction_sha"]
        common.require(actual == expected, "OBSTACLE_SHARED_HOLDOUT_C7_CHANGED")
        reports[str(year)] = evaluate(item)
    reports["recent_pooled"] = evaluate((pd.concat([x[0] for x in holdouts], ignore_index=True),
                                         {k: np.concatenate([x[1][k] for x in holdouts]) for k in ("v1", "c7")},
                                         {k: np.concatenate([x[2][k] for x in holdouts]) for k in holdouts[0][2]}))
    booster = lgb.Booster(model_file=str(v1._manifest_file(folder, release, "model.txt")))
    spec = common.read(v1._manifest_file(folder, release, "model-inputs.json"))
    p = v1._probabilities(booster, original, spec)
    common.require(hashlib.sha256(p.tobytes()).hexdigest() == evidence["morning"]["original_morning"]["output_sha256"],
                   "OBSTACLE_SHARED_AM_V1_CHANGED")
    outcomes, supplement = replay._outcomes(dataset, pins)
    am = original.merge(outcomes, on=KEYS, validate="one_to_one", sort=False)
    common.require(am.training_eligible.all() and len(am) == 65, "OBSTACLE_SHARED_AM_LABELS")
    reports["morning"] = evaluate(predictions((am, p, am_attributes), chosen))
    differences = {sample: {case: {base: {m: detail["metrics"]["candidate"][m] - detail["metrics"][base][m] for m in v1.METRICS}
                                   for base in ("v1", "c7")} for case, detail in cases.items()}
                   for sample, cases in reports.items()}
    return store.write_json("report.json", common.seal({"selection_sha": selection["selection_sha"],
                                                        "trials": len(settings), "coverage": registration["coverage"],
                                                        "settlement_sha": supplement["manifest_sha"],
                                                        "reports": reports, "delta": differences}, "report_sha"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(run(parser.parse_args().output))
