"""Compare non-market ability features without using current-race JRA odds."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_scrape.jrdb.decode import decode_field, split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout.sed import LAYOUT
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id

from scripts.jrdb_morning184.common import file_sha, seal

from . import long_dataset, morning_dataset
from . import morning_model as rank
from . import odds_ablation as odds

LAG = odds.MIN_LAG_DAYS
KEYS = rank.KEYS
RAW_FIELDS = (
    "distance",
    "track_code",
    "finish_order",
    "abnormal_code",
    "finish_time",
    "first_3f",
    "last_3f",
    "corner_1",
    "corner_2",
    "corner_3",
    "corner_4",
    "jockey_code",
    "trainer_code",
)
FORM_METRICS = (
    "finish_frac",
    "time_gap_km",
    "last3f_frac",
    "first3f_frac",
    "early_pos_frac",
    "finish_gain_frac",
)
PERFORMANCE = [
    *(
        f"form_{field}_{summary}"
        for field in FORM_METRICS
        for summary in ("last", "mean3")
    ),
    "form_last_distance_gap",
    "form_last_same_surface",
    "form_surface_top3_mean3",
    "form_surface_starts",
]
PEOPLE = ("jockey", "trainer")
HORIZONS = (90, 365)
HUMAN_METRICS = ("starts", "win_rate", "top2_rate", "top3_rate")
HUMANS = [
    f"{role}_{window}d_{field}"
    for role in PEOPLE
    for window in HORIZONS
    for field in HUMAN_METRICS
]
GROUPS = {k: odds.GROUPS[k] for k in ("H", "K")} | {"F": PERFORMANCE, "C": HUMANS}
ARMS = {
    "".join(flags) or "base": [f for flag in flags for f in GROUPS[flag]]
    for n in range(5)
    for flags in itertools.combinations(GROUPS, n)
}
ROUNDS = odds.ROUNDS


def sed_results(root):
    inventory, proof = long_dataset._inventory(
        root, dt.date(2007, 1, 1), dt.date(2026, 11, 8)
    )
    fields = {f.name: f for f in LAYOUT.fields}
    rows, sources = [], []
    for day, kinds in sorted(inventory.items()):
        sources_today = kinds.get("SED", [])
        rank.require(len(sources_today) == 1, "FORMAL_SED_MUST_BE_UNAMBIGUOUS")
        ref = sources_today[0]
        rank.require(ref["variant"] == "archive", "ARCHIVE_SED_REQUIRED")
        member = long_dataset._member(root, ref, day)
        if not morning_dataset.has_formal_details(member):
            continue
        records, rejected, _ = split_records(member.raw, LAYOUT.data_length)
        rank.require(not rejected, "FORM_SED_FRAMING_FAILED")
        calendar = day.isoformat()
        for line, _, raw in records:
            rid = race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            rank.require(
                raw[18:26] == day.strftime("%Y%m%d").encode(), "SED_FORM_DAY_DIFFERS"
            )
            horse = horse_id_from_blood_no(
                raw[10:18].decode("ascii"), race_year=day.year
            )
            values = [decode_field(raw, fields[name], line) for name in RAW_FIELDS]
            rows.append((calendar, rid, horse, int(raw[8:10]), *values))
        sources.append(
            {"day": calendar, "sha256": ref["sha256"], "fetched_at": ref["fetched_at"]}
        )
    data = pd.DataFrame(rows, columns=KEYS + list(RAW_FIELDS))
    rank.require(not data.duplicated(KEYS).any(), "DUPLICATE_FORM_SED_KEYS")
    for col in set(RAW_FIELDS) - {"jockey_code", "trainer_code", "finish_time"}:
        data[col] = pd.to_numeric(data[col])
    for role in PEOPLE:
        data[f"{role}_id"] = [
            native_person_id(role, code) for code in data.pop(f"{role}_code")
        ]
    data["finish_time"] = pd.to_timedelta(data["finish_time"]).dt.total_seconds()
    started = data.abnormal_code.isin([0, 3, 4, 5, 6]) | (
        data.abnormal_code.isna() & data.finish_order.gt(0)
    )
    data = data.loc[started & data.track_code.isin([1, 2])].copy()
    finished = ~data.abnormal_code.isin([3, 4]) & data.finish_order.gt(0)
    data["finish_order"] = data.finish_order.where(finished)
    data["win"] = data.finish_order.eq(1)
    data["top2"] = data.finish_order.le(2)
    data["top3"] = data.finish_order.le(3)
    return data, proof, sources


def _rolling(frame, by, cols):
    return (
        frame.groupby(by, sort=False)[cols]
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(list(range(len(by))))
        .reindex(frame.index)
    )


def form_history(results):
    f = results.sort_values(["race_date", "race_id", "horse_number"]).reset_index(
        drop=True
    )
    rank.require(
        not f.duplicated(["race_date", "horse_id"]).any(), "FORM_HORSE_DAY_DUPLICATED"
    )
    field = f.groupby("race_id", sort=False).horse_id.transform("size")
    denominator = (field - 1).where(field >= 2)
    f["finish_frac"] = (f.finish_order - 1) / denominator
    clock = f.finish_time.where(f.finish_order.notna() & f.finish_time.gt(0))
    f["time_gap_km"] = (clock - clock.groupby(f.race_id).transform("min")) / (
        f.distance.where(f.distance.gt(0)) / 1000
    )
    for name in ("first3f", "last3f"):
        split = f[name.replace("3f", "_3f")]
        valid = split.gt(0) & f.finish_order.notna()
        valid &= valid.groupby(f.race_id, sort=False).transform("all")
        f[name + "_frac"] = (
            split.where(valid).groupby(f.race_id).rank() - 1
        ) / denominator
    corners = f[["corner_1", "corner_2", "corner_3", "corner_4"]].astype(float)
    corners = corners.where(corners.ge(1) & corners.le(field, axis=0))
    f["early_pos_frac"] = (corners.corner_1 - 1) / denominator
    f["finish_gain_frac"] = (
        corners.ffill(axis=1).iloc[:, -1] - f.finish_order
    ) / denominator
    f["effective_on"] = pd.to_datetime(f.race_date) + pd.Timedelta(days=LAG)
    means = _rolling(f, ["horse_id"], list(FORM_METRICS))
    for name in FORM_METRICS:
        f[f"form_{name}_last"] = f[name]
        f[f"form_{name}_mean3"] = means[name]
    f["form_surface_top3_mean3"] = _rolling(f, ["horse_id", "track_code"], ["top3"])[
        "top3"
    ]
    f["form_surface_starts"] = (
        f.groupby(["horse_id", "track_code"], sort=False).cumcount() + 1
    )
    overall = f[
        [
            "horse_id",
            "effective_on",
            "track_code",
            "distance",
            *[
                c
                for c in PERFORMANCE
                if c.endswith(("_last", "_mean3")) and not c.startswith("form_surface")
            ],
        ]
    ].rename(columns={"track_code": "prior_surface", "distance": "prior_distance"})
    specific = f[
        [
            "horse_id",
            "effective_on",
            "track_code",
            "form_surface_top3_mean3",
            "form_surface_starts",
        ]
    ]
    return overall, specific


def _asof(query, facts, keys, days):
    fields = [c for c in facts if c not in {*keys, "effective_on"}]
    target = query[keys].copy()
    prior = facts.copy()
    for key in keys:
        target[key] = target[key].astype("string")
        prior[key] = prior[key].astype("string")
    target["effective_on"] = days
    target["_row"] = np.arange(len(target))
    selected = pd.merge_asof(
        target.dropna(subset=keys).sort_values("effective_on"),
        prior.dropna(subset=keys).sort_values("effective_on"),
        on="effective_on",
        by=keys,
        direction="backward",
    ).set_index("_row")
    return selected[fields].reindex(np.arange(len(target))).set_axis(query.index)


def attach_form(rows, overall, specific):
    dates = pd.to_datetime(rows.race_date)
    attached = _asof(rows, overall, ["horse_id"], dates)
    by_surface = _asof(rows, specific, ["horse_id", "track_code"], dates)
    attached["form_last_distance_gap"] = (
        rows.distance - attached.pop("prior_distance")
    ).abs()
    prior = attached.pop("prior_surface")
    attached["form_last_same_surface"] = (
        prior.eq(rows.track_code).astype(float).where(prior.notna())
    )
    return pd.concat([rows, attached, by_surface], axis=1)


def human_history(results, role):
    key = role + "_id"
    counts = (
        results.dropna(subset=[key])
        .groupby([key, "race_date"], sort=True)
        .agg(
            starts=("horse_id", "size"),
            wins=("win", "sum"),
            top2=("top2", "sum"),
            top3=("top3", "sum"),
        )
        .reset_index()
    )
    for col in ("starts", "wins", "top2", "top3"):
        counts[col] = counts.groupby(key, sort=False)[col].cumsum()
    return counts.drop(columns="race_date").assign(
        effective_on=pd.to_datetime(counts.race_date) + pd.Timedelta(days=LAG)
    )


def attach_humans(rows, histories):
    dates = pd.to_datetime(rows.race_date)
    extras = {}
    for role, history in histories.items():
        key = role + "_id"
        end = _asof(rows, history, [key], dates).fillna(0)
        for window in HORIZONS:
            # The window [target-window, target-7] is inclusive.
            before = _asof(
                rows, history, [key], dates - pd.Timedelta(days=window - LAG + 1)
            ).fillna(0)
            diff = end - before
            denom = diff.starts.where(diff.starts.gt(0))
            extras[f"{role}_{window}d_starts"] = diff.starts.where(rows[key].notna())
            for label in ("wins", "top2", "top3"):
                name = "win" if label == "wins" else label
                extras[f"{role}_{window}d_{name}_rate"] = diff[label] / denom
    return rows.assign(**extras)


def _reference(frame, comparison):
    ref = frame.merge(comparison, on=KEYS, how="left", validate="one_to_one")
    for col, name in (("kijun_odds", "ref_win"), ("kijun_place_odds", "ref_place")):
        ref[name] = odds._log_share(ref.pop(col), ref.race_id)
    return ref


def prepare(long_path, morning_path, prices_path, output):
    store = ArtifactStore(output)
    manifest = rank._manifest(long_path, "jrdb-long-dataset-v1")
    prices = odds._open_inputs(prices_path)
    raw, proof, sed = sed_results(morning_dataset.ROOT)
    rank.require(
        proof["sha256"] == prices["source_inventory"]["sha256"],
        "ODDS_HISTORY_SCOPE_DIFFERS",
    )
    old_odds = rank._read(prices_path, prices["files"]["history"], None)
    overall, specific = form_history(raw)
    people = {role: human_history(raw, role) for role in PEOPLE}
    all_rows = []
    for year, record in sorted(manifest["years"].items()):
        if int(year) < odds.TRAIN_START:
            continue
        base = rank._frame(long_path, record["files"])
        ref = rank._read(
            long_path,
            record["files"]["comparison"],
            KEYS + ["kijun_odds", "kijun_place_odds"],
        )
        all_rows.append(_reference(base, ref))
    base = pd.concat(all_rows, ignore_index=True)
    observed = rank.read_observed(morning_path)
    observed_manifest = rank._manifest(morning_path, "jrdb-morning-dataset-v1")
    prior_proof = observed_manifest["verified_archive_history"]
    rank.require(
        prior_proof["sha256"] == proof["sha256"], "OBSERVED_HISTORY_SCOPE_DIFFERS"
    )
    ready_at = dt.datetime.fromisoformat(prior_proof["verified_at"])
    cutoff = min(
        dt.datetime.fromisoformat(v["cutoff"])
        for v in observed_manifest["days"].values()
    )
    rank.require(
        max([ready_at, *(dt.datetime.fromisoformat(r["fetched_at"]) for r in sed)])
        <= cutoff,
        "FORM_SOURCE_ARRIVED_AFTER_OBSERVED_CUTOFF",
    )
    observed_ref = rank._read(
        morning_path,
        observed_manifest["files"]["features.parquet"],
        KEYS + ["kijun_odds", "kijun_place_odds"],
    )
    observed = _reference(observed, observed_ref)
    files, counts = {}, {}
    for name, rows in (("historical", base), ("observed", observed)):
        result = odds._join_history(rows, old_odds)
        result = attach_form(result, overall, specific)
        result = attach_humans(result, people)
        rank.require(
            np.array_equal(rows[KEYS].to_numpy(dtype=str), result[KEYS].to_numpy(dtype=str)),
            "ABILITY_KEYS_CHANGED",
        )
        p = store.write_parquet(f"{name}.parquet", result)
        files[name] = {"path": p.name, "sha256": file_sha(p)}
        counts[name] = {
            "races": int(result.race_id.nunique()),
            "rows": len(result),
            "columns_present": {
                c: int(result[c].notna().sum())
                for group in GROUPS.values()
                for c in group
            },
        }
    time_ref = store.write_json("sed-sources.json", sed)
    return store.write_json(
        "inputs.json",
        seal(
            {
                "files": files,
                "counts": counts,
                "odds_scope": "past and KYI reference only",
                "source_inventory": proof,
                "sed_sources_sha256": file_sha(time_ref),
                "observed_known_by": ready_at.isoformat(),
                "minimum_lag_days": LAG,
                "excluded_by_current_odds_or_post_time": 0,
                "long_sha256": file_sha(long_path),
                "morning_sha256": file_sha(morning_path),
                "past_market_sha256": file_sha(prices_path),
            },
            "inputs_sha",
        ),
    )


def _fit(inputs, output, year, arm):
    store = ArtifactStore(output / str(year) / arm)
    source = odds._open_inputs(inputs)
    numeric = rank.NUMERIC + ARMS[arm]
    cols = KEYS + rank.FEATURES + ARMS[arm] + rank.LABELS
    historical = rank._read(
        inputs,
        source["files"]["historical"],
        cols + ["place", "place_training_eligible"],
    )
    years = historical.race_date.str[:4].astype(int)
    train = historical.loc[years.lt(year - 1)].reset_index(drop=True)
    calibration = historical.loc[years.eq(year - 1)].reset_index(drop=True)
    held = historical.loc[years.eq(year)].reset_index(drop=True)
    maps, vocabulary = category_maps(train, rank.CATEGORICAL)
    spec = {
        "numeric": numeric,
        "categorical": rank.CATEGORICAL,
        "cat_maps": maps,
        "observed_categories": vocabulary,
        "temperature": 1.0,
    }
    y, objective = rank.top_three_objective(train)
    model_input = lgb.Dataset(
        design_matrix(train, spec),
        label=y,
        feature_name=numeric + rank.CATEGORICAL,
        categorical_feature=rank.CATEGORICAL,
    )
    model = lgb.train(
        {**rank.PARAMS, "objective": objective}, model_input, num_boost_round=ROUNDS
    )
    cal_raw = model.predict(
        design_matrix(calibration, spec), raw_score=True, num_threads=1
    )
    spec["temperature"], _ = rank._calibrate(cal_raw, calibration)
    model_file = store.write_bytes("model.txt", model.model_to_string().encode())
    reloaded = lgb.Booster(model_file=str(model_file))

    def predict(frame, name):
        matrix = design_matrix(frame, spec)
        raw = model.predict(matrix, raw_score=True, num_threads=1)
        rank.require(
            np.array_equal(
                raw, reloaded.predict(matrix, raw_score=True, num_threads=1)
            ),
            "ABILITY_MODEL_REPLAY_DIFFERS",
        )
        values = odds.marginals(
            raw / spec["temperature"], odds.sizes_from_ids(frame.race_id.to_numpy())
        )
        prediction = pd.concat(
            [frame[KEYS], pd.DataFrame(values, columns=rank.PREDICTIONS)], axis=1
        )
        digest = file_sha(store.write_parquet(f"{name}.parquet", prediction))
        return rank.evaluate(frame, prediction, observed=name == "observed"), digest

    metrics, pred_sha = predict(held, "historical")
    predictions = {"historical": pred_sha}
    report = {"historical": metrics}
    if year == 2026:
        observed = rank._read(inputs, source["files"]["observed"], cols)
        report["observed"], predictions["observed"] = predict(observed, "observed")
    store.write_json(
        "manifest.json",
        seal(
            {
                **spec,
                "year": year,
                "arm": arm,
                "metrics": report,
                "predictions": predictions,
                "train_races": int(train.race_id.nunique()),
                "model_sha256": file_sha(model_file),
                "training_range": [train.race_date.min(), train.race_date.max()],
                "calibration_year": year - 1,
                "odds_rule": source["odds_scope"],
            },
            "manifest_sha",
        ),
    )
    print(year, arm, round(metrics["winner_nll"], 6), flush=True)
    return year, arm, report


def run(inputs, output):
    store = ArtifactStore(output)
    outcomes = {str(year): {} for year in (2025, 2026)}
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(_fit, inputs, output, y, arm)
            for y in (2025, 2026)
            for arm in ARMS
        ]
        for future in jobs:
            year, arm, result = future.result()
            outcomes[str(year)][arm] = result
    return store.write_json(
        "report.json",
        seal(
            {
                "arms": ARMS,
                "groups": GROUPS,
                "epochs": ROUNDS,
                "results": outcomes,
                "inputs_sha256": file_sha(inputs),
                "code_sha256": file_sha(Path(__file__)),
                "production_activation_allowed": False,
                "historical_point_in_time_proven": False,
            },
            "report_sha",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "fit"))
    p.add_argument("--long", type=Path)
    p.add_argument("--morning", type=Path)
    p.add_argument("--prices", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.action == "prepare":
        print(
            prepare(
                a.long.resolve(),
                a.morning.resolve(),
                a.prices.resolve(),
                a.output.resolve(),
            )
        )
    else:
        print(run(a.inputs.resolve(), a.output.resolve()))


if __name__ == "__main__":
    main()
