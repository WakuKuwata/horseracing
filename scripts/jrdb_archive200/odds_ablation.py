"""Same-field odds ablations for the JRDB morning ranking model."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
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

from scripts.jrdb_morning184.common import file_sha, seal
from scripts.jrdb_race_probe190.objective import probabilities, sizes_from_ids

from . import long_dataset, morning_dataset
from . import morning_model as rank

KEYS = rank.KEYS
RAW_PRICES = ["odds10_win", "odds10_place", "final_win_odds", "final_place_odds_low"]
BASE_FEATURES = rank.FEATURES
PAST_GROUPS = {
    "final": ["past_final_win", "past_final_place"],
    "morning": ["past_morning_win", "past_morning_place"],
    "movement": ["past_win_move", "past_place_move"],
}
GROUPS = {
    "H": [
        f"{name}_{stat}"
        for group in PAST_GROUPS.values()
        for name in group
        for stat in ("last", "mean3")
    ],
    "K": ["ref_win", "ref_place"],
    "W": ["current_win"],
    "P": ["current_place"],
}
ABLATORS = {
    "".join(arms) or "none": [feature for arm in arms for feature in GROUPS[arm]]
    for n in range(len(GROUPS) + 1)
    for arms in itertools.combinations(GROUPS, n)
}
for part, group in PAST_GROUPS.items():
    selected = [f"{name}_{stat}" for name in group for stat in ("last", "mean3")]
    ABLATORS["past_" + part] = selected
    ABLATORS["past_" + part + "_WP"] = selected + GROUPS["W"] + GROUPS["P"]
for kind in ("win", "place"):
    ABLATORS[f"ref_{kind}"] = [f"ref_{kind}"]
    ABLATORS[f"ref_{kind}_WP"] = [f"ref_{kind}", *GROUPS["W"], *GROUPS["P"]]
ROUNDS = 100
TRAIN_START = 2016
CALIBRATION_YEAR = 2025
MIN_LAG_DAYS = 7
MIN_POST_MINUTES = 11 * 60 + 30
MAX_POST_MINUTES = 18 * 60 + 30


def _sed_prices(root, earliest, latest):
    inventory, proof = long_dataset._inventory(root, earliest, latest)
    fields = {f.name: f for f in LAYOUT.fields}
    use = (*RAW_PRICES, "post_time", "abnormal_code")
    rows = []
    for day, files in sorted(inventory.items()):
        refs = files.get("SED", [])
        rank.require(len(refs) <= 1, "SED_PRICE_VERSION_AMBIGUOUS")
        if not refs:
            continue
        member = long_dataset._member(root, refs[0], day)
        rank.require(refs[0]["variant"] == "archive", "SED_ARCHIVE_REQUIRED")
        records, rejects, _ = split_records(member.raw, LAYOUT.data_length)
        rank.require(not rejects, "SED_PRICE_FRAMING_FAILED")
        date = day.isoformat()
        expected_date = day.strftime("%Y%m%d").encode()
        for line, _, raw in records:
            rid = race_id_from_key(raw[:8].decode("ascii"), file_year=day.year)
            if rid is None:
                continue
            rank.require(raw[18:26] == expected_date, "SED_PRICE_DAY_DIFFERS")
            number = int(raw[8:10])
            hid = horse_id_from_blood_no(raw[10:18].decode("ascii"), race_year=day.year)
            values = [decode_field(raw, fields[key], line) for key in use]
            post = values[-2]
            rows.append(
                (
                    date,
                    rid,
                    hid,
                    number,
                    *(float(v) if v is not None else np.nan for v in values[:4]),
                    post.hour * 60 + post.minute if post is not None else -1,
                    values[-1],
                )
            )
    data = pd.DataFrame(
        rows, columns=KEYS + [*RAW_PRICES, "post_minutes", "abnormal_code"]
    )
    rank.require(not data.duplicated(KEYS).any(), "SED_PRICE_KEYS_DUPLICATED")
    return data, proof


def _log_share(odds, race_ids):
    odds = odds.astype(float)
    valid = np.isfinite(odds) & odds.ge(1)
    implied = 1 / odds.where(valid)
    groups = implied.groupby(race_ids, sort=False)
    shared = np.log(implied / groups.transform("sum"))
    return shared.where(valid.groupby(race_ids, sort=False).transform("all"))


def _past_odds(sed):
    outcomes = sed.loc[~sed.abnormal_code.isin([1, 2])].copy()
    afternoon = outcomes.post_minutes.between(MIN_POST_MINUTES, MAX_POST_MINUTES)
    for raw, name in zip(
        RAW_PRICES,
        (
            "past_morning_win",
            "past_morning_place",
            "past_final_win",
            "past_final_place",
        ),
        strict=True,
    ):
        price = outcomes[raw]
        if raw in {"odds10_win", "odds10_place"}:
            price = price.where(afternoon)
        outcomes[name] = _log_share(price, outcomes.race_id)
    outcomes["past_win_move"] = outcomes.past_final_win - outcomes.past_morning_win
    outcomes["past_place_move"] = (
        outcomes.past_final_place - outcomes.past_morning_place
    )
    names = [name for group in PAST_GROUPS.values() for name in group]
    history = (
        outcomes[["race_date", "horse_id", *names]]
        .sort_values(["race_date", "horse_id"], kind="stable")
        .reset_index(drop=True)
    )
    rank.require(
        not history.duplicated(["race_date", "horse_id"]).any(),
        "PAST_HORSE_DAY_AMBIGUOUS",
    )
    history["_effective_on"] = pd.to_datetime(history.race_date) + pd.Timedelta(
        days=MIN_LAG_DAYS
    )
    history.rename(columns={name: f"{name}_last" for name in names}, inplace=True)
    last_columns = [f"{name}_last" for name in names]
    means = (
        history.groupby("horse_id", sort=False)[last_columns]
        .rolling(3, min_periods=1)
        .mean()
        .droplevel(0)
    )
    for name in names:
        history[f"{name}_mean3"] = means[f"{name}_last"]
    return history[["horse_id", "_effective_on", *GROUPS["H"]]]


def _join_history(rows, history):
    rows = rows.sort_values(KEYS[:2] + ["horse_number"]).reset_index(drop=True)
    rows["_forecast_date"] = pd.to_datetime(rows.race_date)
    rows["horse_id"] = rows["horse_id"].astype("string")
    history = history.assign(horse_id=history.horse_id.astype("string"))
    return pd.merge_asof(
        rows,
        history,
        by="horse_id",
        left_on="_forecast_date",
        right_on="_effective_on",
        direction="backward",
    ).drop(columns=["_forecast_date", "_effective_on"])


def prepare(root, long_path, output):
    manifest = rank._manifest(long_path, "jrdb-long-dataset-v1")
    parts = []
    for year, value in sorted(manifest["years"].items()):
        if int(year) < TRAIN_START:
            continue
        rows = rank._frame(long_path, value["files"])
        reference = rank._read(
            long_path,
            value["files"]["comparison"],
            KEYS + ["kijun_odds", "kijun_place_odds"],
        )
        parts.append(rows.merge(reference, on=KEYS, how="left", validate="one_to_one"))
    base = pd.concat(parts, ignore_index=True)
    first = dt.date.fromisoformat(manifest["date_range_requested"][0])
    last = dt.date.fromisoformat(manifest["date_range_requested"][1])
    sed, proof = _sed_prices(root, first, last)
    history = _past_odds(sed)
    # Deliberately project away same-race final prices before the feature join.
    matching = sed[KEYS + ["odds10_win", "odds10_place", "post_minutes"]]
    rows = base.merge(matching, on=KEYS, how="left", validate="one_to_one")
    for column, key in (
        ("odds10_win", "current_win"),
        ("odds10_place", "current_place"),
        ("kijun_odds", "ref_win"),
        ("kijun_place_odds", "ref_place"),
    ):
        rows[key] = _log_share(rows[column], rows.race_id)
    afternoon = rows.post_minutes.between(MIN_POST_MINUTES, MAX_POST_MINUTES)
    full = (
        (afternoon & rows.current_win.notna() & rows.current_place.notna())
        .groupby(rows.race_id, sort=False)
        .transform("all")
    )
    eligible = _join_history(
        rows.loc[full].drop(
            columns=[
                "odds10_win",
                "odds10_place",
                "post_minutes",
                "kijun_odds",
                "kijun_place_odds",
            ]
        ),
        history,
    )
    rank.race.group_profile(eligible, labels=False)
    store = ArtifactStore(output)
    paths = {
        "history": store.write_parquet("past-market.parquet", history),
        "research": store.write_parquet("retrospective-inputs.parquet", eligible),
    }
    counts = {
        str(int(year)): {
            "eligible_before_market": int(group.race_id.nunique()),
            "matched_market": int(
                eligible.loc[
                    eligible.race_date.str.startswith(str(year)), "race_id"
                ].nunique()
            ),
        }
        for year, group in base.groupby(base.race_date.str[:4])
    }
    return store.write_json(
        "inputs.json",
        seal(
            {
                "long_manifest_sha256": file_sha(long_path),
                "source_inventory": proof,
                "counts": counts,
                "files": {
                    k: {"path": p.name, "sha256": file_sha(p)} for k, p in paths.items()
                },
                "history_min_days": MIN_LAG_DAYS,
                "target_time": "SED 10:00 fields, post time 11:30–18:30",
                "past_morning_price_and_movement_require_post_time_in_target_window": True,
                "point_in_time_proven": False,
                "same_race_final_price_predictor": False,
            },
            "inputs_sha",
        ),
    )


def marginals(scores, sizes):
    """Exact PL inclusion probabilities using each race's ordered first/second pairs."""
    p = probabilities(scores, sizes)
    output = np.empty((len(p), 3))
    start = 0
    for size in sizes:
        stop = start + size
        win = p[start:stop]
        safe = np.maximum(win, 1e-12)
        win = safe / safe.sum()
        pair = win[:, None] * win[None, :] / (1 - win[:, None])
        np.fill_diagonal(pair, 0)
        second = pair.sum(axis=0)
        denominator = 1 - win[:, None] - win[None, :]
        np.fill_diagonal(denominator, 1)
        pair /= denominator
        third = win * (pair.sum() - pair.sum(axis=0) - pair.sum(axis=1))
        output[start:stop] = np.column_stack((win, win + second, win + second + third))
        start = stop
    starts = np.r_[0, sizes.cumsum()[:-1]]
    rank.require(
        np.isfinite(output).all()
        and (np.diff(output, axis=1) >= -1e-10).all()
        and np.allclose(
            np.add.reduceat(output, starts, axis=0), [1, 2, 3], atol=1e-9, rtol=0
        ),
        "INVALID_ABLATION_MARGINALS",
    )
    return np.clip(output, 0, 1)


def _open_inputs(path):
    obj = json.loads(path.read_bytes())
    rank.require(
        seal({k: v for k, v in obj.items() if k != "inputs_sha"}, "inputs_sha") == obj,
        "INPUT_SEAL_CHANGED",
    )
    return obj


def _fit(name, inputs, output):
    store = ArtifactStore(output / name)
    source = _open_inputs(inputs)
    columns = [*rank.NUMERIC, *ABLATORS[name]]
    extra = ABLATORS[name]
    train = rank._read(
        inputs,
        source["files"]["research"],
        KEYS
        + BASE_FEATURES
        + rank.LABELS
        + extra
        + ["place", "place_training_eligible"],
    )
    year = train.race_date.str[:4].astype(int)
    calibration, test = [
        train.loc[year.eq(y)].reset_index(drop=True)
        for y in (CALIBRATION_YEAR, CALIBRATION_YEAR + 1)
    ]
    train = train.loc[year.lt(CALIBRATION_YEAR)].reset_index(drop=True)
    maps, vocab = category_maps(train, rank.CATEGORICAL)
    spec = {
        "numeric": columns,
        "categorical": rank.CATEGORICAL,
        "cat_maps": maps,
        "observed_categories": vocab,
        "name": name,
        "train_races": int(train.race_id.nunique()),
        "test_races": int(test.race_id.nunique()),
        "params": rank.PARAMS,
        "rounds": ROUNDS,
        "inputs_sha": source["inputs_sha"],
    }
    features = columns + rank.CATEGORICAL
    y, objective = rank.top_three_objective(train)
    dataset = lgb.Dataset(
        design_matrix(train, spec),
        label=y,
        feature_name=features,
        categorical_feature=rank.CATEGORICAL,
        free_raw_data=True,
    )
    booster = lgb.train(
        {**rank.PARAMS, "objective": objective}, dataset, num_boost_round=ROUNDS
    )
    spec["temperature"], _ = rank._calibrate(
        booster.predict(
            design_matrix(calibration, spec), raw_score=True, num_threads=1
        ),
        calibration,
    )
    test_scores = booster.predict(
        design_matrix(test, spec), raw_score=True, num_threads=1
    )
    values = marginals(
        test_scores / spec["temperature"], sizes_from_ids(test.race_id.to_numpy())
    )
    prediction = pd.concat(
        [test[KEYS], pd.DataFrame(values, columns=rank.PREDICTIONS)], axis=1
    )
    model = store.write_bytes("model.txt", booster.model_to_string().encode())
    replay = lgb.Booster(model_file=str(model)).predict(
        design_matrix(test, spec), raw_score=True, num_threads=1
    )
    rank.require(np.array_equal(replay, test_scores), "ABLATION_REPLAY_CHANGED")
    spec["model_sha256"] = file_sha(model)
    spec["predictions_sha256"] = file_sha(
        store.write_parquet("predictions.parquet", prediction)
    )
    result = rank.evaluate(test, prediction, observed=False)
    spec["metrics"] = result
    store.write_json("manifest.json", seal(spec, "manifest_sha"))
    print(name, result["races"], round(result["winner_nll"], 6), flush=True)
    return name, result


def fit_all(inputs, output):
    store = ArtifactStore(output)
    outcomes = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(_fit, name, inputs, output) for name in ABLATORS}
        for name in ABLATORS:
            key, result = jobs[name].result()
            outcomes[key] = result
    source = _open_inputs(inputs)
    test = rank._read(
        inputs,
        source["files"]["research"],
        KEYS + rank.LABELS + ["place", "place_training_eligible", "current_win"],
    )
    test = test.loc[
        test.race_date.str.startswith(str(CALIBRATION_YEAR + 1))
    ].reset_index(drop=True)
    sizes = sizes_from_ids(test.race_id.to_numpy())
    market = marginals(test.current_win.to_numpy(), sizes)
    outcomes["market_only"] = rank.evaluate(
        test, pd.DataFrame(market, columns=rank.PREDICTIONS), observed=False
    )
    baseline = rank._read(
        output / "input.json",
        {
            "path": "none/predictions.parquet",
            "sha256": json.loads((output / "none/manifest.json").read_text())[
                "predictions_sha256"
            ],
        },
        KEYS + rank.PREDICTIONS,
    )
    rank.require(baseline[KEYS].equals(test[KEYS]), "PAIRED_BASELINE_KEYS_DIFFER")
    for w in (0.25, 0.50, 0.75):
        scores = (1 - w) * np.log(
            baseline.p_win.to_numpy()
        ) + w * test.current_win.to_numpy()
        outcomes[f"fixed_market_blend_{w:.2f}"] = rank.evaluate(
            test,
            pd.DataFrame(marginals(scores, sizes), columns=rank.PREDICTIONS),
            observed=False,
        )
    return store.write_json(
        "comparison.json",
        seal(
            {
                "groups": GROUPS,
                "arms": ABLATORS,
                "results": outcomes,
                "source_inputs_sha256": file_sha(inputs),
                "code_sha256": file_sha(Path(__file__)),
                "train_years": [TRAIN_START, CALIBRATION_YEAR - 1],
                "calibration_year": CALIBRATION_YEAR,
                "test_year": CALIBRATION_YEAR + 1,
                "real_time_availability_proven": False,
            },
            "report_sha",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit"])
    parser.add_argument("--long", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        print(prepare(morning_dataset.ROOT, args.long.resolve(), args.output.resolve()))
    else:
        print(fit_all(args.inputs.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
