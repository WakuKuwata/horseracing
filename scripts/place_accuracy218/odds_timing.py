"""218 follow-up check (not a submission): does C3 still beat BASE when the odds are not final?

    live/.venv/bin/python -m scripts.place_accuracy218.odds_timing

The place heads are trained on final odds and served on the odds of the decision time. Saved
models are therefore re-predicted on rows whose market columns were rebuilt from an earlier price
(``market_structure``, the one production definition); every other column is untouched. The path
must first reproduce the saved predictions from the final odds. How the result is read is fixed in
``timing-plan.json`` before anything is scored; the 218 verdicts are not changed by it.

The intervals are day-block bootstrap intervals of fixed 3-seed models on stored past races. They
carry no retraining term and say nothing about the annual error budget.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from horseracing_eval.bootstrap import race_block_ratio_bootstrap_ci_v1
from horseracing_training.jrdb_feature_cycle179.model import (
    category_maps,
    design_matrix,
)
from horseracing_training.market_ev import market_structure

from . import evaluate as E
from . import fit as F
from . import run as R

HEADS = ("top2", "top3")
ARMS = ("BASE", "C3")
MARKET = [
    "odds",
    "q",
    "odds_rank",
    "fav_odds",
    "second_odds",
    "odds_gap12",
    "fav_q",
    "q_share_of_fav",
    "q_entropy_norm",
    "n_fav_under_2",
    "n_odds_under_10",
]
RATIO, KIJUN = "jrdb197_k_log_odds_over_kijun", "jrdb197_k_kijun_odds"
CHANGED = {*MARKET, "popularity", "is_fav", RATIO}
REGISTERED = F.ROOT / "artifacts/source-exclusive180/training"
JUDGED = F.ROOT / "artifacts/pl-top3-judged-replay-20261102/judged.parquet"


def plan():
    raw = (E.HERE / "timing-plan.json").read_bytes()
    F.require(
        hashlib.sha256(raw).hexdigest()
        == (E.HERE / "timing-plan.hash.txt").read_text().strip(),
        "TIMING_PLAN_CHANGED",
    )
    return json.loads(raw)


def swap(rows, price):
    """Rebuild every column that depends on the current race's win odds from ``price``.

    ``rows`` must hold whole fields. Nothing else may move: field size, validity flag and every
    non-market column (values and missing pattern) are required to be what they were.
    """
    price = np.asarray(price, float)
    F.require(bool(np.isfinite(price).all() and (price >= 1).all()), "PRICE_INVALID")
    out = rows.copy()
    out["odds"] = price
    out = market_structure(out)
    out["popularity"] = out["odds_rank"]
    if RATIO in out:
        out[RATIO] = np.log(out["odds"] / out[KIJUN].where(out[KIJUN].gt(0)))
    same = [c for c in rows.columns if c not in CHANGED]
    F.require(
        out[same].equals(rows[same]) and bool(out.race_ok.all()),
        "SWAP_MOVED_OTHER_COLUMNS",
    )
    return out


def rebuilt_from_final(rows):
    """``swap`` on the final odds must give back the stored market columns, missing cells included."""
    again = swap(rows, rows.odds.to_numpy(float))
    for column in [*MARKET, "popularity", *([RATIO] if RATIO in rows else [])]:
        old, new = rows[column].to_numpy(float), again[column].to_numpy(float)
        F.require(
            np.array_equal(old, new, equal_nan=True), f"MARKET_REBUILD_DIFFERS:{column}"
        )
    return len(rows)


def predictor(frame, arm, head, year, seed):
    """rows -> probability of one saved model. BASE is the registered model; C3 is the 218 refit."""
    if arm == "BASE":
        done = json.loads(
            (REGISTERED / f"completed/{head}/year={year}/seed={seed}.json").read_text()
        )
        folder = REGISTERED / done["output"]
        stored = json.loads((folder / "feature_spec.json").read_text())
        numeric, categorical, _rows, _groups = F.schema(arm)
        F.require(
            stored["features"] == numeric + categorical, "REGISTERED_FEATURES_DIFFER"
        )
        train = frame.loc[pd.to_datetime(frame.race_date).dt.year.lt(year)]
        maps, observed = category_maps(train, categorical)
        F.require(maps == stored["cat_maps"], "REGISTERED_CATEGORY_MAPS_DIFFER")
        spec = {
            "numeric": numeric,
            "categorical": categorical,
            "cat_maps": maps,
            "observed_categories": observed,
        }
    else:
        folder = F.model_dir(arm, head, year, seed)
        spec = json.loads((folder / "feature_spec.json").read_text())
        numeric, categorical, _rows, _groups = F.schema(arm)
        F.require(
            spec["features"] == numeric + categorical and spec["numeric"] == numeric,
            "SAVED_FEATURES_DIFFER",
        )
    model = folder / "model.txt"
    booster = lgb.Booster(model_file=str(model))
    predict = lambda rows: np.asarray(  # noqa: E731
        booster.predict(design_matrix(rows, spec), num_threads=1), float
    )
    return predict, hashlib.sha256(model.read_bytes()).hexdigest()


def scored(rows, values, head):
    out = rows[F.KEEP].reset_index(drop=True).copy()
    out["p"] = values
    out["y"] = F.labels_of(out, head)
    out["day"] = pd.to_datetime(out.race_date).dt.strftime("%Y-%m-%d")
    return out


def replay(frames, years, seeds, prices):
    """{(price, final|swapped, arm, head): scored frame of the seed mean} and what was verified.

    ``prices``: name -> DataFrame(race_id, horse_id, price) holding whole fields only. Each of the
    saved models must first reproduce its own saved prediction on every row of its year.
    """
    parts = {}
    checks = {"replay_max_abs_diff": 0.0, "rebuilt_rows": {}, "models": {}}
    for arm in ARMS:
        frame = frames[arm]
        year_of = pd.to_datetime(frame.race_date).dt.year
        for year in years:
            target = frame.loc[year_of.eq(year)].reset_index(drop=True)
            checks["rebuilt_rows"][f"{arm}/{year}"] = rebuilt_from_final(target)
            usable = {}
            for name, price in prices.items():
                rows = target.merge(price, on=F.KEYS, how="left", validate="one_to_one")
                F.require(
                    rows[F.KEYS].equals(target[F.KEYS]), "PRICE_JOIN_CHANGED_ROWS"
                )
                given = rows.price.notna()
                whole = given.groupby(rows.race_id).transform("all")
                F.require(bool((given == whole).all()), "PRICE_FIELD_INCOMPLETE")
                rows = rows.loc[whole.to_numpy()].reset_index(drop=True)
                if len(rows):
                    usable[name] = (rows, swap(rows, rows.price.to_numpy(float)))
            for head in HEADS:
                models = []
                for seed in seeds:
                    model, sha = predictor(frame, arm, head, year, seed)
                    saved = pd.read_parquet(F.out_path(arm, head, year, seed))
                    F.require(saved[F.KEYS].equals(target[F.KEYS]), "SAVED_ROWS_DIFFER")
                    diff = float(
                        np.abs(model(target) - saved.p_raw.to_numpy(float)).max()
                    )
                    F.require(diff <= 1e-12, "REPLAY_FROM_FINAL_ODDS_DIFFERS")
                    checks["replay_max_abs_diff"] = max(
                        checks["replay_max_abs_diff"], diff
                    )
                    checks["models"][f"{arm}/{head}/{year}/{seed}"] = sha
                    models.append(model)
                for name, (rows, swapped) in usable.items():
                    for label, inputs in (("final", rows), ("swapped", swapped)):
                        mean = np.mean([model(inputs) for model in models], axis=0)
                        parts.setdefault((name, label, arm, head), []).append(
                            scored(rows, mean, head)
                        )
    return {
        key: pd.concat(value, ignore_index=True) for key, value in parts.items()
    }, checks


def _same_rows(a, b):
    columns = [*E.KEYS, "race_date", "field_size", "y"]
    F.require(a[columns].equals(b[columns]), "ARM_ROWS_DIFFER")
    for frame in (a, b):
        values = frame.p.to_numpy(float)
        F.require(
            bool(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()),
            "PROBABILITY_INVALID",
        )


def compare(cand, base, mask=None):
    """C3 - BASE on identical rows: day-block bootstrap of fixed 3-seed models."""
    _same_rows(cand, base)
    if mask is not None:
        cand = cand.loc[mask].reset_index(drop=True)
        base = base.loc[mask].reset_index(drop=True)
    return {
        **R._single(cand, base),
        "candidate_bce": float(E.bce(cand.p, cand.y).mean()),
        "baseline_bce": float(E.bce(base.p, base.y).mean()),
        "candidate_ece": E.ece(cand),
        "baseline_ece": E.ece(base),
        "races": int(cand.race_id.nunique()),
        "horses": len(cand),
        "days": int(cand.day.nunique()),
    }


def change(swapped_c, swapped_b, final_c, final_b):
    """(C3 - BASE at the swapped price) - (C3 - BASE at the final price): same rows, same draws."""
    for frame in (swapped_b, final_c, final_b):
        _same_rows(swapped_c, frame)

    def loss(frame):
        return E.bce(frame.p, frame.y)

    diff = (loss(swapped_c) - loss(swapped_b)) - (loss(final_c) - loss(final_b))
    days, num, den = E.by_day(swapped_c, diff)
    boot = race_block_ratio_bootstrap_ci_v1(
        num, den, days, alpha=0.05, **E.BOOTSTRAP
    ).row(0)
    return {"point": boot.point, "low": boot.ci_low, "high": boot.ci_high}


def reading(row):
    """Per head, from the 95% interval at the main price (wording fixed in timing-plan.json)."""
    if row["high"] < 0:
        return "SUPPORTED"
    return "AGAINST" if row["low"] >= 0 else "UNDECIDED"


def overall(readings):
    if all(r == "SUPPORTED" for r in readings):
        return "SUPPORTED"
    return "AGAINST" if any(r == "AGAINST" for r in readings) else "UNDECIDED"


def _valid_hhmm(value):
    return bool(
        np.isfinite(value)
        and value == int(value)
        and 0 <= int(value) // 100 <= 23
        and int(value) % 100 <= 59
    )


def sed_days(start, through):
    """(day, files) of every stored SED day in the span; a day may have been fetched twice."""
    from scripts.jrdb_loop_probe197 import common as C

    for directory in sorted((C.RAW / "SED").iterdir()):
        try:
            day = dt.datetime.strptime(directory.name, "%Y%m%d").date()
        except ValueError:
            continue
        if start <= day <= through:
            files = sorted(directory.glob("SED*.txt"))
            F.require(files, f"SED_DAY_FILE_MISSING:{directory.name}")
            yield day, files


def merge_copies(copies):
    """One value per record from several fetches of a day (the early SED leaves the 10:00 odds
    blank, the formal one fills them): the records must be the same horses in the same order, and
    wherever two copies both hold a value the values must be equal."""
    first = copies[0]
    out = first.copy()
    for other in copies[1:]:
        F.require(other[F.KEYS].equals(first[F.KEYS]), "SED_COPIES_DIFFER:keys")
        for column in ("price", "post"):
            a, b = out[column].to_numpy(float), other[column].to_numpy(float)
            both = np.isfinite(a) & np.isfinite(b)
            F.require(bool((a[both] == b[both]).all()), f"SED_COPIES_DIFFER:{column}")
            out[column] = np.where(np.isfinite(a), a, b)
    return out


def sed_quotes(years, through):
    """One row per SED record: the 10:00 win odds (byte 297, 6) and the post time (byte 371, 4)."""
    from scripts.jrdb_loop_probe197 import common as C

    parts = []
    for day, files in sed_days(dt.date(min(years), 1, 1), through):
        copies = []
        for path in files:
            rows = []
            for data in C.records("SED", path):
                rid, hid = C.race_and_horse(data, day)
                rows.append((rid, hid, C.number(data, 297, 6), C.number(data, 371, 4)))
            copies.append(
                pd.DataFrame(rows, columns=["race_id", "horse_id", "price", "post"])
            )
        parts.append(merge_copies(copies))
    out = pd.concat(parts, ignore_index=True)
    out = out.loc[out.race_id.notna()].reset_index(drop=True)
    F.require(not out.duplicated(F.KEYS).any(), "SED_KEY_DUPLICATED")
    return out


def ten_prices(target, quotes):
    """(all-day price, post >= 10:05 price, exclusion counts by year) for the races of ``target``.

    A race is used only when every starter of the eligible field has a finite 10:00 price of at
    least 1.0; the later-post set also needs one valid HHMM shared by the whole race. A horse that
    is missing never shrinks the field: the whole race is left out.
    """
    rows = target[F.KEYS].merge(
        quotes.assign(found=True), on=F.KEYS, how="left", validate="one_to_one"
    )
    group = rows.groupby("race_id")
    table = pd.DataFrame(
        {
            "found": group.found.apply(lambda s: bool(s.notna().all())),
            "price_ok": group.price.apply(
                lambda s: bool(np.isfinite(s).all() and (s >= 1).all())
            ),
            "post_ok": group.post.apply(
                lambda s: bool(s.nunique(dropna=False) == 1 and _valid_hhmm(s.iloc[0]))
            ),
            "post": group.post.first(),
        }
    )
    reason = np.select(
        [~table.found, ~table.price_ok, ~table.post_ok, table.post < 1005],
        [
            "sed_record_missing",
            "price_blank_or_invalid",
            "post_time_invalid",
            "posted_before_1005",
        ],
        "used_post_1005",
    )
    counts = (
        pd.Series(reason, index=table.index)
        .groupby([table.index.str[:4], reason])
        .size()
        .unstack(fill_value=0)
    )
    whole = set(table.index[table.price_ok])
    late = set(table.index[table.price_ok & table.post_ok & (table.post >= 1005)])
    keep = rows[["race_id", "horse_id", "price"]]
    return (
        keep.loc[keep.race_id.isin(whole)],
        keep.loc[keep.race_id.isin(late)],
        {year: {k: int(v) for k, v in row.items()} for year, row in counts.iterrows()},
    )


def judged_prices(target):
    """Stored decision-time odds, only for races whose stored horses are exactly the started field."""
    judged = pd.read_parquet(
        JUDGED, columns=["race_id", "horse_number", "O_J", "hours"]
    )
    F.require(
        not judged.duplicated(["race_id", "horse_number"]).any(),
        "JUDGED_KEY_DUPLICATED",
    )
    rows = target.loc[
        target.race_id.isin(judged.race_id.unique()),
        ["race_id", "horse_id", "horse_number"],
    ].merge(judged, on=["race_id", "horse_number"], how="left", validate="one_to_one")
    group = rows.groupby("race_id")
    stored = judged.groupby("race_id").size().reindex(group.size().index)
    ok = (
        group.O_J.apply(lambda s: bool(np.isfinite(s).all() and (s >= 1).all()))
        & group.hours.apply(
            lambda s: bool(np.isfinite(s).all() and (s >= 0).all() and s.nunique() == 1)
        )
        & (group.size() == stored)  # no stored horse outside the started field either
    )
    use = rows.loc[rows.race_id.isin(set(ok.index[ok]))]
    facts = {
        "stored_races": int(judged.race_id.nunique()),
        "in_eligible_rows": int(rows.race_id.nunique()),
        "used_races": int(use.race_id.nunique()),
        "median_hours_to_post": float(use.groupby("race_id").hours.first().median()),
    }
    return use[F.KEYS].assign(price=use.O_J.to_numpy(float)), facts


def adopted_win(years, seeds, prices):
    """Report only: the 201 blend (0.5 x 112 binary + 0.5 x S+K conditional, 3 seeds, uncalibrated)
    re-predicted at the same price. Not today's serving. name -> (final, swapped)."""
    from scripts.jrdb_loop_probe197 import odds_timing as T197
    from scripts.jrdb_loop_probe197.fit import load as load197

    F.require(list(seeds) == list(range(1, len(seeds) + 1)), "WIN_SEEDS_NOT_A_PREFIX")
    frame = load197("S+K")
    year_of = pd.to_datetime(frame.race_date).dt.year
    out = {name: ([], []) for name in prices}
    for year in years:
        models = T197.predictors(
            frame, year, len(seeds)
        )  # dictionaries: earlier years only
        target = frame.loc[year_of.eq(year)]
        for name, price in prices.items():
            rows = target.merge(price, on=F.KEYS, how="left", validate="one_to_one")
            whole = rows.price.notna().groupby(rows.race_id).transform("all")
            rows = rows.loc[whole.to_numpy()].reset_index(
                drop=True
            )  # whole fields, in race order
            if not len(rows):
                continue
            out[name][0].append(T197.blends(rows, models, len(seeds))[0])
            out[name][1].append(
                T197.blends(T197.swap(rows, rows.price), models, len(seeds))[0]
            )
    return {
        name: tuple(pd.concat(part, ignore_index=True) for part in pair)
        for name, pair in out.items()
        if pair[0]
    }


def late_sed_races(target):
    """Races whose S inputs may have used the formal SED of 2026-05-02 before it was republished."""
    day = pd.to_datetime(target.race_date).dt.strftime("%Y-%m-%d")
    ran = set(target.loc[day.eq("2026-05-02"), "horse_id"])
    window = day.between("2026-05-09", "2026-05-17")
    return set(target.loc[window & target.horse_id.isin(ran), "race_id"])


def main(argv=None):
    spec = plan()
    years, seeds = E.years_of("primary"), tuple(spec["seeds"])
    through = dt.date.fromisoformat(E.PROTOCOL["metric"]["through"])
    frames = {arm: F.load(arm) for arm in ARMS}
    F.require(frames["BASE"][F.KEYS].equals(frames["C3"][F.KEYS]), "ARM_FRAMES_DIFFER")
    base = frames["BASE"]
    target = base.loc[pd.to_datetime(base.race_date).dt.year.isin(years)]
    ten, late, excluded = ten_prices(target, sed_quotes(years, through))
    judged, judged_facts = judged_prices(target)
    price = {"ten_post_1005": late, "ten": ten, "judged": judged}
    F.require(
        set(price) == set(spec["prices"]) and spec["main_price"] == "ten_post_1005",
        "TIMING_PLAN_PRICES_DIFFER",
    )
    parts, checks = replay(frames, years, seeds, price)
    wins = adopted_win(years, seeds, price)
    affected = late_sed_races(target)
    report = {
        "kind": "odds_timing_check",
        "plan_sha": (E.HERE / "timing-plan.hash.txt").read_text().strip(),
        "changes_verdict": False,
        "seeds": seeds,
        "lightgbm": lgb.__version__,
        "checks": {
            **checks,
            "ten_races_by_year": excluded,
            "judged": judged_facts,
            "late_sed_races": len(affected),
        },
        "prices": {},
    }
    for name in spec["prices"]:
        heads = {}
        for head in HEADS:
            sc, sb = (
                parts[name, "swapped", "C3", head],
                parts[name, "swapped", "BASE", head],
            )
            fc, fb = (
                parts[name, "final", "C3", head],
                parts[name, "final", "BASE", head],
            )
            row = {
                "swapped": compare(sc, sb),
                "final_same_rows": compare(fc, fb),
                "swapped_minus_final": change(sc, sb, fc, fb),
                "by_year": {
                    str(y): R._single(sc, sb, E.year_mask(y))["point"]
                    for y in sorted({int(d[:4]) for d in sc.day.unique()})
                },
                "without_late_sed_2026_05_02": compare(
                    sc, sb, ~sc.race_id.isin(affected).to_numpy()
                ),
            }
            row["reading"] = reading(row["swapped"])
            heads[head] = row
        used = target.merge(price[name], on=F.KEYS, validate="one_to_one")
        report["prices"][name] = {
            "median_abs_log_ratio_vs_final": float(
                np.abs(np.log(used.price / used.odds)).median()
            ),
            "heads": heads,
            "order_report_only": {
                f"{arm}/{label}": E.order_breakdown(
                    parts[name, label, arm, "top2"],
                    parts[name, label, arm, "top3"],
                    wins[name][k],
                )
                for arm in ARMS
                for k, label in enumerate(("final", "swapped"))
            },
        }
    main_rows = report["prices"][spec["main_price"]]["heads"]
    report["reading"] = {head: main_rows[head]["reading"] for head in HEADS}
    report["reading"]["both"] = overall([report["reading"][head] for head in HEADS])
    R.save("odds-timing", report, once=True)


if __name__ == "__main__":
    main()
