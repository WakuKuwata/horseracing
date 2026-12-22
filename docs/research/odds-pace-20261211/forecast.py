"""Year-at-a-time forecasts. No odds, previous selections or returns in the fit."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import select_distance as s

OUT = s.OUT.with_name("odds-pace-20261211-v2")
key = s.p.KEY
feats = """frame age carried_weight previous_days_ago relative_idm_rank idm_vs_field
form_first3f_frac_mean3 form_first3f_frac_last form_early_pos_frac_mean3
form_last3f_frac_mean3 form_finish_gain_frac_mean3 form_time_gap_km_mean3
form_last_distance_gap form_last_same_surface form_surface_starts""".split()
course = "distance track_code field_size venue month cls route".split()
own = course + [x for x in feats if x != "frame"]
context = "frame draw inside outside near fast_count last_count avg_speed dispersion evidence best_speed top_gap rail_speed wide_speed closers".split()
race_features = context[5:] + ["near_pairs", "strong_front"]


def labels():
    raw, pins = s.eh.decode()
    assert pins == s.eh.read(s.OUT / "receipts.json")["days"]
    raw.loc[raw.race_date.ge("2016")].to_parquet(OUT / "labels.parquet", index=False)


def data():
    a = pd.concat(
        [pd.read_parquet(f, columns=key + s.p.CONTEXT + feats) for f in s.p.FILES],
        ignore_index=True,
    )
    df = (
        a.merge(
            pd.read_parquet(OUT / "labels.parquet"), on=key, how="left", validate="1:1"
        )
        .sort_values(["race_id", "horse_number"])
        .reset_index(drop=True)
    )
    assert (
        len(df) == 479123
        and df.groupby("race_id")
        .size()
        .eq(df.groupby("race_id").field_size.first())
        .all()
    )
    assert (
        df.meters.isna().sum() == 9
        and ((df.distance == df.meters) | df.meters.isna()).all()
    )
    for c in feats + ["distance", "field_size", "track_code"]:
        df[c] = df[c].astype(float)
    df["venue"] = df.venue_code.astype(int)
    df["year"] = df.race_date.str[:4].astype(int)
    df["month"] = df.race_date.str[5:7].astype(int)
    df["cls"] = df.joken_code.map(
        dict(zip(["A1", "A3", "05", "10", "16", "OP"], range(6), strict=True))
    )
    df["route"] = df.venue * 100000 + df.track_code * 10000 + df.distance
    g = df.race_id
    df["draw"] = (df.horse_number.astype(float) - 1) / (df.field_size - 1)
    a = df.form_first3f_frac_mean3
    quick = a.le(1 / 3).astype(int)
    df["fast_count"] = quick.groupby(g).transform("sum")
    df["last_count"] = df.form_first3f_frac_last.lt(0.25).groupby(g).transform("sum")
    df["inside"] = quick.groupby(g).cumsum() - quick
    df["outside"] = df.fast_count - df.inside - quick
    df["near"] = quick.groupby(g).shift(1, fill_value=0) + quick.groupby(g).shift(
        -1, fill_value=0
    )
    df["near_pairs"] = (quick * df.near).groupby(g).transform("sum") / 2
    df["strong_front"] = (
        (
            quick.eq(1)
            & df.relative_idm_rank.groupby(g).rank(ascending=False, method="min").le(3)
        )
        .groupby(g)
        .transform("sum")
    )
    assert (
        df.strong_front.le(df.fast_count).all()
        and df.strong_front.lt(df.fast_count).any()
    )
    df["rail_speed"] = a.where(df.frame.le(3)).groupby(g).transform("min")
    df["wide_speed"] = a.where(df.frame.ge(7)).groupby(g).transform("min")
    df["closers"] = df.form_last3f_frac_mean3.le(1 / 3).groupby(g).transform("sum")
    df["best_speed"] = a.groupby(g).transform("min")
    df["top_gap"] = (
        a.where(a.groupby(g).rank(method="first").eq(2)).groupby(g).transform("min")
        - df.best_speed
    )
    df["evidence"] = a.notna().groupby(g).transform("mean")
    df["avg_speed"] = a.groupby(g).transform("mean")
    df["dispersion"] = a.groupby(g).transform("std")
    df["front"] = df.early.between(1, 3).astype(float)
    df["placed"] = df.finish.between(1, 3).astype(float)
    df["held"] = (df.front * df.placed).groupby(g).transform("sum")
    df["seconds"] = df["first"].groupby(g).transform("min") / 10
    assert df.seconds.notna().all() and df.cls.notna().all()
    return df


def fit(x, y, train, test, binary=False, rounds=55, cat=()):
    cfg = dict(
        objective="binary" if binary else "regression",
        learning_rate=0.08,
        num_leaves=12,
        min_data_in_leaf=120,
        lambda_l2=5,
        deterministic=True,
        force_col_wise=True,
        num_threads=1,
        verbosity=-1,
        seed=1211,
    )
    a = x.to_numpy(dtype=float)
    ds = lgb.Dataset(
        a[train],
        label=y[train],
        categorical_feature=[x.columns.get_loc(c) for c in cat],
    )
    model = lgb.train(cfg, ds, num_boost_round=rounds)
    return model.predict(a[test], num_threads=1)


def forecast(df):
    races = df.drop_duplicates("race_id").copy()
    history = []
    for year in range(2018, 2027):
        train = races.year.lt(year).to_numpy()
        test = races.year.eq(year).to_numpy()
        tr = df.year.lt(year).to_numpy()
        te = df.year.eq(year).to_numpy()
        history.append(
            dict(
                year=year,
                trained_through=df.loc[tr, "race_date"].max(),
                train=int(train.sum()),
                test=int(test.sum()),
            )
        )
        for label, name in [("seconds", "pace"), ("held", "retain")]:
            base = fit(
                races[course],
                races[label].values,
                train,
                train | test,
                rounds=110,
                cat=["route", "venue"],
            )
            resid = np.zeros(len(races))
            resid[train] = (
                races.loc[train, label].to_numpy()
                - base[races.year[train | test].lt(year).to_numpy()]
            )
            adj = fit(
                races[course + race_features],
                resid,
                train,
                test,
                rounds=35,
                cat=["venue"],
            )
            races.loc[test, name + "_normal"] = base[
                races.year[train | test].eq(year).to_numpy()
            ]
            races.loc[test, name + "_shift"] = adj
        for name, cols in [("pos_base", own), ("pos", own + context)]:
            df.loc[te, name] = fit(
                df[cols], df.front.values, tr, te, True, cat=["route", "venue"]
            )
        print("position and pace", year, flush=True)
    names = ["pace_normal", "pace_shift", "retain_normal", "retain_shift"]
    df = df.merge(races[["race_id"] + names], on="race_id", validate="m:1")
    df["pos_rank"] = df.groupby("race_id").pos.rank(ascending=False, method="first")
    df["pos_base_rank"] = df.groupby("race_id").pos_base.rank(
        ascending=False, method="first"
    )
    df["pos_gap"] = df.pos - df.groupby("race_id").pos.transform("max")
    df["rival"] = df.pos.where(df.pos_rank.eq(2)).groupby(df.race_id).transform("max")
    # Only earlier out-of-year position/tempo predictions enter the second stage.
    for year in range(2021, 2027):
        tr = df.year.between(2018, year - 1).to_numpy()
        te = df.year.eq(year).to_numpy()
        for name, cols in [
            ("neutral", own),
            (
                "situated",
                own + context + names + ["pos", "pos_rank", "pos_gap", "rival"],
            ),
        ]:
            df.loc[te, name] = fit(
                df[cols],
                df.placed.values,
                tr,
                te,
                True,
                rounds=80,
                cat=["venue", "route"],
            )
        print("placing", year, flush=True)
    for name in ("neutral", "situated"):
        df[name] = df[name] * 3 / df.groupby("race_id")[name].transform("sum")
    df["lift"] = df.situated - df.neutral
    cols = (
        key
        + names
        + [
            "pos",
            "pos_rank",
            "pos_base",
            "pos_base_rank",
            "pos_gap",
            "rival",
            "inside",
            "outside",
            "near",
            "evidence",
            "fast_count",
            "neutral",
            "situated",
            "lift",
        ]
    )
    prev, _ = s.load()
    result = prev[key].merge(df[cols], on=key, validate="1:1", how="left")
    assert not result.isna().any().any()
    result.to_parquet(OUT / "forecast.parquet", index=False)
    df.loc[df.year.ge(2021), key + ["seconds", "front", "placed", "held"]].to_parquet(
        OUT / "actual.parquet", index=False
    )
    s.eh.write(
        OUT / "fits.json",
        dict(
            history=history,
            hashes={
                str(f): s.eh.sha(f)
                for f in [
                    Path(__file__),
                    s.OUT / "receipts.json",
                    *s.p.FILES,
                    OUT / "labels.parquet",
                    OUT / "forecast.parquet",
                    OUT / "actual.parquet",
                ]
            },
        ),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    labels()
    forecast(data())
