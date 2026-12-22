"""Conditional top-three prediction with past-run splits. No market/decision input."""

from pathlib import Path

import forecast as f
import lightgbm as lgb
import numpy as np
import pandas as pd
import screen as sc

s = f.s
OUT = f.OUT.with_name("odds-resilience-20261211-v2")
SCENES = ["fast", "normal", "slow"]
BASE = f.own + f.context + ["scenario", "role"]


def race_bins(x):
    r = x.drop_duplicates("race_id").copy()
    for year in range(2018, 2027):
        tr = r.year.lt(year).to_numpy()
        te = r.year.eq(year).to_numpy()
        r.loc[te, "refsec"] = f.fit(
            r[f.course], r.seconds.values, tr, te, rounds=110, cat=["venue", "route"]
        )
    r = r[r.year >= 2018].copy()
    r["scenario"] = np.select(
        [r.seconds.lt(r.refsec - 0.4), r.seconds.gt(r.refsec + 0.4)], [0, 2], default=1
    )
    cols = f.course + f.race_features
    for yr in range(2021, 2027):
        train = r.year.lt(yr)
        test = r.year.eq(yr)
        for i, k in enumerate(SCENES):
            r.loc[test, "p_" + k] = f.fit(
                r[cols],
                r.scenario.eq(i).astype(float).values,
                train.to_numpy(),
                test.to_numpy(),
                True,
                rounds=40,
                cat=["venue", "route"],
            )
            r.loc[test, "null_" + k] = r.loc[train, "scenario"].eq(i).mean()
        parts = ["p_" + k for k in SCENES]
        r.loc[test, parts] = r.loc[test, parts].div(
            r.loc[test, parts].sum(axis=1), axis=0
        )
    return r[
        ["race_id", "refsec", "scenario"]
        + ["p_" + k for k in SCENES]
        + ["null_" + k for k in SCENES]
    ]


def history(x):
    """Last eight starts within this flat panel. Insist on a full week of lag."""
    x = x.sort_values(["horse_id", "race_date"]).reset_index(drop=True)
    x["day"] = pd.to_datetime(x.race_date)
    x["role"] = x.front.where(x.early.notna())
    x["progress"] = (x.early - x.final_corner) / (x.field_size - 1)
    x["drive"] = (x.final_corner - x.finish.where(x.finish.gt(0))) / (x.field_size - 1)
    x["closing_rank"] = x.groupby("race_id")["last"].rank(method="average", pct=True)
    x["speedgap"] = (x["first"] / 10 - x.seconds).clip(0, 3)
    x["performance"] = 1 - (x.finish.where(x.finish.gt(0), x.field_size) - 1) / (
        x.field_size - 1
    )
    cols = [
        "role",
        "placed",
        "day",
        "scenario",
        "track_code",
        "distance",
        "progress",
        "drive",
        "closing_rank",
        "speedgap",
        "performance",
        "final_corner",
    ]
    availability = {}
    for day, ref in s.eh.read(s.OUT / "receipts.json")["days"].items():
        if day > "2026-11-08":
            receipt = Path("artifacts/jrdb-archive200/raw/receipts") / (
                ref["ref"] + ".json"
            )
            observed = (
                pd.Timestamp(s.eh.read(receipt)["observed_at"])
                .tz_convert("Asia/Tokyo")
                .tz_localize(None)
            )
            availability[pd.Timestamp(day)] = observed.normalize() + pd.Timedelta(
                days=1
            )
    group = x.groupby("horse_id")[cols]
    stacks = {k: [] for k in cols if k != "day"}
    for j in range(1, 9):
        p = group.shift(j)
        good = p.day.notna() & ((x.day - p.day).dt.days >= 7) & p.role.notna()
        effective = p.day.map(availability)
        good &= effective.isna() | x.day.ge(effective)
        assert (p.loc[good, "day"] < x.loc[good, "day"]).all()
        for k in stacks:
            stacks[k].append(p[k].where(good).to_numpy(dtype=float))
    h = {k: np.stack(v, axis=1) for k, v in stacks.items()}
    del stacks
    hist = {}
    front = h["role"] == 1
    back = h["role"] == 0

    def avg(mask, value):
        ok = mask & np.isfinite(value)
        return np.where(ok, value, 0).sum(1) / np.maximum(1, ok.sum(1))

    for name, mask in [
        ("all", front | back),
        ("lead", front),
        ("chase", back),
        ("deep", h["final_corner"] > 3),
        (
            "same",
            (h["track_code"] == x.track_code.to_numpy()[:, None])
            & (abs(h["distance"] - x.distance.to_numpy()[:, None]) <= 200),
        ),
        ("strong_end", back & (h["closing_rank"] <= 1 / 3)),
    ]:
        n = mask.sum(1)
        hist[name + "_n"] = n
        hist[name + "_top"] = (np.where(mask, h["placed"], 0).sum(1) + 0.6) / (n + 3)
        hist[name + "_perf"] = avg(mask, h["performance"])
        if name in ("chase", "lead", "all"):
            for c in ["progress", "drive", "closing_rank", "speedgap"]:
                hist[name + "_" + c] = avg(mask, h[c])
    for i, k in enumerate(SCENES):
        m = h["scenario"] == i
        for name, mask in [("total", m), ("lead", m & front), ("chase", m & back)]:
            n = mask.sum(1)
            hist[k + "_" + name + "_n"] = n
            hist[k + "_" + name + "_top"] = (
                np.where(mask, h["placed"], 0).sum(1) + 0.6
            ) / (n + 3)
            hist[k + "_" + name + "_rel"] = (
                np.where(mask, h["performance"], 0).sum(1) - hist["all_perf"] * n
            ) / (n + 3)
    out = pd.DataFrame(hist)
    x = pd.concat([x, out], axis=1)
    return x, list(out)


def fit(df, train, test, cols):
    # Condition on role and pace using past outcomes. Overwrite both columns
    # for every test row *before* inference. No factual test label used.
    ds = lgb.Dataset(
        df.loc[train, cols].to_numpy(float),
        label=df.loc[train, "placed"].to_numpy(float),
        categorical_feature=[cols.index(c) for c in ["venue", "route"]],
    )
    model = lgb.train(
        dict(
            objective="binary",
            learning_rate=0.075,
            num_leaves=15,
            min_data_in_leaf=150,
            lambda_l2=8,
            deterministic=True,
            force_col_wise=True,
            num_threads=1,
            verbosity=-1,
            seed=1211,
        ),
        ds,
        num_boost_round=85,
    )
    a = df.loc[test, [k for k in cols if k not in ("role", "scenario")]].copy()
    pred = {}
    for i, k in enumerate(SCENES):
        for j, r in enumerate(["chase", "lead"]):
            a["scenario"] = i
            a["role"] = j
            pred[r + "_" + k] = model.predict(a[cols].to_numpy(float), num_threads=1)
    return pred


def main():
    OUT.mkdir(exist_ok=True)
    z, _ = sc.load()
    df = f.data()
    df = df.merge(race_bins(df), on="race_id", how="left", validate="m:1")
    df, hist = history(df)
    df["eval"] = df.race_id.isin(z.race_id)
    assert df["eval"].sum() == len(z)
    meta = []
    for year in range(2021, 2027):
        train = df.year.between(2018, year - 1) & df.role.notna()
        test = df.year.eq(year) & df["eval"]
        assert df.loc[train, "race_date"].max() < str(year)
        for prefix, cols in [("base_", BASE), ("", BASE + hist)]:
            pred = fit(df, train, test, cols)
            for k, v in pred.items():
                df.loc[test, prefix + k] = v
        meta.append(
            dict(
                year=year,
                rows=int(train.sum()),
                races=int(df.loc[train, "race_id"].nunique()),
                last=df.loc[train, "race_date"].max(),
                tested=int(test.sum()),
            )
        )
        print(meta[-1], flush=True)
    cols = (
        [a + k for k in pred for a in ("", "base_")]
        + ["refsec"]
        + ["p_" + k for k in SCENES]
        + ["null_" + k for k in SCENES]
    )
    u = z[f.key + ["pos"]].merge(
        df.loc[df["eval"], f.key + cols + hist], on=f.key, how="left", validate="1:1"
    )
    assert u[cols].notna().all().all() and np.allclose(
        u[["p_" + k for k in SCENES]].sum(axis=1), 1
    )
    for pre in ("base_", ""):
        for r in ["lead", "chase"]:
            u[pre + r] = sum(u["p_" + k] * u[pre + r + "_" + k] for k in SCENES)
        for k in SCENES + ["mix"]:
            suffix = "_" + k if k != "mix" else ""
            u[pre + "prob_" + k] = (
                u.pos * u[pre + "lead" + suffix]
                + (1 - u.pos) * u[pre + "chase" + suffix]
            )
    assert u.prob_mix.between(0, 1).all()
    u.drop(columns="pos").to_parquet(OUT / "forecast.parquet", index=False)
    y = z[f.key].merge(
        df.loc[
            df["eval"],
            f.key
            + [
                "role",
                "scenario",
                "seconds",
                "early",
                "final_corner",
                "finish",
                "placed",
            ],
        ],
        on=f.key,
        how="left",
        validate="1:1",
    )
    y.to_parquet(OUT / "observed.parquet", index=False)
    s.eh.write(
        OUT / "fits.json",
        dict(
            folds=meta,
            base=BASE,
            extra=hist,
            hashes={
                str(p): s.eh.sha(p)
                for p in [
                    Path(__file__),
                    Path(sc.__file__),
                    f.OUT / "fits.json",
                    OUT / "observed.parquet",
                    OUT / "forecast.parquet",
                ]
            },
        ),
    )


if __name__ == "__main__":
    main()
