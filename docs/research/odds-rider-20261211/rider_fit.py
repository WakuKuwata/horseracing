"""Out-of-year starter, escape, fallback, and winner models."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rider_features import basic, changes, pilots, starts, styles
from rider_inputs import KEY, OUT, check, save


def fit(z, train, cols, target, classes=1, rounds=42):
    cfg = dict(
        objective="binary" if classes == 1 else "multiclass",
        deterministic=True,
        num_leaves=12,
        learning_rate=0.10,
        min_data_in_leaf=110,
        max_bin=63,
        lambda_l2=6,
        verbosity=-1,
        num_threads=1,
        force_col_wise=True,
        seed=1234,
    )
    if classes > 1:
        cfg["num_class"] = classes
    t = z.loc[train, cols].to_numpy(np.float32)
    return lgb.train(
        cfg,
        lgb.Dataset(
            t,
            label=z.loc[train, target].to_numpy(float),
            categorical_feature=[
                i
                for i, c in enumerate(cols)
                if c in ["venue", "surface_pair", "route", "scenario"]
            ],
        ),
        num_boost_round=rounds,
    )


def apply(m, x, cols):
    return m.predict(x[cols].to_numpy(np.float32), num_threads=1)


def main():
    check(OUT / "features.json")
    z = pd.read_parquet(OUT / "features.parquet")
    z["scenario"] = np.select([z.early.eq(1), z.early.le(3)], [0, 1], default=2)
    z["behind"] = (
        z.recent_pos.le(0.4)
        & z.early.gt(3)
        & ((z.early - 1) / (z.field_size - 1) - z.recent_pos >= 0.18)
    )
    z["trouble"] = (
        (z.behind | (z.fade.eq(1) & z.gap.le(0.2) & z.fight.eq(1))) & z.won.eq(0)
    ).astype(int)
    z["cold"] = z.gap.ge(0.8).astype(int)
    years = []
    all_cols = basic + starts + pilots + changes + styles
    sets = dict(
        base=basic,
        full=all_cols,
        no_rider=basic + starts + styles[:-1],
        no_switch=basic + starts + pilots + styles,
        no_start=basic + pilots + [k for k in changes if k != "start_change"] + styles,
        no_style=basic + starts + pilots + changes,
    )
    frames = []
    for year in range(2021, 2027):
        tr = z.day.le(pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7))
        te = z[z.year.eq(year) & z.evaluate].copy()
        assert z[tr].year.max() < year
        years.append(
            dict(
                year=year,
                last=z.loc[tr, "race_date"].max(),
                train=int(tr.sum()),
                test=len(te),
            )
        )
        q = te[
            KEY
            + "rider prev_id refprev recent_pos role_runs rider_n habit count0 count1 previous_days_ago trip_change early_gap expected expected_lead ref_win".split()
            + starts
            + pilots
            + changes
            + styles
        ].copy()
        q = q.loc[:, ~q.columns.duplicated()]
        for name, cols in sets.items():
            m = fit(z, tr & z.won.notna(), cols, "won", rounds=53)
            w = apply(m, te, cols)
            q["p_" + name] = w / pd.Series(w, index=te.index).groupby(
                te.race_id
            ).transform("sum")
        for name, cols in [("base", basic), ("full", all_cols)]:
            for label, valid in [
                ("cold", z.gap.notna()),
                (
                    "trouble",
                    z.recent_pos.notna() & z.valid & z.fade.notna() & z.gap.notna(),
                ),
            ]:
                q[label + "_" + name] = apply(
                    fit(z, tr & valid, cols, label, rounds=32), te, cols
                )
            p = apply(fit(z, tr & z.valid, cols, "scenario", 3, 32), te, cols)
            q["escape_" + name] = p[:, 0]
            q["front_" + name] = p[:, 0] + p[:, 1]
            if name == "full":
                expanded = cols + ["scenario"]
                win = fit(z, tr & z.valid & z.won.notna(), expanded, "won", rounds=60)
                for i, k in enumerate(["led", "tracked", "held"]):
                    q["chance_" + k] = apply(win, te.assign(scenario=i), expanded)
                v = (
                    q[["chance_led", "chance_tracked", "chance_held"]].to_numpy() * p
                ).sum(axis=1)
                q["p_mix"] = v / pd.Series(v, index=te.index).groupby(
                    te.race_id
                ).transform("sum")
        print(year, years[-1], flush=True)
        frames.append(q)
    v = pd.concat(frames)
    assert len(v) == 60205 and not v.duplicated(KEY).any()
    for c in [k for k in v if k.startswith("p_")]:
        assert np.allclose(v.groupby("race_id")[c].sum(), 1)
    v.to_parquet(OUT / "forecast.parquet", index=False)
    save(
        "fit",
        [Path(__file__), OUT / "features.json", OUT / "forecast.parquet"],
        sets=sets,
        folds=years,
    )


if __name__ == "__main__":
    main()
