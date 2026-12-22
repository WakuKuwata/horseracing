"""Second question: which position has historically beaten a comparable horse's expected finish?"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from position_panel import OUT, check, f, raw_data, s, write

keys = "distance track_code field_size age relative_idm_rank idm_vs_field previous_days_ago form_time_gap_km_mean3 form_early_pos_frac_mean3".split()
features = keys + "group grade race_pressure draw venue month".split()


def histories():
    r = raw_data()
    a = pd.concat(
        [
            pd.read_parquet(k, columns=f.key + keys + ["joken_code", "venue_code"])
            for k in s.p.FILES
        ]
    )
    for k in keys:
        a[k] = a[k].astype(float)
    a["grade"] = a.joken_code.map(
        {"A1": 0, "A3": 1, "05": 2, "10": 3, "16": 4, "OP": 5}
    )
    a["venue"] = a.venue_code.astype(int)
    a["month"] = a.race_date.str[5:7].astype(int)
    a["draw"] = (a.horse_number.astype(float) - 1) / (a.field_size - 1)
    r = r.merge(
        a[f.key + keys + ["grade", "venue", "month", "draw"]],
        on=f.key,
        how="left",
        validate="1:1",
    )
    assert (r.idx == r.index).all()
    r["year"] = r.date.dt.year
    r["group"] = r.role
    r["race_pressure"] = r.fight
    r["performance"] = (1 - (r.finish - 1) / (r.old_n - 1)).where(r.finish.gt(0))
    ok = r.performance.notna() & r.role.ge(0) & r.grade.notna()
    folds = []
    for year in range(2017, 2027):
        train = ok & r.date.le(pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7))
        te = ok & r.year.eq(year)
        x = r.loc[train, features].to_numpy(np.float32)
        d = lgb.Dataset(
            x,
            label=r.loc[train, "performance"].to_numpy(float),
            categorical_feature=[features.index("group"), features.index("venue")],
        )
        m = lgb.train(
            dict(
                objective="regression",
                num_threads=1,
                deterministic=True,
                force_col_wise=True,
                num_leaves=12,
                min_data_in_leaf=100,
                learning_rate=0.11,
                max_bin=63,
                verbosity=-1,
                seed=1211,
            ),
            d,
            num_boost_round=36,
        )
        r.loc[te, "expected"] = m.predict(
            r.loc[te, features].to_numpy(np.float32), num_threads=1
        )
        folds.append(
            dict(year=year, n=int(train.sum()), end=r.loc[train, "race_date"].max())
        )
        print(folds[-1], flush=True)
    r["resid"] = r.performance - r.expected
    return r, folds


def main():
    check(OUT / "scored.json")
    r, folds = histories()
    t = pd.read_parquet(
        OUT / "replay.parquet",
        columns=f.key
        + ["clash", "eligible", "field_size", "known", "role_runs"]
        + ["pos" + str(i) for i in range(5)],
    )
    t["date"] = pd.to_datetime(t.race_date).astype("datetime64[ns]")
    t["i"] = t.index
    r["known"] = r.known.astype("datetime64[ns]")
    t["horse_id"] = t.horse_id.astype("string")
    r["horse_id"] = r.horse_id.astype("string")
    v = (
        pd.merge_asof(
            t[["horse_id", "date", "i"]].sort_values("date"),
            r[["horse_id", "known", "idx", "date"]]
            .rename(columns={"date": "past"})
            .sort_values(["known", "past"]),
            by="horse_id",
            left_on="date",
            right_on="known",
            direction="backward",
        )
        .sort_values("i")
        .reset_index(drop=True)
    )
    assert (v.known.eq(t.known) | v.known.isna() & t.known.isna()).all()
    ids = pd.factorize(pd.concat([r.horse_id, t.horse_id], ignore_index=True))[0]
    ix = v.idx.fillna(-1).to_numpy(int)[:, None] - np.arange(8)
    valid = (ix >= 0) & (ids[: len(r)][ix] == ids[len(r) :, None])

    def get(name):
        return np.where(valid, r[name].to_numpy(float)[ix], np.nan)

    group = get("role")
    assert np.array_equal((group >= 0).sum(1), t.role_runs)
    residual = get("resid")
    clash = get("fight")
    # Discount older observations. Similar pressure has up to twice the weight.
    weights = (0.85 ** np.arange(8))[None, :] * (
        1 - 0.5 * np.abs(np.nan_to_num(clash, nan=0.5) - t.clash.to_numpy()[:, None])
    )
    avail = np.isfinite(residual)
    common = (np.nan_to_num(residual) * weights).sum(1) / ((weights * avail).sum(1) + 2)
    out = t[f.key].copy()
    for k in range(5):
        x = (group == k) & avail
        w = weights * x
        out["seen" + str(k)] = x.sum(1)
        out["effect" + str(k)] = ((np.nan_to_num(residual) - common[:, None]) * w).sum(
            1
        ) / (w.sum(1) + 2)
    counts = out[["seen" + str(i) for i in range(5)]].to_numpy()
    effects = out[["effect" + str(i) for i in range(5)]].to_numpy()
    prob = t[["pos" + str(i) for i in range(5)]].to_numpy()
    seen = (counts > 0) & (prob > 0)
    best = np.where(seen, effects, -np.inf).argmax(1)
    out["distinct"] = seen.sum(1)
    out["speciality"] = np.where(out.distinct.ge(2), best, -1)
    out["effect_peak"] = effects[np.arange(len(t)), best]
    out["p_special"] = np.where(
        out.distinct.ge(2), prob[np.arange(len(t)), best], np.nan
    )
    out["weighted"] = (prob * effects).sum(1)
    out["evidence_n"] = counts[np.arange(len(t)), best]
    out["residual_now"] = (
        t[f.key].merge(r[f.key + ["resid"]], on=f.key, how="left", validate="1:1").resid
    )
    # Save the evaluation outcome separately.
    out[f.key + ["residual_now"]].to_parquet(
        OUT / "residual_truth.parquet", index=False
    )
    out.drop(columns="residual_now").to_parquet(OUT / "speciality.parquet", index=False)
    write(
        "speciality.json",
        [
            Path(__file__),
            OUT / "scored.json",
            OUT / "speciality.parquet",
            OUT / "residual_truth.parquet",
        ],
        folds=folds,
        features=features,
    )


if __name__ == "__main__":
    main()
