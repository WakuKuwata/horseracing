"""Research only. Learn historical market disagreements, then check actual residuals."""

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm, false_discovery_control
from .market_progress import c, K, EVENTS, OUT as PREV, DOC

OUT = PREV.parent / "gap-research-v1"
CUT = "2025-07-01"
PRIOR = ["2024-07-01", "2025-01-01", CUT, "2026-01-01", "2026-07-01"]
PRICE_GROUPS = {"reference_odds", "past_odds"}


def data():
    proof = c.sealed(c.read(PREV / "report.json"), "report_sha")
    info = c.sealed(c.read(OUT / "inputs.json"), "input_sha")
    assert c.file_sha(PREV / "adopted.parquet") == proof["predictions"]
    assert c.file_sha(PREV / "prices.parquet") == proof["prices"]
    assert c.file_sha(OUT / "inputs.parquet") == info["sha"]
    a = pd.read_parquet(
        PREV / "adopted.parquet",
        columns=K + ["surface"] + EVENTS + ["new_" + e for e in EVENTS],
    )
    b = pd.read_parquet(PREV / "prices.parquet", columns=K + ["odds10_win"])
    x = pd.read_parquet(OUT / "inputs.parquet")
    assert (
        c.file_sha(OUT / "hurdle.parquet")
        == "292d9952b95a0b578ca08e76d8ac9919a17c78c416e67fa1bbecde4af73cf89c"
    )
    h = pd.read_parquet(OUT / "hurdle.parquet")
    groups = {f: g for g, fs in info["groups"].items() for f in fs}
    assert set(x) == set(K + list(groups))
    assert all(f.startswith("hurdle_") for f in set(h) - set(K))
    groups.update({f: "jump_extra" for f in h if f not in K})
    z = (
        a.merge(b, on=K, how="left", validate="1:1")
        .merge(x, on=K, validate="1:1")
        .merge(h, on=K, how="left", indicator=True, validate="1:1")
    )
    assert (z._merge.eq("both") == z.surface.eq("obstacle")).all() and len(h) == 3777
    assert len(z) == len(a) == len(x) == 126422
    assert z.odds10_win.count() == len(b)
    by = z.groupby("race_id")
    assert by.odds10_win.count().isin([0]).eq(by.odds10_win.count().ne(by.size())).all()
    inv = 1 / z.odds10_win
    z["gap"] = np.log(inv / inv.groupby(z.race_id).transform("sum") / z.new_win)
    z["size_field"] = by.new_win.transform("size")
    z["period"] = np.searchsorted(PRIOR, z.race_date.to_numpy(str), side="right")
    z["p_rank"] = by.new_win.rank(ascending=False)
    return z, groups


def paired(q, flag, y):
    # Within each half-year, field-size class and 1pp win stratum.
    # Equivalent to OLS of y on flag plus stratum fixed effects.
    m = np.isfinite(flag) & np.isfinite(y)
    idx, day = q["bins"][m], q["day"][m]
    if not len(idx):
        return np.nan, np.nan, 0, 0, 0
    x = flag[m].astype(float)
    v = y[m]
    n = np.bincount(idx)

    def center(a):
        return a - (np.bincount(idx, weights=a) / n.clip(1))[idx]

    t = center(x)
    keep = t != 0
    ss = t @ t
    if ss < 3:
        return np.nan, np.nan, 0, 0, 0
    dv = center(v)
    b = t @ dv / ss
    u = np.bincount(day, weights=t * (dv - b * t))
    days = np.count_nonzero(np.bincount(day[keep]))
    se = np.linalg.norm(u) / ss * np.sqrt(days / max(1, days - 1))
    return b, se, int(x[keep].sum()), int((1 - x[keep]).sum()), days


def arrays(z):
    # Use separate calendar halves; seven runners or fewer have two paid places.
    field = np.digitize(z.size_field, [8, 12, 16])
    return dict(
        day=pd.factorize(z.race_date)[0],
        bins=pd.factorize((z.period * 4 + field) * 101 + (100 * z.new_win).astype(int))[
            0
        ],
        gap=z.gap.to_numpy(float),
        **{e: z[e].to_numpy(float) - z["new_" + e].to_numpy(float) for e in EVENTS},
    )


def contrast(q, flag, tag=""):
    d = {}
    for e in ("gap", *EVENTS):
        b, se, hi, lo, days = paired(q, flag, q[e])
        key = tag + e
        d.update({key: b, key + "_se": se})
        if e in ("gap", "win"):
            d.update({key + "_hi": hi, key + "_lo": lo, key + "_days": days})
    return d


def explain(surface, z, features, groups):
    """Fit auxiliary models on past prices only. No finishing positions used."""
    base = z[["new_win", "new_top2", "new_place", "p_rank", "size_field"]].to_numpy(
        float
    )
    real = [f for f in features if groups[f] not in PRICE_GROUPS]
    modes = {
        "base": [],
        "jrdb": real,
        "full": features,
        "preparation": [f for f in real if groups[f] in ("preparation", "cha", "cyb")],
        "rider": [f for f in real if groups[f] == "connections"],
        "history": [
            f
            for f in real
            if groups[f]
            in (
                "form",
                "history",
                "pace",
                "obstacle",
                "jump_extra",
                "relative",
                "rest",
                "transition",
                "ability",
                "start",
            )
        ],
        "fixed_only": [f for f in features if groups[f] == "reference_odds"],
    }
    if surface != "obstacle":
        modes["past_only"] = [
            f for f in features if groups[f] == "past_odds" and f != "past_vs_reference"
        ]
    y = z.gap.to_numpy(float)
    runs = []
    parts = []
    importance = []
    for i, start in enumerate(PRIOR, 1):
        fit = (
            z.race_date.lt(
                str((pd.Timestamp(start) - pd.Timedelta(7, "D")).date())
            ).to_numpy(bool)
        ) & np.isfinite(y)
        test = z.period.eq(i).to_numpy(bool)
        row = z.loc[test, K + ["surface", "period", "gap"]].copy()
        for mode, fs in modes.items():
            a = np.column_stack([base, z[fs].to_numpy(float)])
            params = dict(
                objective="regression",
                learning_rate=0.07,
                num_leaves=7,
                min_data_in_leaf=25 if surface == "obstacle" else 100,
                lambda_l2=10.0,
                num_threads=1,
                force_col_wise=True,
                deterministic=True,
                verbosity=-1,
            )
            model = lgb.train(
                params,
                lgb.Dataset(a[fit], label=y[fit]),
                num_boost_round=40 if surface == "obstacle" else 95,
            )
            row[mode] = model.predict(a[test], num_threads=1)
            if mode in ("jrdb", "full"):
                contrib = model.predict(a[test], num_threads=1, pred_contrib=True)
                np.testing.assert_allclose(contrib.sum(1), row[mode], atol=1e-7)
                for f, value in zip(fs, np.abs(contrib[:, 5:-1]).mean(0), strict=True):
                    importance.append(
                        dict(
                            surface=surface,
                            half=start,
                            mode=mode,
                            feature=f,
                            group=groups[f],
                            mean_abs_shap=value,
                        )
                    )
        runs.append(row)
        for mode in modes:
            parts.append(
                dict(
                    surface=surface,
                    half=start,
                    mode=mode,
                    train=int(fit.sum()),
                    last_train=z.race_date[fit].max(),
                    runners=len(row),
                    priced=row.gap.count(),
                    mse=((row.gap - row[mode]) ** 2).mean(),
                )
            )
    pred = pd.concat(runs).sort_index()
    effects = []
    t = z.loc[pred.index]
    for mode in list(modes)[1:]:
        signal = pred[mode] - pred.base
        # Split on the within-race median before looking at observed results.
        above = (signal > signal.groupby(t.race_id).transform("median")).to_numpy(float)
        for label, mask in [
            ("all", pred.period > 0),
            ("priced", pred.gap.notna()),
            ("unpriced", pred.gap.isna()),
            ("late", pred.period >= 3),
        ] + [(v, pred.period == i) for i, v in enumerate(PRIOR, 1)]:
            r = t[mask]
            effects.append(
                dict(
                    surface=surface,
                    mode=mode,
                    window=label,
                    races=r.race_id.nunique(),
                    runners=len(r),
                    **contrast(arrays(r), above[mask]),
                )
            )
    return pred, parts, importance, effects


def extend(z, groups):
    by = z.groupby("race_id")

    def rank(f):
        return by[f].rank(pct=True)

    strength = rank("new_win")
    people = rank("jockey_win_rate")
    barn = rank("kyusha_index")
    work = rank("chokyo_index")
    speed = rank("idm")
    combo = (people + barn + work) / 3
    novice = z.prior_starts_since_2017.le(3)
    layoff = z.previous_days_ago.ge(60)
    change = z.changed_jockey_id.eq(1)
    x = dict(
        rider_rank=people,
        barn_rank=barn,
        work_rank=work,
        connections_work=combo,
        rider_vs_idm=people - speed,
        rider_vs_model=people - strength,
        barn_vs_model=barn - strength,
        work_vs_model=work - strength,
        team_vs_model=combo - strength,
        work_vs_clock=work - rank("cyb_workout_index"),
        barn_vs_work=barn - work,
        rider_conversion=z.jockey_win_rate / (z.jockey_show_rate + 1),
        rider_top2_only=z.jockey_rentai_rate - z.jockey_win_rate,
        rider_place_only=z.jockey_show_rate - z.jockey_rentai_rate,
        work_vs_last=rank("cyb_workout_index") - rank("cyb_week_before_index"),
        idm_vs_model=speed - strength,
        career_vs_age=rank("prior_starts_since_2017") - rank("age"),
        rider_barn=np.minimum(people, barn),
        work_barn=np.minimum(work, barn),
        rider_work=np.minimum(people, work),
        role_change=people.where(change),
        role_same=people.where(z.changed_jockey_id.eq(0)),
        recent_speed=rank("delta_idm")
        - rank(
            "previous_finish_order",
        ),
        ref_vs_model=z.ref_win - np.log(z.new_win),
        prev_vs_model=z.past_final_win_last - np.log(z.new_win),
    )
    for key, indicator in dict(
        few=novice,
        many=~novice,
        layoff=layoff,
        normal=z.previous_days_ago.lt(60),
        switch=z.changed_track_code.eq(1),
        same=z.changed_track_code.eq(0),
        poor=z.previous_finish_order.ge(6),
        young=z.age.le(3),
        older=z.age.ge(4),
        middle=z.new_win.between(0.05, 0.1),
        outsider=z.new_win.lt(0.05),
    ).items():
        for f, v in dict(
            team=combo, rider=people, barn=barn, work=work, ability=speed
        ).items():
            x[key + "_" + f] = v.where(indicator)
    groups.update(dict.fromkeys(x, "contrast"))
    groups.update(ref_vs_model="reference_odds", prev_vs_model="past_odds")
    return pd.concat([z, pd.DataFrame(x)], axis=1)


def screen(surface, z, fs, groups):
    early = (z.race_date < "2025-06-24").to_numpy(bool)
    late = (z.race_date >= CUT).to_numpy(bool)
    a, b = arrays(z[early]), arrays(z[late])
    rows = []
    for f in fs:
        v = z[f].to_numpy(float).round(8)
        values = v[early & np.isfinite(v)]
        if len(values) < 80 or np.ptp(values) == 0:
            continue
        lo, hi = np.quantile(values, [0.25, 0.75], method="nearest")
        # Compare both extremes. For ties choose a nonempty binary contrast.
        if lo == hi:
            if (values > hi).sum() >= (values < lo).sum():
                hi = values[values > lo].min()
            else:
                lo = values[values < hi].max()
        flag = np.select([v <= lo, v >= hi], [0.0, 1.0], default=np.nan)
        pre = contrast(a, flag[early], "pre_")
        post = contrast(b, flag[late])
        if (
            min(pre["pre_win_lo"], pre["pre_win_hi"], post["win_lo"], post["win_hi"])
            < 20
        ):
            continue
        rows.append(
            dict(
                surface=surface,
                feature=f,
                group=groups[f],
                low_max=lo,
                high_min=hi,
                **pre,
                **post,
            )
        )
    return rows


def results():
    z, groups = data()
    z = extend(z, groups)
    pred, folds, shap, signals, hypotheses = [], [], [], [], []
    for s, t in z.groupby("surface"):
        fs = [f for f in groups if t[f].nunique() > 1 and f != "cha_workout_index"]
        print(s, len(fs), flush=True)
        estimates, r, im, e = explain(s, t, fs, groups)
        pred.append(estimates)
        folds.extend(r)
        shap.extend(im)
        signals.extend(e)
        hypotheses.extend(screen(s, t, fs, groups))
    out = pd.concat(pred)
    out.to_parquet(OUT / "explanation.parquet", index=False)
    df = pd.DataFrame(hypotheses)
    for fields in [EVENTS, ["gap"]]:
        vals = np.column_stack(
            [2 * norm.sf(np.abs(df[e] / df[e + "_se"])) for e in fields]
        )
        df[[e + "_q" for e in fields]] = false_discovery_control(
            np.nan_to_num(vals, nan=1.0).ravel()
        ).reshape(vals.shape)
    gf = ["gap"] + EVENTS
    df["consistent"] = (
        (
            df[gf + ["pre_" + e for e in gf]].to_numpy()
            * np.sign(df.gap.to_numpy())[:, None]
        )
        > 0
    ).all(1)
    df["aligned_q10"] = (
        df.consistent
        & (df.gap_q < 0.1)
        & (df[[e + "_q" for e in EVENTS]].max(axis=1) < 0.1)
    )
    imp = (
        pd.DataFrame(shap)
        .groupby(["surface", "mode", "group", "feature"], as_index=False)
        .mean_abs_shap.mean()
    )
    tables = dict(
        screen=df,
        folds=pd.DataFrame(folds),
        signals=pd.DataFrame(signals),
        importance=imp,
    )
    files = [
        Path(__file__),
        OUT / "inputs.parquet",
        OUT / "hurdle.parquet",
        OUT / "explanation.parquet",
        PREV / "adopted.parquet",
        PREV / "prices.parquet",
    ]
    for name, table in tables.items():
        path = DOC / ("gap-research-" + name + ".csv")
        table.to_csv(path, index=False, float_format="%.10g")
        files.append(path)
    c.write(
        OUT / "analysis.json",
        c.seal(
            dict(
                files={str(p.name): c.file_sha(p) for p in files},
                split=CUT,
                folds=PRIOR,
            ),
            "analysis_sha",
        ),
    )


if __name__ == "__main__":
    results()
