"""Joint distribution over favorite failure and replacement winner, annual folds."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from position_panel import OUT as PREV
from position_panel import check, f, s

OUT = PREV.with_name("odds-transfer-20261211-v1")
key = f.key
states = ["hold", "lost", "spent", "other"]


def save(name, files, **data):
    s.eh.write(
        OUT / (name + ".json"),
        dict(**data, hashes={str(p): s.eh.sha(p) for p in files}),
    )


def scope():
    def read(k):
        return pd.read_csv(PREV / (k + ".csv"), dtype={"race_id": str})

    v = read("exclusions")
    v["fresh"] = v.unused.copy()
    for name, cols in [
        ("flags", "core_fit upper upper_wide"),
        ("post_flags", "fast shift first7 upper_fair_match"),
    ]:
        a = read(name)
        for c in cols.split():
            v[c] = v.race_id.isin(a.loc[a[c], "race_id"])
            v["fresh"] &= ~v[c]
    assert v.race_id.is_unique and len(v) == 4066
    v.to_csv(OUT / "exclusions.csv", index=False)
    return v


def panel():
    v = scope()
    orig = pd.read_parquet(
        PREV / "replay.parquet",
        columns=key
        + "low market d_p d_rank d_ev source decision class_name market_rank clash drain front_chance likely".split(),
    )
    ref = pd.concat(
        [pd.read_parquet(p, columns=key + ["ref_win"]) for p in f.s.p.FILES]
    )
    x = (
        pd.read_parquet(PREV / "panel.parquet")
        .merge(ref, on=key, validate="1:1")
        .merge(orig, on=key, how="left", validate="1:1")
    )
    assert len(x) == 387906 and x.low.notna().eq(x.evaluate).all()
    x = x.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    x["fresh"] = x.race_id.isin(v[v.fresh].race_id)
    g = x.race_id
    x["real"] = x.evaluate.astype(int)
    x["isfav"] = x.low.fillna(-x.ref_win).groupby(g).rank(method="first").eq(1)
    assert x.loc[x.isfav & x.evaluate, "market_rank"].eq(1).all()
    x["ref_share"] = np.exp(x.ref_win) / np.exp(x.ref_win).groupby(g).transform("sum")
    x["pace"] = x.form_first3f_frac_mean3.fillna(x.recent_pos)
    x["habit"] = (x.count0 + x.count1) / x.role_runs.replace(0, np.nan)
    x["leading"] = (x.recent_pos <= 0.40).astype(int)
    x["short"] = x.distance.le(1400)
    x["valid"] = x.role.ge(0) & x.fade.notna() & x.gap.notna() & x.fight.notna()
    x["winner_count"] = x.won.groupby(g).transform("sum")
    x["actual_pos"] = (x.early - 1) / (x.field_size - 1)
    x["back"] = x.leading.eq(1) & (x.actual_pos - x.recent_pos >= 0.18) & x.early.gt(3)
    x["duel"] = x.fight.eq(1) & x.gap.le(0.2)
    x["burn"] = x.duel & x.fade.eq(1)
    x["state"] = np.select([x.won.eq(1), x.burn, x.back], [0, 2, 1], default=3)
    x["state"] = x.state.where(x.valid & x.winner_count.eq(1), -1)
    profile = "real ref_share relative_idm_rank idm_vs_field age draw trip_change surface_pair recent_pos pace speed_pct role_runs habit slow_rate led_slow press_late early_gap past_gain past_top form_last3f_frac_mean3 form_time_gap_km_mean3 rail_pressure outer_pressure rival_fast adjacent matched pace_gap leading".split()
    focus = x[x.isfav].set_index("race_id")
    for k in (
        profile
        + "horse_number state back burn duel fade fight actual_pos won market d_p d_rank low drain front_chance clash".split()
    ):
        x["f_" + k] = g.map(focus[k])
    x["speed_diff"] = x.pace - x.f_pace
    x["draw_diff"] = x.draw - x.f_draw
    x["relative"] = x.relative_idm_rank - x.f_relative_idm_rank
    x["shares_lane"] = x.draw_diff.abs().le(2 / x.field_size) & x.speed_diff.abs().le(
        0.10
    )
    x["later"] = x.recent_pos - x.f_recent_pos
    x["usable"] = x.f_recent_pos.notna() & x.f_role_runs.gt(0)
    x["cut"] = pd.to_datetime(x.race_date)
    assert x.groupby("race_id").isfav.sum().eq(1).all()
    return x, profile


def fit(train, cols, y, classes=1):
    params = dict(
        objective="binary" if classes == 1 else "multiclass",
        num_threads=1,
        num_leaves=10,
        min_data_in_leaf=90,
        lambda_l2=4,
        seed=1211,
        deterministic=True,
        force_col_wise=True,
        learning_rate=0.075,
        verbosity=-1,
    )
    if classes > 1:
        params["num_class"] = classes
    a = lgb.Dataset(train[cols].to_numpy(np.float32), label=train[y].to_numpy(float))
    return lgb.train(params, a, num_boost_round=55)


def predict(m, x, cols):
    return m.predict(x[cols].to_numpy(np.float32), num_threads=1)


def condition(z, state):
    q = z.copy()
    for k, num in [("late", 1), ("dueling", 2)]:
        q[k] = np.asarray(state == num, dtype=int)
        for c in [
            "pace",
            "recent_pos",
            "draw_diff",
            "speed_diff",
            "form_last3f_frac_mean3",
            "relative_idm_rank",
            "slow_rate",
            "shares_lane",
        ]:
            q[k + "_" + c] = q[k] * q[c]
    return q


def main():
    OUT.mkdir(exist_ok=True)
    for name in ["inputs", "fits", "scored", "verified", "combined"]:
        check(PREV / (name + ".json"))
    x, profile = panel()
    print(
        x[x.evaluate & x.isfav].groupby(["source", "fresh", "usable"]).size(),
        flush=True,
    )
    common = "field_size distance track_code venue cls month route fast_count strong_front near_pairs avg_speed dispersion best_speed top_gap closers".split()
    cols = (
        common
        + profile
        + "previous_days_ago past_win prev_finish prev_early count0 count1".split()
    )
    targets = (
        common
        + profile
        + "speed_diff draw_diff relative shares_lane later previous_days_ago prev_finish prev_early past_win count0 count1".split()
        + [
            "f_" + k
            for k in "ref_share draw pace recent_pos rival_fast speed_pct slow_rate".split()
        ]
    )
    scen = list(condition(x.iloc[:1], 1).columns.difference(x.columns))
    folds = []
    preds = []
    for yr in range(2021, 2027):
        train = (
            x.cut.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7))
            & x.usable
            & x.f_state.ge(0)
        )
        tr = x[train & x.isfav]
        pairs = x[train & ~x.isfav & x.f_state.gt(0)]
        test = x[x.evaluate & x.year.eq(yr) & x.usable].copy()
        a = test[test.isfav]
        assert tr.year.max() < yr and pairs.won.sum() == tr.state.gt(0).sum()
        info = dict(
            year=yr,
            n=len(tr),
            actual=int(tr.real.sum()),
            end=tr.race_date.max(),
            states=tr.state.value_counts().to_dict(),
            pairs=len(pairs),
            test=len(a),
        )
        folds.append(info)
        print(info, flush=True)
        m = fit(tr, cols, "state", 4)
        probs = predict(m, a, cols)
        for k, name in enumerate(states):
            test["p_" + name] = test.race_id.map(
                pd.Series(probs[:, k], index=a.race_id)
            )
        other = test[~test.isfav]
        model = fit(condition(pairs, pairs.f_state), targets + scen, "won")
        direct = fit(pairs, targets, "won")
        for k, name in enumerate(states[1:] + ["direct"], 1):
            raw = (
                predict(model, condition(other, k), targets + scen)
                if k < 4
                else predict(direct, other, targets)
            )
            r = pd.Series(raw, index=other.index)
            test["q_" + name] = (r / r.groupby(other.race_id).transform("sum")).reindex(
                test.index, fill_value=0
            )
        for name in ["d_p", "market"]:
            v = test[name].where(~test.isfav, 0)
            test["q_" + name] = v / v.groupby(test.race_id).transform("sum")
        test["risk"] = test.p_lost + test.p_spent
        test["joint"] = test.p_lost * test.q_lost + test.p_spent * test.q_spent
        test["if_fail"] = test.joint / test.risk
        test["gain"] = test.if_fail - test.q_other
        test["lift"] = test.risk * test.gain
        test["joint_win"] = (
            test.joint + test.p_other * test.q_other + test.isfav * test.p_hold
        )
        test["neutral"] = test.q_direct * (1 - test.p_hold) + test.isfav * test.p_hold
        assert np.allclose(test.groupby("race_id").joint_win.sum(), 1)
        assert np.allclose(test.groupby("race_id").gain.sum(), 0)
        preds.append(test)
    z = pd.concat(preds)
    keep = (
        key
        + "source decision low market market_rank d_p d_rank d_ev year distance track_code class_name fresh short isfav recent_pos role_runs pace habit slow_rate front_chance drain clash likely speed_diff draw_diff shares_lane".split()
        + [k for k in z if k.startswith(("q_", "p_"))]
        + [
            "f_" + k
            for k in profile
            + "horse_number market d_p d_rank low drain front_chance clash".split()
        ]
        + "risk joint if_fail gain lift joint_win neutral".split()
    )
    assert len(keep) == len(set(keep))
    z[keep].to_parquet(OUT / "predictions.parquet", index=False)
    z[
        key
        + "f_state f_back f_burn f_duel f_fade f_fight f_actual_pos f_won won fade role".split()
    ].to_parquet(OUT / "labels.parquet", index=False)
    save(
        "fit",
        [
            Path(__file__),
            PREV / "panel.parquet",
            PREV / "replay.parquet",
            *f.s.p.FILES,
            OUT / "predictions.parquet",
            OUT / "labels.parquet",
            OUT / "exclusions.csv",
        ],
        folds=folds,
        inputs=cols,
        second=targets + scen,
    )


if __name__ == "__main__":
    main()
