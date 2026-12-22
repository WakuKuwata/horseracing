"""Train annually. Observed positions condition training labels only; score every scenario."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import position_panel as p

OUT = p.OUT
base = "age field_size cls distance track_code venue month route carried_weight frame draw previous_days_ago relative_idm_rank idm_vs_field form_first3f_frac_mean3 form_first3f_frac_last form_last3f_frac_mean3 form_early_pos_frac_mean3 form_time_gap_km_mean3 form_finish_gain_frac_mean3 previous prev_early recent_pos early_gap prev_finish trip_change surface_pair past_win past_top past_gain runs avg_pos".split()
pressure = "rival_fast speed_pct rail_pressure outer_pressure pace_gap other_ability matched adjacent strong_front near_pairs avg_speed best_speed dispersion evidence top_gap closers".split()
fatigue = "late_delta slow_rate tough_win press_late led_slow".split()
history = ["count", "victory", "podium", "move", "cost", "busy"]


def model(x, cols, y, train, rounds=44, multi=False):
    cfg = dict(
        objective="multiclass" if multi else "binary",
        num_threads=1,
        learning_rate=0.095,
        num_leaves=12,
        min_data_in_leaf=100,
        max_bin=63,
        lambda_l2=5,
        force_col_wise=True,
        deterministic=True,
        verbosity=-1,
        seed=1211,
    )
    if multi:
        cfg["num_class"] = 5
    train = np.asarray(train)
    mat = x[cols].to_numpy(dtype=np.float32)[train]
    ds = lgb.Dataset(
        mat,
        label=np.asarray(y)[train],
        categorical_feature=[
            i
            for i, k in enumerate(cols)
            if k in ["venue", "route", "surface_pair", "assumed"]
        ],
    )
    return lgb.train(cfg, ds, num_boost_round=rounds)


def predict(m, x, cols):
    return m.predict(x[cols].to_numpy(dtype=np.float32), num_threads=1)


def situate(x, k):
    x = x.copy()
    x["assumed"] = k
    for name in history:
        a = x[[name + str(i) for i in range(5)]].to_numpy()
        x[name + "_here"] = a[np.arange(len(x)), k]
    x["rate_here"] = (x.victory_here + 0.4) / (x.count_here + 5)
    x["top_here"] = (x.podium_here + 1) / (x.count_here + 5)
    return x


def main():
    p.check(OUT / "inputs.json")
    q = pd.read_parquet(OUT / "panel.parquet")
    q["day"] = pd.to_datetime(q.race_date)
    q["valid"] = q.role.between(0, 4)
    q["fitrole"] = q.role.where(q.valid, 0).astype(int)
    # The pacing prediction has its own prior-year folds, including the training set for stage two.
    races = q.drop_duplicates("race_id").copy()
    racecols = (
        p.f.course
        + "fast_count last_count near_pairs strong_front avg_speed dispersion best_speed top_gap evidence closers".split()
    )
    for yr in range(2019, 2027):
        tr = (
            races.day.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7))
            & races.fight.notna()
        )
        te = races.year.eq(yr)
        m = model(races, racecols, races.fight, tr, 28)
        races.loc[te, "clash"] = predict(m, races[te], racecols)
    q["clash"] = q.race_id.map(races.set_index("race_id").clash)
    q = q[q.year.ge(2019)].reset_index(drop=True)
    q = situate(q, q.fitrole.to_numpy())
    assert q.clash.notna().all()
    scenarios = (
        base
        + pressure
        + fatigue
        + ["clash", "assumed"]
        + [k + "_here" for k in history]
        + ["rate_here", "top_here"]
    )
    entry = base + pressure + ["clash"] + ["count" + str(i) for i in range(5)]
    # Omit role histories and opponent information in the personal-only reference.
    reference = base + ["assumed"]
    folds = []
    frames = []
    for yr in range(2021, 2027):
        tr = q.day.le(pd.Timestamp(yr, 1, 1) - pd.Timedelta(days=7)) & q.valid
        te = q.year.eq(yr) & q.evaluate
        x = q[te].reset_index(drop=True)
        assert q.loc[tr, "year"].max() < yr
        folds.append(
            dict(
                year=yr,
                train=int(tr.sum()),
                last=q.loc[tr, "race_date"].max(),
                test=len(x),
            )
        )
        print(folds[-1], flush=True)
        out = x[
            p.f.key
            + "distance track_code cls field_size frame draw runs role_runs previous recent prev_early known trip_change rival_fast speed_pct matched adjacent clash led_slow slow_rate".split()
            + [k + str(i) for k in history for i in range(5)]
        ].copy()
        for tag, cols in [("personal", base), ("pos", entry)]:
            m = model(q, cols, q.fitrole, tr, 31, True)
            probs = predict(m, x, cols)
            assert np.allclose(probs.sum(1), 1)
            for k in range(5):
                out[tag + str(k)] = probs[:, k]
        print("positions", yr, flush=True)
        for name, y, cols in [
            ("direct", "won", base + pressure + fatigue + ["clash"]),
            ("basic", "won", reference),
            ("win", "won", scenarios),
            ("drain", "fade", scenarios),
        ]:
            m = model(q, cols, q[y], tr & q[y].notna(), 52)
            if name == "direct":
                out["direct"] = predict(m, x, cols)
            else:
                for k in range(5):
                    what = situate(x, k)
                    out[name + str(k)] = predict(m, what, cols)
        frames.append(out)
    h = pd.concat(frames, ignore_index=True)
    assert len(h) == 60205 and not h.duplicated(p.f.key).any()
    h.to_parquet(OUT / "predictions.parquet", index=False)
    p.write(
        "fits.json",
        [Path(__file__), OUT / "inputs.json", OUT / "predictions.parquet"],
        folds=folds,
        entry=entry,
        scenario=scenarios,
        reference=reference,
        racecols=racecols,
    )


if __name__ == "__main__":
    main()
