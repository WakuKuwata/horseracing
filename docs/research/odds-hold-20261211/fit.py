"""Prior-year only forecasts. Current race odds are never included here."""

from pathlib import Path
import hashlib
import json
import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "artifacts/jrdb-morning-dataset"
OUT = ROOT / "odds-hold-20261211-v1"
KEY = "race_id race_date horse_id horse_number".split()
CONFIG = dict(
    objective="binary",
    learning_rate=0.09,
    num_leaves=12,
    min_data_in_leaf=100,
    max_bin=63,
    lambda_l2=5,
    num_threads=1,
    force_col_wise=True,
    deterministic=True,
    seed=1211,
    verbosity=-1,
)
GROUPS = {
    "base": "d_p d_rank field_size cls track_code distance age",
    "running": "reach_avg start_avg start_idx start_delay gap_avg fast_avg expected_pos reach_n three_avg hold_avg jump_avg convert_n convert_avg convert_hits joint_n joint_avg joint_hits behind_avg pace_hold_avg sweep_avg middle_avg trip_joint course_joint surface_joint spread_avg mid_gain_avg",
    "finish": "prev_finish relative_idm_rank past_top form_time_gap_km_mean3 late_fastest_avg power_surge_avg power_attack_avg power_attack_recent power_finish_edge_avg hold_sustain_avg hold_resist_avg hold_finishwin_avg hold_finishwin_n rally_recovery_avg rally_drop_avg back_chaser_avg",
    "context": "venue month layout draw frame trip_change previous_days_ago carried_weight rival_fast rival_reach inside_speed inside outside other_high margin near urge opponent_work rivals_back_chaser_avg rivals_power_surge_avg threat_power_blade_avg strong_rivals hill straight",
    "connections": "work finish workout_rank work_change finish_change switch trainer jockey team prep ride sire dam idm_change intent ped_speed pilot_sustained yard_sustained dam_sustained sire_sustained",
}
GROUPS = {k: v.split() for k, v in GROUPS.items()}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def folder(d):
    return ROOT / f"odds-{d}-20261211-v1"


def panels():
    used = {}
    x = pd.DataFrame()
    features = sum(GROUPS.values(), [])
    for d, labels in [
        ("break", ["available", "year", "evaluate", "won"]),
        ("corner", "reach convert behind s3 s4 last_avail".split()),
        ("stretch", ["history_date"]),
    ]:
        meta = json.loads(
            (folder(d) / ("fit.json" if d == "break" else "panel.json")).read_text()
        )
        path = folder(d) / "panel.parquet"
        used[d] = sha(path)
        assert used[d] == next(
            v for k, v in meta["hashes"].items() if k.endswith("panel.parquet")
        )
        valid = (
            meta["base"]
            + meta.get("extra", [])
            + sum(meta.get("groups", {}).values(), [])
        )
        cols = [k for k in features if k in valid and (d == "break" or k not in x)]
        y = pd.read_parquet(path, columns=KEY + cols + labels)
        if d == "break":
            x = y
        else:
            x = x.merge(y, on=KEY, how="left", validate="1:1")
    assert set(features) <= set(x.columns) and x.evaluate.sum() == 59600
    assert (x.convert.notna() == x.reach.eq(1)).all() and (
        x.behind.notna() == x.reach.eq(0)
    ).all()
    assert x.convert.dropna().eq(x.loc[x.convert.notna(), "won"]).all()
    for k in ["last_avail", "history_date"]:
        assert (
            x[k].isna() | (pd.to_datetime(x[k]) <= pd.to_datetime(x.race_date))
        ).all()
    x["stay"] = (
        ((x.s3 <= 3) & (x.s4 <= 3)).astype(float).where(x.s3.notna() & x.s4.notna())
    )
    x["finish_stay"] = x.won.where(x.stay.eq(1))
    return x, used


def main():
    OUT.mkdir(exist_ok=True)
    x, used = panels()
    tasks = {
        k: (k, list(GROUPS))
        for k in ["reach", "convert", "behind", "stay", "finish_stay"]
    }
    tasks.update({"base_" + k: (k, ["base"]) for k in ["reach", "convert", "behind"]})
    for g in list(GROUPS)[1:]:
        tasks["drop_" + g] = ("convert", [k for k in GROUPS if k != g])
    folds = []
    pred = []
    imp = []
    for year in range(2021, 2027):
        tr = x.available.lt(pd.Timestamp(year, 1, 1))
        te = x.evaluate & x.year.eq(year)
        assert x.loc[tr, "year"].max() < year and not (tr & te).any()
        t = x.loc[te, KEY].copy()
        stats = dict(year=year, last=x.loc[tr, "race_date"].max(), test=len(t))
        for name, (label, groups) in tasks.items():
            cols = sum([GROUPS[k] for k in groups], [])
            mask = tr & x[label].notna()
            y = x.loc[mask, label].to_numpy(float)
            stats[name] = [len(y), int(y.sum())]
            ds = lgb.Dataset(
                x.loc[mask, cols].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=cols,
                categorical_feature=[k for k in ["venue"] if k in cols],
            )
            model = lgb.train(CONFIG, ds, num_boost_round=40)
            t[name] = model.predict(
                x.loc[te, cols].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            if name in ["reach", "convert", "finish_stay"]:
                for k, v in zip(cols, model.feature_importance(importance_type="gain")):
                    imp.append(dict(year=year, model=name, feature=k, gain=v))
            if name in ["convert", "reach"]:
                model.save_model(str(OUT / f"{name}-{year}.txt"))
        pred.append(t)
        folds.append(stats)
        print(year, len(t), stats["convert"], flush=True)
    result = pd.concat(pred, ignore_index=True)
    assert (
        not result.duplicated(KEY).any()
        and len(result) == 59600
        and np.isfinite(result[list(tasks)]).all().all()
    )
    result.to_parquet(OUT / "pred.parquet", index=False)
    pd.DataFrame(imp).to_csv(HERE / "importance.csv", index=False)
    (HERE / "fit.json").write_text(
        json.dumps(
            dict(
                inputs=used,
                features=GROUPS,
                models=tasks,
                config=CONFIG,
                folds=folds,
                pred=sha(OUT / "pred.parquet"),
                script=sha(Path(__file__)),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
