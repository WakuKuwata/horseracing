"""Prior-year conditional forecasts and feature family tests. Do not include live odds."""

from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-turn14-20261211"
sys.path.insert(0, str(PREV))
from turn import KEY, sha, folder, prev, lgb  # noqa: E402

OUT = folder("market67")


def history(q):
    h = (
        pd.read_parquet(folder("stretch") / "history.parquet")
        .sort_values(["horse_id", "date"])
        .reset_index(drop=True)
    )
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    a = q[KEY].copy()
    a["day"] = pd.to_datetime(a.race_date).astype("datetime64[ns]")
    b = h[["horse_id", "known"]].assign(
        ix=h.index, known=h.known.astype("datetime64[ns]")
    )
    link = pd.merge_asof(
        a.assign(order=a.index).sort_values("day"),
        b.sort_values(["known", "ix"]),
        by="horse_id",
        left_on="day",
        right_on="known",
        allow_exact_matches=False,
    ).sort_values("order")
    idx = link.ix.fillna(-1).to_numpy(int)[:, None] - np.arange(3)
    code = pd.factorize(pd.concat([h.horse_id, q.horse_id], ignore_index=True))[0]
    ok = (idx >= 0) & (code[idx] == code[len(h) :, None])
    for k in ["known", "date"]:
        assert ((h[k].to_numpy()[idx] < a.day.to_numpy()[:, None]) | ~ok).all()

    def vals(y):
        return np.where(ok, y.to_numpy(float)[idx], np.nan)

    diff = vals(h.seconds_back.clip(0, 8) * 1000 / h.meters)
    rank = vals(h.late_rank / h.old_n)
    delay = vals(h.gap)
    dates = vals((h.date - pd.Timestamp("2010-01-01")).dt.days)
    front = vals(
        (h.s3.le(3) & h.s4.le(h.s3)).astype(float).where(h.s4.notna() & h.s3.notna())
    )
    rest = np.maximum(dates[:, 0] - dates[:, 1], 14)
    new = pd.DataFrame(
        dict(
            gap_prev=diff[:, 0],
            gap_improve=diff[:, 1] - diff[:, 0],
            gap_velocity=30 * (diff[:, 1] - diff[:, 0]) / rest,
            kick_gain=rank[:, 1] - rank[:, 0],
            early_gain=delay[:, 1] - delay[:, 0],
            long_gain=diff[:, 2] - diff[:, 0],
            last_hold=front[:, 0],
            last_surface=vals(h.track)[:, 0],
            last_trip=vals(h.meters)[:, 0],
            available3=ok.sum(axis=1),
        )
    )
    new["surface_change"] = (
        new.last_surface.ne(q.track_code).astype(float).where(new.last_surface.notna())
    )
    return new


def main():
    OUT.mkdir(exist_ok=True)
    path = folder("break") / "panel.parquet"
    meta = json.loads((folder("break") / "fit.json").read_text())
    assert sha(path) == next(
        v for k, v in meta["hashes"].items() if k.endswith("panel.parquet")
    )
    prior = json.loads((PREV / "fit.json").read_text())
    assert sha(folder("stretch") / "history.parquet") == prior["inputs"]["history"]
    q = pd.read_parquet(path)
    k = pd.read_parquet(folder("corner") / "panel.parquet", columns=KEY + ["s3", "s4"])
    assert sha(folder("corner") / "panel.parquet") == prior["inputs"]["corner"]
    z = q.merge(k, on=KEY, how="left", validate="1:1")
    assert z[KEY].equals(q[KEY])
    z = z.join(history(q))
    pins = {
        k: v
        for k, v in meta["hashes"].items()
        if k.endswith(("features.parquet", "december.parquet"))
    }
    assert len(pins) == 3 and all(sha(Path(k)) == v for k, v in pins.items())
    cards = pd.concat(
        [pd.read_parquet(p, columns=KEY + ["idm"]) for p in pins], ignore_index=True
    ).sort_values(["horse_id", "race_date"])
    cards["card_days"] = (
        pd.to_datetime(cards.race_date).groupby(cards.horse_id).diff().dt.days
    )
    cards["diff_idm"] = (
        cards.idm.astype(float)
        .groupby(cards.horse_id)
        .diff()
        .where(cards.card_days.ge(7))
    )
    z = z.merge(
        cards[KEY + ["card_days", "diff_idm"]], on=KEY, how="left", validate="1:1"
    )
    assert np.allclose(
        z.diff_idm.to_numpy(float, na_value=np.nan),
        z.idm_change.to_numpy(float, na_value=np.nan),
        equal_nan=True,
        atol=1e-5,
    )
    z["idm_velocity"] = z.idm_change * 30 / z.card_days.clip(lower=14)
    z["blood"] = z[["sire", "dam"]].mean(axis=1)
    z["blood_hold"] = z[["sire_sustained", "dam_sustained"]].mean(axis=1)
    z["work_rel"] = z.work - z.groupby("race_id").work.transform("mean")
    z["ready_rel"] = z.finish - z.groupby("race_id").finish.transform("mean")
    z["work_supported"] = (
        (z.workout_rank.ge(0.5) & z.finish.ge(55))
        .astype(float)
        .where(z.workout_rank.notna() & z.finish.notna())
    )
    z["fastest_rivals"] = z.rival_fast / (z.field_size - 1)
    z["growth_rivals"] = z.idm_change.gt(0).groupby(z.race_id).transform(
        "sum"
    ) - z.idm_change.gt(0).fillna(False).astype(int)
    z["unseen_rivals"] = z.runs.lt(2).groupby(z.race_id).transform("sum") - z.runs.lt(
        2
    ).fillna(False).astype(int)
    z["gap_rivals"] = z.gap_improve.round(7).gt(0.3).groupby(z.race_id).transform(
        "sum"
    ) - z.gap_improve.round(7).gt(0.3).astype(int)
    z["work_rivals"] = z.work_supported.fillna(0).groupby(z.race_id).transform(
        "sum"
    ) - z.work_supported.fillna(0)
    z["retained"] = (
        (z.s3.le(3) & z.s4.le(z.s3)).astype(float).where(z.s3.notna() & z.s4.notna())
    )
    z["convert67"] = z.won.where(z.retained.eq(1))
    z["outside67"] = z.won.where(z.retained.eq(0))
    groups = dict(
        base="d_p d_rank cls field_size age venue distance track_code frame draw carried_weight month previous_days_ago runs relative_idm_rank prev_finish past_top form_time_gap_km_mean3 layout",
        growth="card_days idm_change clock_change idm_velocity gap_prev gap_improve gap_velocity kick_gain early_gain long_gain available3 growth_rivals unseen_rivals gap_rivals",
        training="work finish workout_rank cha_workout_days_ago work_change finish_change opponent_work work_rel ready_rel work_supported work_rivals",
        blood="sire dam cross ped_speed sire_forward sire_speed sire_sustained dam_forward dam_speed dam_sustained blood blood_hold",
        trip="trip_change surface_change last_trip last_surface",
        people="switch trainer jockey team prep ride pilot_forward pilot_speed pilot_sustained young_forward young_sustained yard_speed yard_forward yard_sustained",
        pace="last_hold fastest_rivals rival_fast expected_pos reach_avg late_fastest_avg start_avg start_n gap_last gap_avg fast_avg start_delay rival_reach inside_speed intent inside outside near other_high margin",
    )
    groups = {k: v.split() for k, v in groups.items()}
    cols = sum(groups.values(), [])
    assert len(set(cols)) == len(cols) and not set(cols) & {
        "won",
        "available",
        "s3",
        "s4",
        "evaluate",
        "year",
        "start",
        "fast",
    }
    jobs = {k: (k, cols) for k in ["retained", "convert67", "outside67"]}
    jobs.update(
        {
            "no_" + g: ("convert67", [k for k in cols if k not in v])
            for g, v in groups.items()
            if g != "base"
        }
    )
    predictions = []
    folds = []
    for year in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(year, 1, 1))
        te = z.evaluate & z.year.eq(year)
        assert z.loc[tr, "year"].max() < year and not (tr & te).any()
        a = z.loc[te, KEY + cols].copy()
        a = a.rename(columns={k: "f_" + k for k in cols})
        for name, (label, features) in jobs.items():
            mask = tr & z[label].notna()
            y = z.loc[mask, label].to_numpy(float)
            ds = lgb.Dataset(
                z.loc[mask, features].to_numpy(np.float32, na_value=np.nan),
                label=y,
                feature_name=features,
                categorical_feature=["venue"],
            )
            mdl = lgb.train(prev.CONFIG, ds, num_boost_round=40)
            a[name] = mdl.predict(
                z.loc[te, features].to_numpy(np.float32, na_value=np.nan), num_threads=1
            )
            folds.append(
                dict(
                    task=name,
                    year=year,
                    train=len(y),
                    positive=int(y.sum()),
                    test=len(a),
                    last=z.loc[mask, "race_date"].max(),
                )
            )
            if name in ["retained", "convert67", "outside67"]:
                mdl.save_model(str(OUT / f"{name}-{year}.txt"))
        predictions.append(a)
        print(year, len(a), flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert not pred.duplicated(KEY).any() and len(pred) == 59600
    pred.to_parquet(OUT / "pred.parquet", index=False)
    truth = z.loc[z.evaluate, KEY + ["retained"]].merge(
        pd.read_parquet(folder("turn14") / "facts.parquet", columns=KEY + ["y_keep"]),
        on=KEY,
        validate="1:1",
    )
    assert len(truth) == 59600 and np.allclose(
        truth.y_keep, truth.retained, equal_nan=True
    )
    (HERE / "fit.json").write_text(
        json.dumps(
            dict(
                groups=groups,
                folds=folds,
                config=prev.CONFIG,
                code=sha(HERE / "model67.py"),
                panel=sha(path),
                history=prior["inputs"]["history"],
                cards=pins,
                pred=sha(OUT / "pred.parquet"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
