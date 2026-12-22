"""Train early position, winning from there, and winning from behind separately."""

from pathlib import Path

import numpy as np
import pandas as pd
import position_fit as pf
from bend_raw import OUT as BEND
from home_raw import KEY, check, s
from upside_fit import OUT as OLD
from upside_fit import abc, attach, panel

OUT = OLD.with_name("odds-break-20261211-v1")


def save(k, files, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in files})
    )


def history(z):
    # Prior years only, centered on same-field front rate and previous running style.
    raw = pd.read_parquet(
        BEND / "raw.parquet", columns=KEY + "known s1 s2 gap won".split()
    )
    card = pd.read_parquet(
        abc.SRC / "features.parquet",
        columns=KEY
        + "sire_line damsire_line trainer_id jockey_id track_code distance joken_code".split(),
    )
    h = raw.merge(card, on=KEY, validate="1:1").sort_values(["horse_id", "race_date"])
    r = h.s1.fillna(h.s2)
    h["led"] = r.le(3).astype(float).where(r.notna())
    h["quick"] = h.gap.le(0.2).astype(float).where(h.gap.notna())
    h["band"] = np.searchsorted([1300, 1750, 2050, 2450], h.distance)
    h["debut"] = h.joken_code.eq("A1").astype(int)
    h["relative"] = h.led - h.groupby("race_id").led.transform("mean")
    h["speed"] = h.quick - h.groupby("race_id").quick.transform("mean")
    g = h.groupby("horse_id")
    h["forward"] = h.relative - 0.5 * g.relative.shift().fillna(0)
    h["convert"] = h.won.where(h.led.eq(1))
    h["sustained"] = h.convert - h.groupby("race_id").convert.transform("mean")
    keys = dict(
        sire=["sire_line", "track_code", "band"],
        dam=["damsire_line", "track_code", "band"],
        pilot=["jockey_id", "track_code"],
        yard=["trainer_id", "track_code"],
        pair=["trainer_id", "jockey_id"],
        young=["trainer_id", "debut"],
        ride=["jockey_id", "debut"],
    )
    names = ["forward", "speed", "sustained"]
    batches = []
    for y, t in z.groupby("year"):
        use = h[h.known.lt(pd.Timestamp(y, 1, 1))]
        assert use.race_date.max() < str(y)
        for name, cols in keys.items():
            g = use.groupby(cols, observed=True)[names]
            stats = (g.sum() / (g.count() + 40)).add_prefix(name + "_")
            t = t.join(stats, on=cols, validate="m:1")
        batches.append(t)
    return pd.concat(batches, ignore_index=True), [
        k + "_" + c for k in keys for c in names
    ]


def data():
    for p in [BEND / "panel.json", OLD / "transfer.json"]:
        check(p)
    q, _ = panel()
    z, paths = attach(q)
    features = "layout start_idx start_delay start_avg start_last start_n gap_avg gap_last fast_avg fast_n gap_n inside_speed rival_reach".split()
    b = pd.read_parquet(
        BEND / "panel.parquet",
        columns=KEY + features + "venue frame month start fast last_avail".split(),
    )
    z = z.merge(b, on=KEY, validate="1:1")
    assert len(z) == len(q)
    assert (z.last_avail.isna() | z.last_avail.le(pd.to_datetime(z.race_date))).all()
    z, context = history(z)
    z = z.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    z["draw_rel"] = z.draw - 0.5
    z["intent"] = z[
        [
            "pilot_forward",
            "yard_forward",
            "pair_forward",
            "ride_forward",
            "young_forward",
        ]
    ].mean(axis=1)
    z["ped_speed"] = z[["sire_speed", "dam_speed"]].mean(axis=1)
    z["urge"] = z.start_avg.fillna(0.23) + z.intent.fillna(0) + z.ped_speed.fillna(0)
    z["draw_urge"] = z.draw_rel * z.urge
    z["inside"] = z.groupby("race_id").urge.cumsum() - z.urge
    z["outside"] = z.groupby("race_id").urge.transform("sum") - z.urge - z.inside
    z["other_high"] = z.urge.gt(0.4).groupby(z.race_id).transform("sum") - z.urge.gt(
        0.4
    ).astype(int)
    z["margin"] = z.urge - z.groupby("race_id").urge.transform("mean")
    z["near"] = z.groupby("race_id").urge.shift().fillna(0) + z.groupby(
        "race_id"
    ).urge.shift(-1).fillna(0)
    z["opponent_work"] = z.groupby("race_id").work.transform("max") - z.work
    base = (
        "d_p d_rank cls field_size age venue distance track_code frame draw carried_weight month trip_change previous_days_ago runs expected_pos rival_fast relative_idm_rank prev_finish past_top form_time_gap_km_mean3 reach_avg late_fastest_avg".split()
        + features
    )
    extra = (
        "work finish workout_rank cha_workout_days_ago work_change finish_change switch trainer jockey team prep ride sire dam cross idm_change clock_change intent ped_speed urge draw_urge inside outside other_high margin near opponent_work".split()
        + context
    )
    return z, base, extra, paths


def main():
    z, base, extra, paths = data()
    assert len(z[z.evaluate]) == 59600
    assert set(base + extra).isdisjoint(
        ["won", "fast", "start", "real_finish", "available", "miss", "evaluate"]
    )
    z[
        KEY + base + extra + ["year", "evaluate", "available", "start", "fast", "won"]
    ].to_parquet(OUT / "panel.parquet", index=False)
    targets = dict(
        lead=z.start,
        hold=z.won.where(z.start.eq(1)),
        off=z.won.where(z.start.eq(0)),
        quick=z.fast,
        close=z.won.where(z.fast.eq(1)),
        slow=z.won.where(z.fast.eq(0)),
    )
    preds = []
    meta = []
    importance = []
    for y in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(y, 1, 1))
        te = z.evaluate & z.year.eq(y)
        assert z.loc[tr, "year"].max() < y
        t = z.loc[
            te,
            KEY
            + [
                "d_p",
                "d_rank",
                "intent",
                "ped_speed",
                "pilot_forward",
                "yard_forward",
                "inside",
                "outside",
                "other_high",
                "urge",
                "margin",
                "start_idx",
                "start_delay",
                "work",
                "finish",
                "draw",
                "layout",
            ],
        ].copy()
        rec = dict(
            year=y, last=z.loc[tr, "race_date"].max(), train=int(tr.sum()), test=len(t)
        )
        for label, target in targets.items():
            valid = tr & target.notna()
            rec[label] = [int(valid.sum()), int(target[valid].sum())]
            for prefix, cols in [("", base + extra), ("base_", base)]:
                if prefix and label not in ["lead", "hold", "off"]:
                    continue
                m = pf.model(
                    z, cols, target, valid, 46 if label in ["lead", "quick"] else 34
                )
                t[prefix + label] = pf.predict(m, z[te], cols)
                if not prefix:
                    gain = m.feature_importance(importance_type="gain")
                    importance.extend(
                        dict(
                            year=y, model=label, feature=k, weight=float(w / gain.sum())
                        )
                        for k, w in zip(cols, gain, strict=True)
                    )
        preds.append(t)
        meta.append(rec)
        print(rec, flush=True)
    p = pd.concat(preds, ignore_index=True)
    assert (
        not p.duplicated(KEY).any()
        and p[list(targets)].apply(lambda v: v.between(0, 1).all()).all()
    )
    p.to_parquet(OUT / "pred.parquet", index=False)
    pd.DataFrame(importance).to_csv(OUT / "importance.csv", index=False)
    save(
        "fit",
        [
            Path(__file__),
            Path(pf.__file__),
            BEND / "panel.json",
            OLD / "transfer.json",
            *paths,
            OUT / "panel.parquet",
            OUT / "pred.parquet",
            OUT / "importance.csv",
        ],
        folds=meta,
        base=base,
        extra=extra,
    )


if __name__ == "__main__":
    main()
