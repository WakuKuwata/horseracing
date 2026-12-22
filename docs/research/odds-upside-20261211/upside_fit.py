"""Annual conditional logit with D as offset. Only past outcomes enter context rates."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import KEY, check, s
from upset_fit import OUT as UP
from upset_fit import abc, fit, panel

OUT = UP.with_name("odds-upside-20261211-v1")


def save(name, paths, **kwargs):
    s.eh.write(
        OUT / (name + ".json"),
        dict(**kwargs, hashes={str(p): s.eh.sha(p) for p in paths}),
    )


def attach(q):
    paths = [
        abc.SRC / "features.parquet",
        abc.SRC / "morning-replay/morning-features.parquet",
        abc.OUT / "december.parquet",
    ]
    cols = "idm cyb_workout_index cyb_finish_index workout_rank cha_workout_days_ago form_time_gap_km_last form_last3f_frac_last jockey_id trainer_id sire_line damsire_line joken_code venue_code".split()
    hist = pd.read_parquet(
        paths[0],
        columns=KEY + cols + ["field_size", "win", "track_code", "age", "distance"],
    )
    raw = pd.concat(
        [hist[KEY + cols]]
        + [pd.read_parquet(p, columns=KEY + cols) for p in paths[1:]],
        ignore_index=True,
    )
    raw = raw.sort_values(["horse_id", "race_date"])
    prior = raw.groupby("horse_id")[
        ["race_date", "idm", "jockey_id", "cyb_workout_index", "cyb_finish_index"]
    ].shift()
    known = (
        pd.to_datetime(raw.race_date) - pd.to_datetime(prior.race_date)
    ).dt.days.ge(7)
    raw["idm_change"] = (raw.idm - prior.idm).where(known)
    raw["work_change"] = (raw.cyb_workout_index - prior.cyb_workout_index).where(known)
    raw["finish_change"] = (raw.cyb_finish_index - prior.cyb_finish_index).where(known)
    raw["switch"] = raw.jockey_id.ne(prior.jockey_id).astype(float).where(known)
    z = q.merge(raw, on=KEY, validate="1:1")
    assert len(z) == len(q) and (z.joken_code.eq("A1") == z.cls.eq(0)).all()
    for t in [z, hist]:
        t["band"] = np.searchsorted([1300, 1750, 2050, 2450], t.distance)
        t["age_band"] = t.age.clip(upper=6)
        t["debut"] = t.joken_code.eq("A1").astype(int)
    hist["adv"] = hist.win.astype(float) - 1 / hist.field_size
    scopes = dict(
        sire=["sire_line", "track_code", "band"],
        dam=["damsire_line", "track_code", "band"],
        jockey=["jockey_id", "venue_code", "track_code"],
        trainer=["trainer_id", "age_band", "track_code"],
        team=["jockey_id", "trainer_id"],
        prep=["trainer_id", "debut"],
        ride=["jockey_id", "debut"],
        cross=["sire_line", "damsire_line", "track_code"],
    )
    batches = []
    for y, t in z.groupby("year"):
        h = hist[
            hist.race_date.lt(
                str((pd.Timestamp(int(y), 1, 1) - pd.Timedelta(days=10)).date())
            )
        ]
        for name, keys in scopes.items():
            a = h.groupby(keys, observed=True).adv.agg(["size", "sum"]).reset_index()
            a[name] = a["sum"] / (a["size"] + 40)
            t = t.merge(
                a[keys + [name, "size"]].rename(columns={"size": name + "_n"}),
                on=keys,
                how="left",
                validate="m:1",
            )
        batches.append(t)
    z = pd.concat(batches, ignore_index=True)
    z["clock_change"] = z.form_time_gap_km_mean3 - z.form_time_gap_km_last
    z["work"] = z.cyb_workout_index
    z["finish"] = z.cyb_finish_index
    z["late_rank"] = z.form_last3f_frac_last
    z["first_try"] = z.runs.eq(1).astype(float)
    z["work_debut"] = z.work * z.debut
    z["finish_debut"] = z.finish * z.debut
    z["blood"] = z[["sire", "dam"]].mean(axis=1)
    z["people"] = z[["jockey", "trainer", "team"]].mean(axis=1)
    z["late_form"] = z.clock_change * z.late_fastest_avg
    z["rest"] = z.d_p
    return z, paths


def main():
    check(UP / "union.json")
    q, _ = panel()
    z, paths = attach(q)
    groups = dict(
        training="work finish workout_rank cha_workout_days_ago work_change finish_change work_debut finish_debut",
        pedigree="sire dam cross",
        yard="trainer prep",
        rider="jockey ride switch team",
        growth="idm relative_idm_rank idm_change clock_change form_time_gap_km_last late_rank first_try prev_finish late_form",
        tactics="expected_pos reach_avg late_fastest_avg hist_sustained_avg hist_burst_avg draw trip_change",
    )
    cols = " ".join(groups.values()).split()
    features = z[cols].astype(float)
    result = []
    folds = []
    for y in range(2021, 2027):
        tr = z.available.lt(pd.Timestamp(y, 1, 1))
        te = z.evaluate & z.year.eq(y)
        assert z.loc[tr, "year"].max() < y
        p, rec = fit(z, features, tr, te, True)
        t = z.loc[
            te,
            KEY
            + cols
            + [
                "d_p",
                "d_rank",
                "blood",
                "people",
                "runs",
                "sire_line",
                "damsire_line",
                "trainer_id",
                "jockey_id",
            ]
            + [
                k + "_n"
                for k in [
                    "sire",
                    "dam",
                    "jockey",
                    "trainer",
                    "team",
                    "prep",
                    "ride",
                    "cross",
                ]
            ],
        ].copy()
        t["enhanced"] = p
        assert np.allclose(t.groupby("race_id").enhanced.sum(), 1)
        values = (
            (features[te] - np.array(rec["mean"])) / np.array(rec["scale"])
        ).fillna(0).clip(-3, 3) * np.array(rec["coef"][1:])
        for name, fields in groups.items():
            v = values[fields.split()].sum(axis=1)
            t["effect_" + name] = v - (t.d_p * v).groupby(t.race_id).transform("sum")
        result.append(t)
        folds.append(
            dict(
                year=y,
                n=int(tr.sum()),
                test=int(te.sum()),
                last=z.loc[tr, "race_date"].max(),
                **rec,
            )
        )
        print(y, tr.sum(), te.sum(), flush=True)
    a = pd.concat(result, ignore_index=True)
    assert len(a) == 59600
    a.to_parquet(OUT / "factors.parquet", index=False)
    save(
        "fit",
        [
            Path(__file__),
            UP / "union.json",
            Path(__file__).parent.parent / "odds-upset-20261211/upset_fit.py",
            *paths,
            OUT / "factors.parquet",
        ],
        groups=groups,
        folds=folds,
    )


if __name__ == "__main__":
    main()
