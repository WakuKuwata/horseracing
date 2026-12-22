"""Post-race attribution. All rule masks were fixed before these diagnostic joins."""

import numpy as np
import pandas as pd
import json
from model67 import KEY, OUT, HERE, sha
from score67 import write
from dual_profiles import accuracy


def load():
    path = OUT / "audit.parquet"
    assert (
        sha(path) == json.loads((HERE / "result.json").read_text())["hashes"][path.name]
    )
    x = pd.read_parquet(path)
    src = OUT.parent / "odds-maiden-20261211-v2"
    info = json.loads((src / "learn.json").read_text())
    file = src / "forecast.parquet"
    assert sha(file) == next(
        v for k, v in info["hashes"].items() if k.endswith("forecast.parquet")
    )
    ks = "past_day known latest relative_step weaken high_pressure duel alone_fade collapsed gap_km gap_speed kick_step prev_idm was_front early_drop late_drop next_win".split()
    f = pd.read_parquet(file, columns=KEY + ks)
    f = f.rename(columns={k: "m_" + k for k in ks})
    x = x.merge(f, on=KEY, how="left", validate="1:1")
    for k in ["m_known", "m_latest"]:
        assert (
            x[k].isna() | (pd.to_datetime(x[k]) <= pd.to_datetime(x.race_date))
        ).all()
    x["kind"] = np.select([x.maiden, x.debut], ["maiden", "debut"], default="raced")
    x["band"] = np.where(x.six, "67", "1-5")
    x["period"] = np.where(x.year.ge(2024), "late", "early")
    x["class_type"] = np.select(
        [x.maiden, x.debut, x.class_name.eq("1勝")],
        ["maiden", "debut", "one"],
        default="upper",
    )
    x["trip"] = np.sign(x.trip_change)
    x["strong_work"] = x.f_workout_rank.ge(0.75).where(x.f_workout_rank.notna())
    x["work60"] = x.f_work.ge(60).where(x.f_work.notna())
    x["cross_positive"] = x.f_cross.gt(0).where(x.f_cross.notna())
    x["track_same"] = x.f_surface_change.eq(0).where(x.f_surface_change.notna())
    x["rivals"] = x.f_rival_fast.ge(4)
    x["leading"] = x.s4.eq(1)
    x["front_band"] = np.select(
        [x.s4.eq(1), x.s4.eq(2), x.s4.eq(3)], ["1", "2", "3"], default="other"
    )
    x["in_duel"] = x.y_rapid.eq(1) & x.y_fight.eq(1)
    x["pace_group"] = np.select(
        [x.in_duel, x.y_fight.eq(1)], ["entered", "away"], default="quiet"
    )
    x["finish_loss"] = x.real_finish - x.s4
    x["late_pct"] = x.rank_end / x.field_size
    x["distance_group"] = pd.cut(x.distance, [0, 1400, 2000, 9999])
    x["card_improves"] = x.f_idm_velocity.gt(0).where(x.f_idm_velocity.notna())
    x["clock_improves"] = (
        x.f_gap_velocity.round(7).gt(0).where(x.f_gap_velocity.notna())
    )
    x["fast_finish"] = x.rank_end.le(3)
    x["top3finish"] = x.real_finish.le(3)
    x["top5finish"] = x.real_finish.le(5)
    x["improved_margin"] = x.m_relative_step.gt(0).where(x.m_relative_step.notna())
    return x


def stats(t):
    if t.empty:
        return {}
    p = t.paid
    k = t[t.y_keep.eq(1)]
    return dict(
        n=len(t),
        wins=t.win.sum(),
        hit=t.win.mean(),
        pay=p.sum(),
        profit=p.sum() - 100 * len(t),
        roi=p.mean(),
        zero1=(p.sum() - p.max()) / len(t),
        zero2=(p.sum() - p.nlargest(2).sum()) / len(t),
        quote=(t.low * t.win * 100).sum(),
        odds=t.low.mean(),
        market=t.support.sum(),
        D=t.D_win.sum(),
        forecast=t.turn_total.sum(),
        new=t.total67.sum(),
        K=len(k),
        Kwin=k.win.sum(),
        Kpay=k.paid.sum(),
        expectedK=t.keep.sum(),
        expectedKW=t.turn_path.sum(),
        givenK=k.reach_win.sum(),
        otherwin=t.win.sum() - k.win.sum(),
        Klate=k.rank_end.mean(),
        Klate_pct=k.late_pct.mean(),
        Ktop3=k.top3finish.sum(),
        Ktop5=k.top5finish.sum(),
        Kloss=k.finish_loss.mean(),
        Kfight=k.y_fight.sum(),
        Kduel=k.in_duel.sum(),
        Kresist=k.y_resisted.sum(),
        Ktested=k.y_resisted.count(),
        Kpassed=k.y_pass3.sum(),
        Kpass_n=k.y_pass3.count(),
        early=t.y_rapid.sum(),
        fight=t.y_fight.sum(),
        history=t.history_size.mean(),
        rival_fast=t.f_rival_fast.mean(),
    )


def main():
    x = load()
    stats_rows = []
    means = []
    scores = []
    contrasts = []
    for src, j in x.groupby("source"):
        old = j[j.T079]
        pair = old[old.six]
        free = j[j.free]
        control = j[
            j.six
            & j.valid
            & j.D_rank.between(4, 7)
            & j.distance.eq(1400)
            & j.keep.ge(0.2)
            & ~j.groupby("race_id").prior882.transform("any")
            & j.virgin
        ]
        scopes = {
            "all160": old,
            "82": old[~old.maiden],
            "78": old[old.maiden],
            "58": pair[~pair.maiden],
            "raced": pair[pair.kind.eq("raced")],
            "debut": pair[pair.debut],
            "46": pair[pair.maiden],
            "control": control,
            "control_maiden": control[control.maiden],
            "control_raced": control[control.kind.eq("raced")],
            "free": free,
            "free67": free[free.six],
            "free_maiden": free[free.maiden],
            "upper67": free[free.six & free.class_type.eq("upper")],
        }
        for m in ["M035", "M037", "M083", "M032", "M038", "M075", "M009", "M003"]:
            scopes[m] = j[j[m]]
        for name, t in scopes.items():
            if t.empty:
                continue
            stats_rows.append(
                dict(source=src, scope=name, group="total", level="all", **stats(t))
            )
            if name not in ["free", "free67", "free_maiden", "upper67"]:
                for key in "period year kind class_name band market_rank D_rank strong_work work60 cross_positive card_improves clock_improves trip track_same rivals y_keep pace_group y_rapid front_band fast_finish distance_group track_code f_work_supported m_was_front m_alone_fade improved_margin".split():
                    for level, v in t.groupby(key, observed=True, dropna=False):
                        stats_rows.append(
                            dict(
                                source=src,
                                scope=name,
                                group=key,
                                level=level,
                                **stats(v),
                            )
                        )
                for label, a in [
                    ("all", t),
                    ("win", t[t.win]),
                    ("loss", t[~t.win]),
                    ("K", t[t.y_keep.eq(1)]),
                ]:
                    if a.empty:
                        continue
                    for col in "f_idm_change f_idm_velocity f_gap_velocity f_kick_gain f_clock_change f_early_gain f_work f_finish f_workout_rank f_work_change f_finish_change f_work_rel f_sire f_dam f_cross f_ped_speed f_blood_hold f_trainer f_jockey f_intent f_growth_rivals f_unseen_rivals f_rival_fast f_fastest_rivals f_margin f_previous_days_ago f_card_days trip_change field_size f_draw f_gap_last y_gap y_fight in_duel s3 s4 rank_end finish_loss late_pct y_surge real_finish m_weaken m_relative_step m_gap_speed m_high_pressure".split():
                        if col not in a:
                            continue
                        b = a[col].dropna()
                        if len(b):
                            means.append(
                                dict(
                                    source=src,
                                    scope=name,
                                    subset=label,
                                    variable=col,
                                    n=len(b),
                                    avg=b.mean(),
                                    median=b.median(),
                                    positive=b.gt(0).sum(),
                                )
                            )
            if name in (
                "free",
                "free67",
                "free_maiden",
                "upper67",
                "46",
                "58",
                "raced",
                "debut",
            ):
                t = t.copy()
                t["y_all"] = t.win.astype(float).where(t.y_keep.notna())
                for target, fields in [
                    ("y_keep", ["keep", "retained"]),
                    ("y_all", ["D_win", "support", "turn_total", "total67"]),
                    (
                        "y_reach_win",
                        ["reach_win"]
                        + [
                            k
                            for k in t
                            if k
                            in [
                                "no_growth",
                                "no_training",
                                "no_blood",
                                "no_pace",
                                "no_people",
                                "no_trip",
                            ]
                        ]
                        + ["convert67"],
                    ),
                ]:
                    for m in fields:
                        row = dict(source=src, scope=name, target=target, model=m)
                        scores.append({**row, **accuracy(t, target, m)})
                        if (
                            src != "JRDB"
                            or name not in ("free", "free_maiden", "upper67")
                            or m == fields[-1]
                        ):
                            continue
                        delta = (t[fields[-1]] - t[target]) ** 2 - (
                            t[m] - t[target]
                        ) ** 2
                        a = (
                            delta.groupby(t.race_date)
                            .agg(["sum", "count"])
                            .to_numpy(float)
                        )
                        rng = np.random.default_rng(1211)
                        sim = (
                            rng.multinomial(
                                len(a), np.repeat(1 / len(a), len(a)), size=5000
                            )
                            @ a
                        )
                        lo, hi = np.quantile(
                            sim[:, 0] / np.maximum(1, sim[:, 1]), [0.025, 0.975]
                        )
                        contrasts.append(
                            dict(**row, new=fields[-1], diff=delta.mean(), lo=lo, hi=hi)
                        )
    for name, rows in [
        ("profiles", stats_rows),
        ("features", means),
        ("accuracy", scores),
        ("paired", contrasts),
    ]:
        write(pd.DataFrame(rows), name + ".csv")
    t = x[x.T079]
    cols = (
        KEY
        + "name source decision low market_rank D_rank D_win class_name distance track_code kind old82 history_size f_card_days f_idm_change f_idm_velocity f_gap_velocity f_kick_gain f_work f_finish f_workout_rank f_work_change f_sire f_dam f_cross f_ped_speed f_trainer f_jockey f_rival_fast trip_change f_surface_change keep reach_win turn_total retained convert67 total67 s3 s4 rank_end real_finish y_fight y_rapid y_keep y_lead3finish win paid".split()
    )
    write(t[cols], "comparison.csv")


if __name__ == "__main__":
    main()
