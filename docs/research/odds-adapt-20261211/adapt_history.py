"""Derive out-of-year expectations, then as-of histories of adverse races."""

from pathlib import Path

import numpy as np
import pandas as pd
import position_fit as pf
from position_panel import f
from second_select import KEY, PREV, RIDER, check, s
from second_select import OUT as OLD

OUT = OLD.with_name("odds-adapt-20261211-v1")
BASE = list(
    dict.fromkeys(
        pf.base
        + pf.pressure
        + pf.fatigue
        + ["count0", "count1", "count2", "count3", "count4"]
    )
)


def save(k, files, **extras):
    s.eh.write(
        OUT / (k + ".json"), dict(**extras, hashes={str(p): s.eh.sha(p) for p in files})
    )


def date(y):
    return pd.Timestamp(y, 1, 1)


def expected():
    check(PREV / "inputs.json")
    check(RIDER / "inputs.json")
    q = pd.read_parquet(PREV / "panel.parquet")
    h = pd.read_parquet(
        RIDER / "history.parquet",
        columns=KEY + ["known", "pct", "first", "gain", "finish"],
    )
    q = q.merge(
        h.rename(columns={"known": "available"}), on=KEY, how="left", validate="1:1"
    )
    q["day"] = pd.to_datetime(q.race_date)
    assert (q.known.isna() | q.known.le(q.day)).all()
    assert (q.available.isna() | q.available.ge(q.day + pd.Timedelta(days=7))).all()
    q["seconds"] = (
        q["first"]
        .where(q["first"].between(250, 600))
        .groupby(q.race_id)
        .transform("min")
        / 10
    )
    races = q.drop_duplicates("race_id").copy()
    races["available"] = races.race_id.map(q.groupby("race_id").available.max())
    assert races.seconds.notna().all()
    folds = []
    for yr in range(2019, 2027):
        tr = q.available.le(date(yr))
        te = q.year.eq(yr)
        assert q.loc[tr, "year"].max() < yr
        q.loc[te, "expected_pos"] = f.fit(
            q[BASE],
            q.pct.to_numpy(),
            (tr & q.pct.notna()).to_numpy(),
            te.to_numpy(),
            rounds=42,
            cat=["venue", "route", "surface_pair"],
        )
        rtr = races.available.le(date(yr))
        rte = races.year.eq(yr)
        races.loc[rte, "normal_clock"] = f.fit(
            races[f.course],
            races.seconds.to_numpy(),
            rtr.to_numpy(),
            rte.to_numpy(),
            rounds=106,
            cat=["route", "venue"],
        )
        folds.append(
            dict(year=yr, n=int(tr.sum()), through=q.loc[tr, "race_date"].max())
        )
        print("signals", yr, flush=True)
    q = q[q.year.ge(2019)].copy()
    q["clock_delta"] = q.seconds - q.race_id.map(
        races.set_index("race_id").normal_clock
    )
    q["tempo"] = np.select(
        [q.clock_delta.lt(-0.4 - 1e-6), q.clock_delta.gt(0.4 + 1e-6)], [0, 2], default=1
    )
    q["setback"] = (q.pct - q.expected_pos).where(q.pct.notna())
    q["duelled"] = (
        (q.fight.eq(1) & q.gap.le(0.2) & q.early.le(3))
        .astype(float)
        .where(q.gap.notna() & q.early.notna())
    )
    q["late_start"] = (
        (q.setback.ge(0.18) & q.early.gt(3)).astype(float).where(q.setback.notna())
    )
    q["retained"] = q.slow.le(0).astype(float).where(q.slow.notna())
    q["strong_end"] = q.slow.le(-0.3).astype(float).where(q.slow.notna())
    q["duel_keep"] = q.retained.where(q.duelled.eq(1))
    q["duel_win"] = q.won.where(q.duelled.eq(1))
    q["back_win"] = q.won.where(q.late_start.eq(1))
    q["back_top"] = q.placed.where(q.late_start.eq(1))
    q["duel_joint"] = q.duelled * q.won
    q["back_joint"] = q.late_start * q.won
    return q, folds


def histories(x):
    h = x[x.available.notna()].sort_values(["horse_id", "day"]).reset_index(drop=True)
    assert h.groupby("horse_id").available.diff().dropna().ge(pd.Timedelta(0)).all()
    h["slot"] = h.index
    a = x[["horse_id", "day"]].copy()
    a["order"] = np.arange(len(x))
    h["available"] = h.available.astype("datetime64[ns]")
    a["day"] = a.day.astype("datetime64[ns]")
    b = pd.merge_asof(
        a.sort_values("day"),
        h[["horse_id", "available", "slot"]].sort_values(["available", "slot"]),
        by="horse_id",
        left_on="day",
        right_on="available",
    ).sort_values("order")
    ids = pd.factorize(pd.concat([h.horse_id, a.horse_id], ignore_index=True))[0]
    frames = []
    for i in range(0, len(b), 30000):
        t = b.iloc[i : i + 30000]
        ix = t.slot.fillna(-1).to_numpy(int)[:, None] - np.arange(8)
        ok = (ix >= 0) & (ids[ix] == ids[len(h) + i : len(h) + i + len(t), None])
        assert ((h.available.to_numpy()[ix] <= t.day.to_numpy()[:, None]) | ~ok).all()

        def v(k):
            return np.where(ok, h[k].to_numpy(float)[ix], np.nan)

        pace = v("tempo")
        du = v("duelled") == 1
        bk = v("late_start") == 1
        out = {"pastN": ok.sum(1), "last_known": t.available.to_numpy()}

        def stat(k, mask, measure, mid, strength):
            good = mask & np.isfinite(measure)
            n = good.sum(1)
            total = np.where(good, measure, 0).sum(1)
            out[k] = np.where(n > 0, (total + mid * strength) / (n + strength), np.nan)

        for label, mask in dict(
            fast=pace == 0, level=pace == 1, slowpace=pace == 2, duel=du, back=bk
        ).items():
            out[label + "_n"] = mask.sum(1)
            out[label + "_wins"] = ((v("won") == 1) & mask).sum(1)
            stat(label + "_wr", mask, v("won"), 0.07, 4)
            stat(label + "_top", mask, v("placed"), 0.22, 3)
            stat(label + "_end", mask, v("retained"), 0.5, 2)
            stat(label + "_gain", mask, v("gain"), 0, 2)
        out["tempo_types"] = sum(
            out[k + "_n"] > 0 for k in ["fast", "level", "slowpace"]
        )
        out["won_types"] = sum(
            out[k + "_wins"] > 0 for k in ["fast", "level", "slowpace"]
        )
        out["end_change"] = out["fast_end"] - out["slowpace_end"]
        out["win_change"] = out["fast_wr"] - out["slowpace_wr"]
        out["duel_fast_n"] = (du & (pace == 0)).sum(1)
        out["back_slow_n"] = (bk & (pace == 2)).sum(1)
        out["duel_kept"] = ((v("retained") == 1) & du).sum(1)
        out["back_placed"] = ((v("placed") == 1) & bk).sum(1)
        stat("duel_fast_end", du & (pace == 0), v("retained"), 0.5, 2)
        stat("back_slow_gain", bk & (pace == 2), v("gain"), 0, 2)
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    x, folds = expected()
    x = x.reset_index(drop=True)
    h = histories(x)
    h = h.rename(columns={"back_top": "back_top_history"})
    assert not set(x) & set(h)
    cols = [k for k in h if k != "last_known"]
    x = pd.concat([x, h], axis=1)
    assert x.last_known.isna().eq(x.pastN.eq(0)).all()
    x = x[x.year.ge(2020)].reset_index(drop=True)
    assert x.evaluate.sum() == 60205
    x.to_parquet(OUT / "panel.parquet", index=False)
    print(
        x.groupby("year")[
            ["duelled", "late_start", "duel_keep", "duel_win", "back_win", "pastN"]
        ].mean()
    )
    save(
        "history",
        [
            Path(__file__),
            Path(f.__file__),
            Path(pf.__file__),
            PREV / "inputs.json",
            RIDER / "inputs.json",
            OUT / "panel.parquet",
        ],
        folds=folds,
        base=BASE,
        history=cols,
    )


if __name__ == "__main__":
    main()
