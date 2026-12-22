"""As-of last eight runs. Latest valid result must precede decision by >=7 days."""

from pathlib import Path

import numpy as np
import pandas as pd
from adapt_history import BASE
from bend_raw import KEY, OUT, RIDER, check, save
from one_history import OLD


def measures(h):
    h = h.copy()
    h["route"] = h.race_id.str[4:6].astype(int) * 100000 + h.track * 10000 + h.meters
    assert h.turn.eq(3).equals(h.route.eq(411000))
    for k in ["s1", "s2", "s3", "s4", "early"]:
        h.loc[h.turn.eq(3), k] = np.nan
    h["fast"] = h.gap.le(0.2).astype(float).where(h.gap.notna())
    h["start"] = (
        h.early.le(3)
        .astype(float)
        .where(h.early.notna() & (h.s1.notna() | h.s2.notna()))
    )
    h["mid_gain"] = h.s2 - h.s3
    h["bend_gain"] = h.s3 - h.s4
    h["middle"] = h.mid_gain.ge(2).astype(float).where(h.mid_gain.notna() & h.s2.ge(4))
    h["sweep"] = h.bend_gain.ge(2).astype(float).where(h.bend_gain.notna() & h.s3.ge(4))
    h["three"] = h.s3.le(3).astype(float).where(h.s3.notna())
    h["reach"] = h.s4.le(3).astype(float).where(h.s4.notna())
    h["hold"] = h.reach.where(h.s3.le(3))
    h["jump"] = h.reach.where(h.s3.ge(4))
    h["convert"] = h.won.where(h.reach.eq(1))
    h["behind"] = h.won.where(h.reach.eq(0))
    h["joint"] = h.won * h.reach
    h["pace_hold"] = h.reach.where(h.fast.eq(1))
    h["placed_in"] = h.placed.where(h.reach.eq(1))
    h["end"] = h.slow.le(0).astype(float).where(h.reach.eq(1) & h.slow.notna())
    h["midfour"] = h.middle.where(h.pattern.eq(1111))
    h["deep"] = h.reach.where(h.early.ge(4) & h.start.notna())
    h["step"] = h.s2 - h.s4
    h["rail"] = h.s4 - h.finish.where(h.finish.gt(0))
    h["spread"] = (h.s4 - 1) / (h.old_n - 1)
    return h


def history(h, q):
    h = h.sort_values(["horse_id", "date"]).reset_index(drop=True)
    h["ix"] = h.index
    h["known"] = h.known.astype("datetime64[ns]")
    a = q[["day", "horse_id"]].assign(seq=q.index)
    a["day"] = a.day.astype("datetime64[ns]")
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    b = pd.merge_asof(
        a.sort_values("day"),
        h[["horse_id", "known", "ix"]].sort_values(["known", "ix"]),
        by="horse_id",
        left_on="day",
        right_on="known",
    ).sort_values("seq")
    ids = pd.factorize(pd.concat([h.horse_id, b.horse_id], ignore_index=True))[0]
    rows = []
    for i in range(0, len(b), 30000):
        t = b.iloc[i : i + 30000]
        ix = t.ix.fillna(-1).to_numpy(int)[:, None] - np.arange(8)
        ok = (ix >= 0) & (ids[ix] == ids[len(h) + i : len(h) + i + len(t), None])
        assert ((h.known.to_numpy()[ix] <= t.day.to_numpy()[:, None]) | ~ok).all()

        def val(k):
            return np.where(ok, h[k].to_numpy(float)[ix], np.nan)

        out = {"n_history": ok.sum(1), "last_avail": t.known.to_numpy()}
        for k in [
            "fast",
            "start",
            "middle",
            "sweep",
            "midfour",
            "three",
            "reach",
            "hold",
            "jump",
            "deep",
            "convert",
            "behind",
            "pace_hold",
            "placed_in",
            "end",
            "joint",
            "mid_gain",
            "bend_gain",
            "step",
            "rail",
            "spread",
            "gap",
        ]:
            v = val(k)
            n = np.isfinite(v).sum(1)
            out[k + "_n"] = n
            out[k + "_avg"] = np.nansum(v, axis=1) / np.where(n > 0, n, np.nan)
            if k in ["reach", "mid_gain", "bend_gain", "spread", "gap", "start"]:
                out[k + "_last"] = v[:, 0]
            if k in ["reach", "convert", "middle", "sweep", "joint"]:
                out[k + "_hits"] = np.nansum(v, axis=1)
        for name, w in dict(
            surface=val("track")
            == q.track_code.iloc[i : i + len(t)].to_numpy()[:, None],
            trip=np.abs(
                val("meters") - q.distance.iloc[i : i + len(t)].to_numpy()[:, None]
            )
            <= 200,
            course=val("route") == q.route.iloc[i : i + len(t)].to_numpy()[:, None],
        ).items():
            for k in ["reach", "joint", "sweep"]:
                good = w & np.isfinite(val(k))
                n = good.sum(1)
                out[name + "_" + k] = np.where(good, val(k), 0).sum(1) / np.where(
                    n > 0, n, np.nan
                )
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def main():
    for k in [OUT / "raw.json", OLD / "history.json", RIDER / "inputs.json"]:
        check(k)
    h = measures(pd.read_parquet(OUT / "raw.parquet"))
    q = pd.read_parquet(OLD / "panel.parquet")
    q = q[~q.route.eq(411000)].reset_index(drop=True)
    q = q.merge(
        pd.read_parquet(
            RIDER / "cards.parquet", columns=KEY + ["start_idx", "start_delay"]
        ),
        on=KEY,
        validate="1:1",
    )
    hist = history(h, q)
    freq = (
        h[h.known.le(pd.Timestamp(2020, 1, 1))]
        .groupby("route")
        .pattern.agg(lambda s: s.mode().iloc[0])
    )
    q["layout"] = q.route.map(freq)
    q = q.drop(columns=["fast_n"]).join(hist)
    q["rival_reach"] = q.reach_avg.fillna(0).groupby(q.race_id).transform(
        "sum"
    ) - q.reach_avg.fillna(0)
    q["rival_sweep"] = q.sweep_avg.fillna(0).groupby(q.race_id).transform(
        "sum"
    ) - q.sweep_avg.fillna(0)
    q["inside_speed"] = q.fast_avg.fillna(0).groupby(
        q.race_id
    ).cumsum() - q.fast_avg.fillna(0)
    q["inside_reach"] = q.reach_avg.fillna(0).groupby(
        q.race_id
    ).cumsum() - q.reach_avg.fillna(0)
    base = BASE + ["expected_pos", "layout", "fast_count"]
    extra = [k for k in hist if k != "last_avail"] + [
        "start_idx",
        "start_delay",
        "rival_reach",
        "rival_sweep",
        "inside_speed",
        "inside_reach",
    ]
    labels = "fast start middle sweep three reach convert behind hold jump joint midfour".split()
    data = q[
        KEY + base + extra + ["year", "evaluate", "available", "last_avail", "won"]
    ].merge(
        h[KEY + labels + ["s1", "s2", "s3", "s4", "name", "pattern"]],
        on=KEY,
        how="left",
        validate="1:1",
    )
    assert len(q) == len(data) and data.evaluate.sum() == q.evaluate.sum()
    assert (
        data.last_avail.isna() | (data.last_avail <= pd.to_datetime(data.race_date))
    ).all()
    assert data.groupby("race_id").horse_number.is_monotonic_increasing.all()
    print(data[data.evaluate].groupby("year")[labels].count())
    print(data[data.evaluate].groupby("layout").race_id.nunique())
    data.to_parquet(OUT / "panel.parquet", index=False)
    save(
        "panel",
        [
            Path(__file__),
            OUT / "raw.json",
            OLD / "history.json",
            RIDER / "inputs.json",
            OUT / "panel.parquet",
        ],
        base=base,
        extra=extra,
        labels=labels,
    )


if __name__ == "__main__":
    main()
