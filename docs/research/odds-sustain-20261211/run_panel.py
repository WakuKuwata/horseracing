"""Link turn-three groups to turn four and final section. Individual 200 m splits are unavailable."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import KEY, check, s
from late_raw import OUT as PREV
from late_raw import decode, members

OUT = PREV.with_name("odds-sustain-20261211-v1")


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def raw():
    pins = s.eh.read(PREV / "raw.json")["pins"]
    times = []
    rows = []
    for day, data, stamp in members():
        assert pins[day] == [hashlib.sha256(data).hexdigest(), str(stamp)]
        for line in data.splitlines():
            rid = s.eh.race_id_from_key(
                line[:8].decode("ascii"), file_year=int(day[:4])
            )
            if rid is None:
                continue
            for n, v in decode(line[190:254].strip().decode("ascii")).items():
                rows.append((rid, day, n, *v))
            laps = [
                int(line[j : j + 3]) / 10
                for j in range(8, 62, 3)
                if line[j : j + 3].isdigit() and int(line[j : j + 3]) > 0
            ]
            if len(laps) >= 5 and min(laps[-5:]) >= 8 and max(laps[-5:]) <= 20:
                times.append((rid, day, len(laps), *laps[-5:]))
    h = pd.read_parquet(PREV / "history.parquet")
    g = ["race_id", "race_date"]
    key = g + ["horse_number"]
    h = h.merge(
        pd.DataFrame(rows, columns=key + ["space3", "pack3", "rank3"]),
        on=key,
        how="left",
        validate="1:1",
    )
    h.loc[~h.s3.eq(h.rank3), ["space3", "pack3"]] = np.nan
    h = h.merge(
        pd.DataFrame(times, columns=g + ["lapcount", "l5", "l4", "l3", "l2", "l1"]),
        on=g,
        how="left",
        validate="m:1",
    )
    cols = ["l5", "l4", "l3", "l2", "l1"]
    h.loc[h.lapcount.ne(np.ceil(h.meters / 200)), cols] = np.nan
    h["ramp"] = (h.l4 - h.l3).round(2)
    h["sprint"] = (
        pd.concat([h.l4 - h.l3, h.l3 - h.l2, h.l2 - h.l1], axis=1).max(axis=1).round(2)
    )
    h["slowing"] = (h.l1 - h.l2).round(2)
    h["bend_gain"] = h.s3 - h.s4
    h["gap_reduction"] = h.space3 - h.space
    h["edge"] = h.late_edge.round(2)
    h["move"] = (
        (h.bend_gain.gt(0) | h.gap_reduction.gt(0))
        .astype(float)
        .where(h.bend_gain.notna() & h.gap_reduction.notna())
    )
    back = h.front.eq(0)
    valid = back & h.move.notna() & h.finish.gt(0) & h.edge.notna()
    strong = h.into.ge(2) & h.edge.ge(0.3)
    h["burst"] = (strong & h.move.eq(0)).astype(float).where(valid)
    h["sustained"] = (strong & h.move.eq(1)).astype(float).where(valid)
    h["steady"] = (h.into.gt(0) & h.move.eq(1)).astype(float).where(valid)
    h["late_drive"] = (
        (h.into.ge(3) & h.edge.ge(0.5) & h.bend_gain.le(0)).astype(float).where(valid)
    )
    h["speed_lap"] = h.sprint.ge(0.4).astype(float).where(h.sprint.notna())
    h["slow_lap"] = h.slowing.ge(0.6).astype(float).where(h.slowing.notna())
    h["response"] = h.burst.where(h.speed_lap.eq(1))
    h["lasting"] = h.sustained.where(h.slow_lap.eq(1))
    h["burst_margin"] = h.edge.where(valid & h.move.eq(0))
    h["sustained_margin"] = h.edge.where(valid & h.move.eq(1))
    h["rising"] = h.move.where(back)
    h["good_finish"] = strong.astype(float).where(valid)
    remain = h.placed.where(h.front.eq(1)).groupby(h.race_id).transform("max")
    possible = h.front.notna() & h.late_rank.notna() & remain.notna()
    h["route_ok"] = (
        (back & h.late_rank.gt(1) & remain.eq(1)).astype(float).where(possible)
    )
    h["route_win"] = h.won.where(h.route_ok.eq(1))
    h["route_top"] = h.placed.where(h.route_ok.eq(1))
    h["specific"] = h.won.mul(h.route_ok)
    h["route_joint"] = h.placed.mul(h.route_ok)
    h["second_wave"] = (
        h.late_rank.between(2, 4).astype(float).where(back & h.late_rank.notna())
    )
    h["second_top"] = h.placed.where(h.second_wave.eq(1))
    h["catch_front"] = h.placed.where(back & remain.eq(1))
    h["rank_end"] = h.late_rank
    h["real_finish"] = h.finish.where(h.finish.gt(0))
    print("hist", len(h), h.space3.count(), h.sprint.count())
    return h


def lag(q, h):
    h = h.sort_values(["horse_id", "date"]).reset_index(drop=True)
    h["ix"] = h.index
    h["known"] = h.known.astype("datetime64[ns]")
    a = q[["race_date", "horse_id"]].assign(seq=q.index)
    a["day"] = pd.to_datetime(a.race_date).astype("datetime64[ns]")
    b = pd.merge_asof(
        a.sort_values("day"),
        h[["horse_id", "known", "ix"]].sort_values(["known", "ix"]),
        by="horse_id",
        left_on="day",
        right_on="known",
    ).sort_values("seq")
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    ids = pd.factorize(pd.concat([h.horse_id, b.horse_id], ignore_index=True))[0]
    frames = []
    keys = "burst sustained steady late_drive response lasting burst_margin sustained_margin rising good_finish route_win route_top specific second_wave second_top catch_front bend_gain gap_reduction edge".split()
    for i in range(0, len(b), 24000):
        t = b.iloc[i : i + 24000]
        ix = t.ix.fillna(-1).to_numpy(int)[:, None] - np.arange(8)
        valid = (ix >= 0) & (ids[ix] == ids[len(h) + i : len(h) + i + len(t), None])
        assert ((h.known.to_numpy()[ix] <= t.day.to_numpy()[:, None]) | ~valid).all()

        def val(k):
            return np.where(valid, h[k].to_numpy(float)[ix], np.nan)

        def curr(k):
            return q[k].iloc[i : i + len(t)].to_numpy()[:, None]

        out = {}

        def stat(key, v):
            n = np.isfinite(v).sum(1)
            out[key + "_n"] = n
            out[key + "_avg"] = np.nansum(v, axis=1) / np.where(n > 0, n, np.nan)

        for k in keys:
            stat("hist_" + k, val(k))
            if k in ["burst", "sustained", "good_finish", "second_wave", "route_top"]:
                out["recent_" + k] = val(k)[:, 0]
        for k, mask in dict(
            length=np.abs(val("straight") - curr("straight")) <= 50,
            hill=val("hill") == curr("hill"),
            surface=val("track") == curr("track_code"),
            state=val("actual_wet") == curr("wet"),
        ).items():
            for f in ["burst", "sustained", "route_top"]:
                stat("same_" + k + "_" + f, np.where(mask, val(f), np.nan))
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)


def main():
    check(PREV / "panel.json")
    check(PREV / "raw.json")
    h = raw()
    meta = s.eh.read(PREV / "panel.json")
    base = (
        meta["base"][:60]
        + "reach_avg reach_n behind_avg behind_n sweep_avg straight hill wet lane late_fastest_avg late_back_fast_avg late_passwin_avg late_back_top_avg late_space_avg late_deficit_avg max_catchable max_clock_top late_pace_count late_weak_count".split()
    )
    base = list(dict.fromkeys(base))
    q = pd.read_parquet(
        PREV / "panel.parquet",
        columns=KEY
        + base
        + [
            "year",
            "available",
            "evaluate",
            "passwin",
            "behind_win",
            "fastest",
            "cleared",
        ],
    )
    hist = lag(q, h)
    q = q.join(hist).copy()
    extra = list(hist)
    for k in [
        "hist_burst_avg",
        "hist_sustained_avg",
        "hist_good_finish_avg",
        "hist_route_top_avg",
        "hist_second_wave_avg",
    ]:
        v = q[k]
        g = v.groupby(q.race_id)
        n = g.transform("count") - v.notna().astype(int)
        col = "opp_" + k
        q[col] = (g.transform("sum") - v.fillna(0)) / n.where(n > 0)
        extra.append(col)
    labels = "burst sustained steady late_drive speed_lap slow_lap sprint slowing response lasting good_finish move route_ok route_win route_top specific route_joint second_wave second_top catch_front gap_reduction space3 edge rank_end real_finish".split()
    x = q.merge(h[KEY + labels], on=KEY, how="left", validate="1:1")
    assert len(x) == len(q) and not set(labels) & set(base + extra)
    assert (
        x.loc[x.route_ok.eq(1), "fastest"].eq(0)
        & x.loc[x.route_ok.eq(1), "cleared"].eq(0)
    ).all()
    assert (x.burst + x.sustained).equals(x.good_finish)
    print(x[x.evaluate][labels].agg(["count", "mean"]).T)
    x.to_parquet(OUT / "panel.parquet", index=False)
    save(
        "panel",
        [Path(__file__), PREV / "raw.json", PREV / "panel.json", OUT / "panel.parquet"],
        base=base,
        extra=extra,
        labels=labels,
    )


if __name__ == "__main__":
    main()
