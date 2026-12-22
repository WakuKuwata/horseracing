"""Only lagged performance and race-card information enter the annual fits."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import KEY, check, s
from late_raw import OUT, PREV, save


def label(h):
    g = h.race_id
    back = h.s4.gt(3)
    space = back & h.space.notna()
    h["fastest"] = h.late_rank.eq(1).astype(float).where(h.late_rank.notna())
    h["back_fast"] = h.fastest.where(back)
    h["fail_front"] = h.finish.gt(3).astype(float).where(h.front.eq(1) & h.finish.gt(0))
    h["stall"] = (
        h.finish.sub(h.s4).ge(4).astype(float).where(h.front.eq(1) & h.finish.gt(0))
    )
    h["cleared"] = h.fail_front.groupby(g).transform("min")
    h["sweepwin"] = h.won.where(back & h.cleared.eq(1))
    h["normalwin"] = h.won.where(back & h.cleared.eq(0))
    h["passwin"] = h.won.where(back)
    h["behind_win"] = h.won.mul(back).where(h.front.notna())
    h["back_gain"] = h.into.where(back)
    h["back_top"] = h.placed.where(back)
    h["back_out"] = h.placed.where(back & h.deficit.ge(1))
    h["late_save"] = (h.deficit - h.seconds_back).where(back)
    h["catchable"] = h.space.where(back & h.placed.eq(1))
    h["caught_gap"] = h.space.where(back & h.won.eq(1))
    h["clock_top"] = h.deficit.where(back & h.placed.eq(1))
    h["back_pack"] = h.pack.where(back)
    h["back_fast_win"] = h.won.where(back & h.fastest.eq(1))
    h["pack_close"] = h.space.le(1).astype(float).where(space)
    for k, mask in dict(
        near=h.space.le(1), mid=h.space.between(2, 3), far=h.space.ge(4)
    ).items():
        h[k + "_prob"] = mask.astype(float).where(space)
        for f, z in dict(win=h.won, top=h.placed, fast=h.fastest).items():
            h[k + "_" + f] = z.where(space & mask)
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
    keys = (
        "fastest back_fast fail_front stall sweepwin normalwin passwin back_gain back_top back_out late_save catchable caught_gap clock_top back_pack back_fast_win space deficit".split()
        + [
            k + "_" + v
            for k in ["near", "mid", "far"]
            for v in ["prob", "win", "top", "fast"]
        ]
    )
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
            stat("late_" + k, val(k))
        for k in ["catchable", "caught_gap", "clock_top", "late_save", "back_gain"]:
            w = val(k)
            best = np.where(np.isnan(w), -np.inf, w).max(axis=1)
            out["max_" + k] = np.where(np.isfinite(best), best, np.nan)
        for k, mask in dict(
            length=np.abs(val("straight") - curr("straight")) <= 50,
            slope=val("hill") == curr("hill"),
            surface=val("track") == curr("track_code"),
            state=val("actual_wet") == curr("wet"),
        ).items():
            for f in ["back_fast", "back_top", "passwin", "fail_front", "late_save"]:
                stat("fit_" + k + "_" + f, np.where(mask, val(f), np.nan))
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)


def main():
    check(PREV / "panel.json")
    check(OUT / "raw.json")
    h = label(pd.read_parquet(OUT / "history.parquet"))
    meta = s.eh.read(PREV / "panel.json")
    base = meta["base"] + sum(meta["groups"].values(), [])
    q = pd.read_parquet(
        PREV / "panel.parquet",
        columns=KEY + base + ["year", "available", "evaluate", "behind", "reach"],
    )
    hist = lag(q, h)
    q = q.join(hist).copy()
    extra = list(hist.columns)
    for k in [
        "late_fail_front_avg",
        "late_stall_avg",
        "late_back_fast_avg",
        "late_fastest_avg",
        "late_back_top_avg",
        "late_passwin_avg",
        "max_catchable",
    ]:
        v = q[k]
        group = v.groupby(q.race_id)
        count = group.transform("count") - v.notna().astype(int)
        name = "others_" + k
        q[name] = (group.transform("sum") - v.fillna(0)) / count.where(count.gt(0))
        extra.append(name)
    fast = q.reach_avg.ge(0.5) & q.reach_n.ge(2)
    vulnerable = fast & q.late_fail_front_avg.ge(0.5)
    for name, v in [("pace_count", fast), ("weak_count", vulnerable)]:
        q["late_" + name] = v.groupby(q.race_id).transform("sum") - v.astype(int)
        extra.append("late_" + name)
    labels = "space pack deficit fastest back_fast fail_front stall cleared sweepwin normalwin passwin behind_win near_prob mid_prob far_prob near_win mid_win far_win back_gain late_save".split()
    x = q.merge(h[KEY + labels + ["known"]], on=KEY, how="left", validate="1:1")
    assert x.known.isna().sum() == 9 and x.loc[x.known.isna(), "reach"].isna().all()
    assert len(x) == len(q) and set(base + extra).isdisjoint(
        labels + ["known", "available", "behind", "reach"]
    )
    assert x.passwin.equals(x.behind.astype(float)) or np.allclose(
        x.passwin, x.behind, equal_nan=True
    )
    x["available"] = x[["known", "available"]].max(axis=1)
    print(x[x.evaluate][labels].agg(["count", "mean"]).T)
    x.to_parquet(OUT / "panel.parquet", index=False)
    save(
        "panel",
        [Path(__file__), PREV / "panel.json", OUT / "raw.json", OUT / "panel.parquet"],
        base=base,
        extra=extra,
        labels=labels,
    )


if __name__ == "__main__":
    main()
