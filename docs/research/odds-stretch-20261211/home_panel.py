"""Past late pace, resilience, second efforts, conditions and closing threats."""

from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import BEND, KEY, OUT, check, s, save


def labels(h):
    h = h.sort_values(["race_id", "horse_number"]).reset_index(drop=True)
    grp = pd.factorize(h.race_id)[0]
    ids = np.full((grp.max() + 1, 18), -1, dtype=int)
    ids[grp, h.groupby("race_id").cumcount()] = h.index
    # Rivals starting behind the top three and closing faster, within 0.3 s either side at finish.
    near = []
    for i in range(0, len(h), 30000):
        v = h.iloc[i : i + 30000]
        idx = ids[grp[i : i + len(v)]]

        def get(k):
            return h[k].to_numpy(float)[idx]

        margin = get("seconds_back") - v.seconds_back.to_numpy()[:, None]
        challenger = (
            (idx >= 0)
            & (get("s4") > 3)
            & (get("endtime") < v.endtime.to_numpy()[:, None])
            & (np.abs(margin) < 0.30001)
        )
        held = (get("finish") > v.finish.to_numpy()[:, None]) | ~challenger
        near.append(pd.DataFrame(dict(contested=challenger.any(1), held=held.all(1))))
    h = h.join(pd.concat(near, ignore_index=True))
    possible = h.front.eq(1) & h.seconds_back.notna() & h.endtime.notna()
    h["tight"] = h.contested.astype(float).where(possible)
    h["resist"] = h.held.astype(float).where(possible & h.contested)
    h["defy"] = h.won.where(possible & h.contested)
    h["strong"] = h.blade.where(h.front.eq(1))
    h["recovery"] = (
        h.finish.lt(h.s4).astype(float).where(h.s3.lt(h.s4) & h.finish.gt(0))
    )
    h["reverse_run"] = h.won.where(h.s3.lt(h.s4) & h.front.eq(1))
    h["drop"] = h.s3.lt(h.s4).astype(float).where(h.front.eq(1) & h.s3.notna())
    h["finish_edge"] = h.surge.where(h.front.eq(1))
    h["close_from_back"] = h.blade.where(h.front.eq(0))
    h["catch"] = h.won.where(h.chaser.eq(1))
    h["catching"] = (
        ((h.chaser == 1) & h.placed.eq(1)).astype(float).where(h.chaser.notna())
    )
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
    groups = dict(
        power="surge acc late_edge blade kick strong attack finish_edge gainwin".split(),
        hold="tight resist defy sustain finishwin".split(),
        rally="regain recovery reverse_run drop recover".split(),
        back="chaser close_from_back catch catching fromback".split(),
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

        out = {"usable_runs": valid.sum(1), "history_date": t.known.to_numpy()}

        def stat(key, v):
            n = np.isfinite(v).sum(1)
            out[key + "_n"] = n
            out[key + "_avg"] = np.nansum(v, axis=1) / np.where(n > 0, n, np.nan)

        for group, keys in groups.items():
            for k in keys:
                x = val(k)
                stat(group + "_" + k, x)
                if k in [
                    "surge",
                    "blade",
                    "attack",
                    "regain",
                    "resist",
                    "catching",
                    "finishwin",
                ]:
                    out[group + "_" + k + "_recent"] = x[:, 0]
        for env, mask in dict(
            surf=val("track") == curr("track_code"),
            similar=np.abs(val("straight") - curr("straight")) <= 50,
            slope=val("hill") == curr("hill"),
            state=val("actual_wet") == curr("wet"),
            matched=(val("track") == curr("track_code"))
            & (val("actual_wet") == curr("wet")),
        ).items():
            for k in ["finishwin", "sustain", "surge", "chaser"]:
                stat("env_" + env + "_" + k, np.where(mask, val(k), np.nan))
        frames.append(pd.DataFrame(out))
    return pd.concat(frames, ignore_index=True)


def main():
    check(OUT / "raw.json")
    q = pd.read_parquet(OUT / "source.parquet")
    h = labels(pd.read_parquet(OUT / "history.parquet"))
    hist = lag(q, h)
    q = q.join(hist).copy()
    assert q.history_date.isna().eq(q.usable_runs.eq(0)).all()
    q["straight_long"] = q.straight.ge(400).astype(float).where(q.straight.notna())
    q["turf_wet"] = q.wet * q.track_code.eq(1)
    for k in [
        "back_chaser_avg",
        "back_catching_avg",
        "power_surge_avg",
        "power_blade_avg",
        "back_close_from_back_avg",
        "hold_finishwin_avg",
        "env_matched_chaser_avg",
    ]:
        v = q[k]
        group = v.groupby(q.race_id)
        count = group.transform("count") - v.notna().astype(int)
        q["rivals_" + k] = (group.transform("sum") - v.fillna(0)) / count.where(
            count.gt(0)
        )
        best = group.rank(method="first", ascending=False)
        other = v.where(best.le(2) & best.ne(1)).groupby(q.race_id).transform("max")
        q["threat_" + k] = group.transform("max").where(best.ne(1), other)
        q["gap_" + k] = v - q["threat_" + k]
    # Subtract self using the complete starting field before filtering by observed corner positions.
    danger = q.back_chaser_avg.ge(0.25) & q.power_blade_n.ge(2)
    q["strong_rivals"] = danger.groupby(q.race_id).transform("sum") - danger.astype(int)
    meta = s.eh.read(BEND / "panel.json")
    base = meta["base"] + meta["extra"]
    groups = {
        k: [c for c in hist.columns if c.startswith(k + "_")]
        for k in ["power", "hold", "rally", "back", "env"]
    }
    groups["env"] += [
        "straight",
        "hill",
        "straight_long",
        "state",
        "wet",
        "turf_wet",
        "lane",
    ]
    groups["opponents"] = [
        c
        for c in q.columns
        if c not in base and c.startswith(("rivals_", "threat_", "gap_"))
    ] + ["strong_rivals"]
    extra = sum(groups.values(), [])
    assert len(set(base + extra)) == len(base) + len(extra)
    responses = "attack tight resist defy sustain recovery reverse_run regain chaser catching strong surge acc actual_wet text_rally text_hold text_kick".split()
    x = q[
        KEY
        + base
        + extra
        + "state_src year evaluate available history_date usable_runs convert behind reach won s1 s2 s3 s4 name".split()
    ].merge(h[KEY + responses], on=KEY, how="left", validate="1:1")
    assert len(x) == len(q)
    print(
        x.groupby("year")[
            ["convert", "attack", "resist", "recovery", "reverse_run", "chaser"]
        ].count(),
        flush=True,
    )
    print(x[x.evaluate].groupby("state_src").race_id.nunique())
    x.to_parquet(OUT / "panel.parquet", index=False)
    save(
        "panel",
        [Path(__file__), OUT / "raw.json", OUT / "panel.parquet"],
        base=base,
        groups=groups,
        labels=responses,
    )


if __name__ == "__main__":
    main()
