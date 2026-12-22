"""Dated histories, race eligibility, and within-field pressure. No betting outcomes in the feature table."""

from pathlib import Path

import numpy as np
import pandas as pd
from forward_fit import OUT as prev
from forward_fit import check, f, s, sc

OUT = prev.with_name("odds-position-20261211-v1")
HORSES = OUT.parent / "odds-stability-20261211-v1/horses.parquet"
NAMES = ["逃げ", "先行", "好位", "中団", "後方"]


def write(name, files, **extra):
    s.eh.write(OUT / name, dict(**extra, hashes={str(p): s.eh.sha(p) for p in files}))


def exclusions():
    def read(k):
        return pd.read_csv(prev / (k + ".csv"), dtype={"race_id": str})

    scope = read("exclusions")
    arms = read("candidates")
    p = read("tickets")
    after = read("post_tickets")
    for k, ids in dict(
        fwd_select=arms.race_id,
        fwd_primary=p.loc[p["primary"], "race_id"],
        fwd_post=after.race_id,
    ).items():
        scope[k] = scope.race_id.isin(ids)
    scope["unused"] = scope.unused_forward & ~scope[
        ["fwd_select", "fwd_primary", "fwd_post"]
    ].any(axis=1)
    assert len(scope) == 4066 and scope.race_id.is_unique
    print(scope[scope.unused].groupby(["source", "class_name"]).size(), flush=True)
    scope.to_csv(OUT / "exclusions.csv", index=False)
    return scope


def cuts(n):
    # Five nonempty groups for 6+ starters. For 5 horses, no midfield.
    a = np.minimum(np.maximum(4, np.ceil(n * 0.4)), n - 1)
    b = np.minimum(np.maximum(a + 1, np.ceil(n * 0.7)), n - 1)
    return a, b


def position(p, n):
    a, b = cuts(n)
    return np.select(
        [p == 1, p <= 3, p <= a, p <= b, p > b], [0, 1, 2, 3, 4], default=-1
    )


def raw_data():
    z = (
        pd.read_parquet(f.OUT / "labels.parquet")
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    z["date"] = pd.to_datetime(z.race_date)
    z["known"] = pd.concat(
        [z.date + pd.Timedelta(days=7), z.date.map(sc.t.availability())], axis=1
    ).max(axis=1)
    assert z.groupby("horse_id").known.diff().dropna().dt.days.ge(0).all()
    g = z.race_id
    n = g.groupby(g).transform("size")
    z["old_n"] = n
    z["role"] = position(z.early, n)
    z["won"] = z.finish.eq(1).astype(float)
    z["placed"] = z.finish.between(1, 3).astype(float)
    z["pct"] = (z.early - 1) / (n - 1)
    z["gain"] = (z.early - z.finish.where(z.finish.gt(0))) / (n - 1)
    clock = z["last"].where(z["last"].between(250, 600))
    z["slow"] = (clock - clock.groupby(g).transform("median")) / 10
    z["fade"] = z.slow.ge(0.8).astype(float).where(z.slow.notna())
    start = z["first"].where(z["first"].between(250, 600))
    z["gap"] = (start - start.groupby(g).transform("min")) / 10
    z["fight"] = (
        z.gap.le(0.2)
        .groupby(g)
        .transform("sum")
        .ge(3)
        .astype(float)
        .where(start.notna())
    )
    z["idx"] = z.index
    return z


def past(panel, raw):
    q = panel[f.key].copy()
    q["event"] = pd.to_datetime(q.race_date).astype("datetime64[ns]")
    q["ix"] = q.index
    raw["known"] = raw.known.astype("datetime64[ns]")
    raw["horse_id"] = raw.horse_id.astype("string")
    q["horse_id"] = q.horse_id.astype("string")
    j = (
        pd.merge_asof(
            q.sort_values("event"),
            raw[["horse_id", "known", "date", "idx"]].sort_values(["known", "date"]),
            by="horse_id",
            left_on="event",
            right_on="known",
            direction="backward",
        )
        .sort_values("ix")
        .reset_index(drop=True)
    )
    assert (
        j.known.isna()
        | ((j.known <= j.event) & (j.date <= j.event - pd.Timedelta(days=7)))
    ).all()
    ids = pd.factorize(pd.concat([raw.horse_id, q.horse_id], ignore_index=True))[0]
    out = []
    for start in range(0, len(q), 40000):
        last = min(len(q), start + 40000)
        m = j.iloc[start:last]
        ix = m.idx.fillna(-1).to_numpy(dtype=int)[:, None] - np.arange(8)
        ok = (ix >= 0) & (
            ids[: len(raw)][ix] == ids[len(raw) + start : len(raw) + last, None]
        )

        def val(k):
            return np.where(ok, raw[k].to_numpy(dtype=float)[ix], np.nan)

        role = val("role")
        valid = role >= 0
        win = val("won")
        place = val("placed")
        late = val("slow")
        move = val("gain")
        fight = val("fight") == 1
        fade = val("fade")

        def avg(x):
            n = np.isfinite(x).sum(1)
            return np.nansum(x, axis=1) / np.where(n > 0, n, np.nan)

        a = dict(
            known=m.known.to_numpy(),
            recent=m.date.to_numpy(),
            runs=ok.sum(1),
            role_runs=valid.sum(1),
            previous=role[:, 0],
            prev_early=val("early")[:, 0],
            prev_dist=val("meters")[:, 0],
            prev_track=val("track")[:, 0],
            prev_finish=val("finish")[:, 0],
            avg_pos=avg(val("pct")),
            recent_pos=avg(val("pct")[:, :3]),
            early_gap=avg(val("gap")[:, :3]),
            late_delta=avg(late),
            slow_rate=avg(fade),
            past_win=avg(win),
            past_top=avg(place),
            past_gain=avg(move),
            tough_win=avg(np.where(fight, win, np.nan)),
            press_late=avg(np.where(fight, late, np.nan)),
            led_slow=avg(np.where(valid & (role <= 1), fade, np.nan)),
        )
        for k in range(5):
            r = role == k
            n = r.sum(1)
            for name, x in dict(
                count=n,
                victory=(r & (win == 1)).sum(1),
                podium=(r & (place == 1)).sum(1),
                cost=avg(np.where(r, late, np.nan)),
                move=avg(np.where(r, move, np.nan)),
                busy=(r & fight).sum(1),
            ).items():
                a[name + str(k)] = x
        out.append(pd.DataFrame(a))
    return pd.concat(out, ignore_index=True)


def opponents(x):
    # A clash is a set of close pre-race first-3F profiles, with the self row removed.
    g = x.race_id
    speed = x.form_first3f_frac_mean3.fillna(x.recent_pos)
    fast = speed.le(1 / 3)
    x["rival_fast"] = fast.groupby(g).transform("sum") - fast.astype(int)
    x["speed_pct"] = speed.groupby(g).rank(pct=True)
    x["rail_pressure"] = fast.groupby(g).cumsum() - fast.astype(int)
    x["outer_pressure"] = x.rival_fast - x.rail_pressure
    x["pace_gap"] = speed - speed.groupby(g).transform("min")
    x["other_ability"] = x.relative_idm_rank.where(fast).groupby(g).transform(
        "sum"
    ).fillna(0) - x.relative_idm_rank.where(fast, 0).fillna(0)
    near = np.zeros(len(x), np.int16)
    close = np.zeros(len(x), np.int16)
    for step in range(1, 18):
        for sign in (-1, 1):
            b = speed.groupby(g, sort=False).shift(sign * step)
            rivals = speed.sub(b).abs().le(0.08) & b.le(0.4)
            close += rivals.to_numpy(np.int16)
            if step <= 2:
                near += rivals.to_numpy(np.int16)
    x["matched"] = close
    x["adjacent"] = near
    x["trip_change"] = x.distance - x.prev_dist
    x["surface_pair"] = 10 * x.prev_track + x.track_code
    return x


def main():
    OUT.mkdir(exist_ok=True)
    for k in ["fits", "selection", "result", "audit", "delivery", "verified", "export"]:
        check(prev / (k + ".json"))
    scope = exclusions()
    raw = raw_data()
    feats = f.own + f.context + ["strong_front", "near_pairs"]
    x = f.data()[f.key + ["year"] + feats].copy()
    x = x[x.year.ge(2018)].reset_index(drop=True)
    h = past(x, raw)
    x = opponents(pd.concat([x, h], axis=1))
    x = x.merge(
        raw[
            f.key
            + [
                "role",
                "won",
                "placed",
                "fade",
                "slow",
                "fight",
                "early",
                "final_corner",
                "gap",
            ]
        ],
        on=f.key,
        how="left",
        validate="1:1",
    )
    x["evaluate"] = x.race_id.isin(scope.race_id)
    assert x.evaluate.sum() == 60205
    assert x.field_size.min() >= 5
    for col in x.select_dtypes("float64"):
        x[col] = x[col].astype("float32")
    print(x.groupby("year").evaluate.agg(["size", "sum"]), flush=True)
    x.to_parquet(OUT / "panel.parquet", index=False)
    write(
        "inputs.json",
        [
            Path(__file__),
            Path(f.__file__),
            OUT / "exclusions.csv",
            OUT / "panel.parquet",
            prev / "export.json",
            f.OUT / "labels.parquet",
            *s.p.FILES,
            HORSES,
            *[
                prev / (k + ".csv")
                for k in ("tickets", "post_tickets", "candidates", "exclusions")
            ],
        ],
    )


if __name__ == "__main__":
    main()
