"""Rebuild previous bets, freeze pre-race panel, separate realized outcomes."""

from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "odds-market67-20261211"
sys.path.insert(0, str(PREV))
from model67 import KEY, sha, folder  # noqa: E402
from score67 import s as s  # noqa: E402

OUT = folder("chase104")


def write(t, name):
    t.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8f")


def ledger():
    src = folder("market67") / "audit.parquet"
    assert (
        sha(src) == json.loads((PREV / "result.json").read_text())["hashes"][src.name]
    )
    x = pd.read_parquet(src)
    x = x.drop(columns=[k for k in x if k.startswith("M") or k in ["annual", "fixed"]])
    x["upper"] = x.class_name.isin(["2勝", "3勝", "オープン"])
    candidate = (
        x.free
        & x.valid
        & x.six
        & x.upper
        & x.D_rank.between(4, 7)
        & x.f_cross.gt(0)
        & x.trip_change.ge(0)
    )
    sel = (
        x[candidate]
        .sort_values(["path67", "horse_number"], ascending=[False, True])
        .drop_duplicates("race_id")
    )
    x["prior207"] = x.index.isin(sel.index)
    x["prior104"] = x.prior207 & x.retained.lt(0.2)
    chk = pd.read_csv(PREV / "both-detail.csv", dtype={"レースID": str})
    q = x[x.prior207].merge(
        chk,
        left_on=["race_id", "horse_number", "paid", "source", "low"],
        right_on=["レースID", "馬番", "払戻円", "オッズ元", "単勝"],
        validate="1:1",
    )
    assert (
        len(q) == len(sel) == len(chk) == 224
        and q.prior104.eq(q.K制約解除で増えたレース).all()
        and np.allclose(q.decision, q.判断時点JST分, atol=1e-7, rtol=0)
    )
    x["A_high"] = x.existing | x.prior207
    assert x[x.A_high].race_id.is_unique
    x["remain"] = x.free & ~x.groupby("race_id").A_high.transform("any")
    for src, n, paid, remain in [("JRDB", 1171, 187240, 2732), ("JRA", 61, 5010, 71)]:
        u = x[x.source.eq(src)]
        assert (
            u.A_high.sum() == n
            and u.paid[u.A_high].sum() == paid
            and u[u.remain].race_id.nunique() == remain
        )
    return x


def rivals(cards):
    a = cards.sort_values(
        ["race_id", "idm", "horse_number"], ascending=[True, False, True]
    ).copy()
    rank = a.groupby("race_id").cumcount()
    top = a.idm.where(rank.lt(3)).groupby(a.race_id).transform("sum")
    fourth = a.idm.where(rank.eq(3)).groupby(a.race_id).transform("max")
    a["enemy"] = (top + (fourth - a.idm).where(rank.lt(3), 0)) / 3
    return a[KEY + ["idm", "enemy"]]


def history(x):
    cfg = json.loads((PREV / "fit.json").read_text())
    file = folder("stretch") / "history.parquet"
    assert sha(file) == cfg["history"] and all(
        sha(Path(p)) == v for p, v in cfg["cards"].items()
    )
    cards = rivals(
        pd.concat(
            [pd.read_parquet(p, columns=KEY + ["idm"]) for p in cfg["cards"]],
            ignore_index=True,
        )
    )
    x = x.merge(cards, on=KEY, how="left", validate="1:1")
    h = (
        pd.read_parquet(
            file,
            columns=KEY
            + "meters track date known s3 s4 finish gap first last slow late_rank old_n seconds_back".split(),
        )
        .merge(cards, on=KEY, how="left", validate="1:1")
        .sort_values(["horse_id", "date"])
        .reset_index(drop=True)
    )
    assert h.groupby("horse_id").known.diff().dropna().ge(pd.Timedelta(0)).all()
    h["venue"] = h.race_id.str.slice(4, 6).astype(int)
    h["tempo"] = h["first"].where(h.gap.eq(0)) / 10
    h["seconds"] = h["first"] / 10
    ix = pd.merge_asof(
        x[["horse_id"]]
        .assign(day=pd.to_datetime(x.race_date).astype("datetime64[ns]"), seq=x.index)
        .sort_values("day"),
        h[["horse_id"]]
        .assign(known=h.known.astype("datetime64[ns]"), i=h.index)
        .sort_values(["known", "i"]),
        by="horse_id",
        left_on="day",
        right_on="known",
        allow_exact_matches=False,
    ).sort_values("seq")
    idx = ix.i.fillna(-1).to_numpy(int)[:, None] - np.arange(5)
    ok = (idx >= 0) & (h.horse_id.to_numpy()[idx] == x.horse_id.to_numpy()[:, None])
    for k in ["known", "date"]:
        assert ((h[k].to_numpy()[idx] < ix.day.to_numpy()[:, None]) | ~ok).all()

    def vals(k):
        return np.where(ok, h[k].to_numpy(float, na_value=np.nan)[idx], np.nan)

    def mean(arr):
        n = np.isfinite(arr).sum(axis=1)
        return np.nansum(arr, axis=1) / np.where(n, n, np.nan)

    for key in [
        "meters",
        "track",
        "venue",
        "gap",
        "enemy",
        "s4",
        "late_rank",
        "seconds",
        "finish",
        "slow",
        "seconds_back",
    ]:
        x["last_" + key] = vals(key)[:, 0]
    x["hist_n"] = ok.sum(axis=1)
    x["enemy_n"] = np.isfinite(vals("enemy")[:, :3]).sum(axis=1)
    x["ease"] = (mean(vals("enemy")[:, :3]) - x.enemy).round(8)
    x["ease_last"] = (x.last_enemy - x.enemy).round(8)
    x["class_gap"] = x.enemy - x.idm
    x["past_late3"] = mean(
        np.where(np.isfinite(vals("late_rank")), vals("late_rank") <= 3, np.nan)
    )
    x["past_kick"] = mean(-vals("slow"))
    x["past_behind3"] = mean(
        np.where((vals("s4") >= 4) & (vals("finish") >= 1), vals("finish") <= 3, np.nan)
    )
    same = vals("track") == x.track_code.to_numpy()[:, None]
    nearby = same & (abs(vals("meters") - x.distance.to_numpy()[:, None]) <= 200)
    x["near_starts"] = nearby.sum(axis=1)
    x["near_podium"] = (nearby & (vals("finish") >= 1) & (vals("finish") <= 3)).sum(
        axis=1
    )
    x["near_kick"] = mean(np.where(nearby, -vals("slow"), np.nan))
    x["hard_close"] = (
        (vals("enemy")[:, :3] > x.enemy.to_numpy()[:, None])
        & (vals("seconds_back")[:, :3] <= 0.5)
    ).sum(axis=1)
    x["last_date"] = pd.to_datetime(
        np.where(ok[:, 0], h.date.to_numpy()[idx[:, 0]], np.datetime64("NaT", "ns"))
    )
    x["same_surface"] = x.track_code.eq(x.last_track)
    x["matched_trip"] = x.last_meters.eq(x.distance - x.trip_change)
    races = h[h.tempo.notna()].drop_duplicates("race_id")
    for year, t in x.groupby("year"):
        r = races[races.known.lt(pd.Timestamp(int(year), 1, 1))]
        stats = r.groupby(["venue", "track", "meters"]).tempo.agg(["median", "size"])
        for prefix, cols in [
            ("prev", ["last_venue", "last_track", "last_meters"]),
            ("curr", ["venue", "track_code", "distance"]),
        ]:
            pred = stats.reindex(pd.MultiIndex.from_frame(t[cols]))
            x.loc[t.index, prefix + "_pace"] = (
                pred["median"].where(pred["size"].ge(10)).to_numpy()
            )
    x["relief"] = (
        (x.curr_pace - x.prev_pace).round(3).where(x.same_surface & x.matched_trip)
    )
    return x, h


def main():
    OUT.mkdir(exist_ok=True)
    x, h = history(ledger())
    base = folder("sustain")
    for name, meta in [("pred", "fit"), ("panel", "panel")]:
        path = base / (name + ".parquet")
        m = json.loads((base / (meta + ".json")).read_text())
        assert sha(path) == next(
            v for k, v in m["hashes"].items() if k.endswith("/" + path.name)
        )
        if name == "pred":
            assert all(int(t["through"][:4]) < t["year"] for t in m["folds"])
        a = pd.read_parquet(
            path,
            columns=KEY
            + (
                "p_run_sustained p_run_burst p_run_passwin"
                if name == "pred"
                else "hist_sustained_avg hist_burst_avg hist_good_finish_avg sustained burst"
            ).split(),
        )
        x = x.merge(a, on=KEY, how="left", validate="1:1")
    x["kick_p"] = x.p_run_sustained + x.p_run_burst
    x["kick_rank"] = x.groupby("race_id").kick_p.rank(ascending=False, method="min")
    x["long_rank"] = x.groupby("race_id").p_run_sustained.rank(
        ascending=False, method="min"
    )
    x["off_win"] = (1 - x.retained) * x.outside67
    assert x.loc[x.remain, ["off_win", "kick_p"]].notna().all().all()
    t = x.sort_values(["race_id", "market_rank", "horse_number"]).copy()
    t["order"] = t.groupby("race_id").cumcount() + 1
    for n in [1, 3]:
        a = (
            t[t.order.le(n)]
            .groupby("race_id")[["support", "D_win", "win", "total67"]]
            .sum()
            .add_prefix("fav" + str(n) + "_")
        )
        x = x.join(a, on="race_id")
        x[f"premium{n}"] = x[f"fav{n}_support"] - x[f"fav{n}_D_win"]
    x = x.merge(
        h[KEY + ["seconds", "gap", "slow", "tempo"]].rename(
            columns={
                "gap": "actual_gap",
                "slow": "actual_slow",
                "seconds": "actual_seconds",
            }
        ),
        on=KEY,
        how="left",
        validate="1:1",
    )
    x["actual_tempo"] = x.groupby("race_id").tempo.transform("min")
    x["pace_delta"] = x.actual_seconds - x.actual_gap - (x.last_seconds - x.last_gap)
    x["clock_delta"] = x.actual_seconds - x.last_seconds
    x["gap_delta"] = x.actual_gap - x.last_gap
    for col in ["pace_delta", "clock_delta", "gap_delta"]:
        x[col] = x[col].round(3).where(x.same_surface & x.matched_trip)
    x["actual_kick"] = -x.actual_slow
    x["previous_kick"] = -x.last_slow
    x["actual_late3"] = x.rank_end.le(3)
    x["actual_advance"] = x.s4.lt(x.s3)
    x["actual_back"] = x.s4.ge(6)
    x["prior103"] = x.prior207 & ~x.prior104
    x.to_parquet(OUT / "panel.parquet", index=False)
    print(
        x[x.prior104 & x.win][
            [
                "name",
                "last_meters",
                "ease",
                "relief",
                "clock_delta",
                "actual_gap",
                "sustained",
                "burst",
                "kick_rank",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
