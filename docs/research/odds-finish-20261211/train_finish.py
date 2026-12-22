"""Yearly forecasts. Labels and their availability are separated from prediction inputs."""

from pathlib import Path

import forecast as f
import numpy as np
import pandas as pd
import select_rebound as r

s = f.s
OUT = f.OUT.with_name("odds-finish-20261211-v1")
BASE = f.own + f.context


def availability():
    dates = {}
    for day, v in s.eh.read(s.OUT / "receipts.json")["days"].items():
        if day > "2026-11-08":
            receipt = Path("artifacts/jrdb-archive200/raw/receipts") / (
                v["ref"] + ".json"
            )
            dates[pd.Timestamp(day)] = pd.Timestamp(
                s.eh.read(receipt)["observed_at"]
            ).tz_convert("Asia/Tokyo").tz_localize(None).normalize() + pd.Timedelta(
                days=1
            )
    return dates


def past(df):
    raw = (
        pd.read_parquet(f.OUT / "labels.parquet")
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    raw["day"] = pd.to_datetime(raw.race_date)
    raw["avail"] = pd.concat(
        [raw.day + pd.Timedelta(days=7), raw.day.map(availability())], axis=1
    ).max(axis=1)
    raw["success"] = raw.finish.eq(1).astype(float)
    raw["podium"] = raw.finish.between(1, 3).astype(float)
    raw["kick"] = raw.groupby("race_id")["last"].rank(method="min").le(3).astype(float)
    raw["count"] = raw.groupby("race_id").horse_id.transform("size")
    raw["gain"] = (raw.final_corner - raw.finish.where(raw.finish.gt(0))) / (
        raw["count"] - 1
    )
    assert not raw.duplicated(["horse_id", "day"]).any()
    assert raw.groupby("horse_id").avail.diff().dt.days.dropna().ge(0).all()
    raw["ix"] = np.arange(len(raw))
    v = df[["horse_id", "race_date", "distance", "track_code"]].copy()
    v["day"] = pd.to_datetime(v.race_date)
    v["row"] = np.arange(len(v))
    v["horse_id"] = v.horse_id.astype("string")
    raw["horse_id"] = raw.horse_id.astype("string")
    v["day"] = v.day.astype("datetime64[ns]")
    raw["avail"] = raw.avail.astype("datetime64[ns]")
    join = pd.merge_asof(
        v.sort_values("day"),
        raw[["horse_id", "avail", "ix", "day"]]
        .rename(columns={"day": "prev_day"})
        .sort_values(["avail", "prev_day"]),
        by="horse_id",
        left_on="day",
        right_on="avail",
        direction="backward",
    ).sort_values("row")
    assert ((join.day - join.prev_day).dt.days.dropna() >= 7).all()
    # Last 10 available starts from the full flat archive, including races with no odds.
    ptr = join.ix.fillna(-1).to_numpy(dtype=int)[:, None] - np.arange(10)
    hids = pd.factorize(pd.concat([raw.horse_id, v.horse_id], ignore_index=True))[0]
    ok = (ptr >= 0) & (hids[: len(raw)][ptr] == hids[len(raw) :, None])

    def val(c):
        return np.where(ok, raw[c].to_numpy(dtype=float)[ptr], np.nan)

    corner = val("final_corner")
    early = val("early")
    placed = val("podium")
    wins = val("success")
    kick = val("kick")
    move = val("gain")
    lead = corner <= 3
    chase = corner >= 4
    same = (val("track") == df.track_code.to_numpy()[:, None]) & (
        abs(val("meters") - df.distance.to_numpy()[:, None]) <= 200
    )
    stats = {}
    for name, mask in [
        ("history", ok),
        ("press", lead),
        ("rally", chase),
        ("deep_run", corner >= 7),
        ("wire", (early <= 3) & lead),
        ("sprint_end", chase & (kick == 1)),
        ("local", same),
    ]:
        n = mask.sum(1)
        w = (mask & (wins == 1)).sum(1)
        b = (mask & (placed == 1)).sum(1)
        stats[name + "_runs"] = n
        stats[name + "_wins"] = w
        stats[name + "_places"] = b
        stats[name + "_rate"] = (w + 0.4) / (n + 5)
        stats[name + "_convert"] = (w + 1) / (b + 3)
        if name in ("press", "rally"):
            stats[name + "_move"] = np.where(mask & np.isfinite(move), move, 0).sum(
                1
            ) / np.maximum(n, 1)
            stats[name + "_kick"] = (mask & (kick == 1)).sum(1) / np.maximum(n, 1)
    stats["repeated_minor"] = stats["history_places"] - stats["history_wins"]
    stats["recent_places"] = (placed[:, :3] == 1).sum(1)
    stats["recent_wins"] = (wins[:, :3] == 1).sum(1)
    stats["lost_lead"] = ((corner == 1) & (wins == 0)).sum(1)
    stats["caught"] = ((early <= 3) & (corner > 3)).sum(1)
    return pd.DataFrame(stats, index=df.index)


def main():
    OUT.mkdir(exist_ok=True)
    z, _ = r.load()
    df = f.data()
    hist = past(df)
    df = pd.concat([df, hist], axis=1)
    full = BASE + list(hist)
    df["success"] = df.finish.eq(1).astype(float)
    df["press_win"] = (df.success.eq(1) & df.final_corner.between(1, 3)).astype(float)
    df["rally_win"] = (df.success.eq(1) & df.final_corner.ge(4)).astype(float)
    df["elig"] = df.meters.notna() & df.race_date.ge("2017")
    df["test"] = df.race_id.isin(z.race_id)
    assert df.test.sum() == len(z)
    assert (
        df.loc[df.test, "success"]
        == df.loc[df.test, "press_win"] + df.loc[df.test, "rally_win"]
    ).all()
    folds = []
    tasks = [
        ("simple", "success", BASE),
        ("direct", "success", full),
        ("conv0", "success", BASE),
        ("conv", "success", full),
        ("press_p", "press_win", full),
        ("rally_p", "rally_win", full),
    ]
    for yr in range(2021, 2027):
        cutoff = pd.Timestamp(year=yr, month=1, day=1) - pd.Timedelta(days=7)
        tr = df.elig & df.race_date.le(str(cutoff.date()))
        te = df.year.eq(yr) & df.test
        assert df.loc[tr, "year"].max() < yr
        folds.append(
            dict(
                year=yr,
                last=df.loc[tr, "race_date"].max(),
                train=int(tr.sum()),
                races=int(df.loc[tr, "race_id"].nunique()),
                places=int((tr & df.placed.eq(1)).sum()),
                test=int(te.sum()),
            )
        )
        print(folds[-1], flush=True)
        for name, label, cols in tasks:
            mask = tr & df.placed.eq(1) if name.startswith("conv") else tr
            df.loc[te, name] = f.fit(
                df[cols],
                df[label].to_numpy(),
                mask.to_numpy(),
                te.to_numpy(),
                True,
                rounds=65,
                cat=["venue", "route"],
            )
    cols = [a for a, _, _ in tasks] + list(hist)
    u = z[f.key].merge(
        df.loc[df.test, f.key + cols], on=f.key, validate="1:1", how="left"
    )
    assert u[cols].notna().all().all()
    for name in ["direct", "simple"]:
        u[name] = u[name] / u.groupby("race_id")[name].transform("sum")
    total = (u.press_p + u.rally_p).groupby(u.race_id).transform("sum")
    for name in ["press_p", "rally_p"]:
        u[name] = u[name] / total
    u["joint_win"] = u.press_p + u.rally_p
    for name in ["direct", "simple", "joint_win"]:
        assert np.allclose(u.groupby("race_id")[name].sum(), 1)
    u.to_parquet(OUT / "predictions.parquet", index=False)
    s.eh.write(
        OUT / "fits.json",
        dict(
            folds=folds,
            base=BASE,
            extra=list(hist),
            hashes={
                str(k): s.eh.sha(k)
                for k in [
                    Path(__file__),
                    Path(f.__file__),
                    f.OUT / "fits.json",
                    f.OUT / "labels.parquet",
                    r.OUT / "delivery.json",
                    OUT / "predictions.parquet",
                    *s.p.FILES,
                ]
            },
        ),
    )


if __name__ == "__main__":
    main()
