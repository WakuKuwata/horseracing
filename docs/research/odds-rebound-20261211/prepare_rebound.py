"""Build last-run diagnostics from archived, eligible starts only."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import select_resilience as q

s, f = q.s, q.tr.f
OUT = q.OUT.with_name("odds-rebound-20261211-v4")


def prior_starts(z):
    raw = f.data()
    basic = pd.read_parquet(f.OUT / "labels.parquet")
    x = basic.merge(
        raw[f.key + ["frame", "cls", "fast_count", "relative_idm_rank"]],
        on=f.key,
        how="left",
        validate="1:1",
    ).merge(q.tr.race_bins(raw), on="race_id", how="left", validate="m:1")
    x["distance"] = x.meters
    x["track_code"] = x.track
    x["venue"] = x.race_id.str[4:6].astype(int)
    x["field_size"] = x.groupby("race_id").race_id.transform("size")
    x["seconds"] = x["first"].groupby(x.race_id).transform("min") / 10
    x["front"] = x.early.between(1, 3).astype(int)
    x["placed"] = x.finish.between(1, 3).astype(int)
    x["held"] = (x.front * x.placed).groupby(x.race_id).transform("sum")
    x["split_rank"] = x.groupby("race_id")["last"].rank(method="min")
    x["delta_sec"] = x.seconds - x.refsec
    x["fronts"] = x.front.groupby(x.race_id).transform("sum")
    x["others_held"] = x.held - x.front * x.placed
    x["day"] = pd.to_datetime(x.race_date)
    x["was_forward"] = x.early.between(1, 3)
    x["hard"] = (x.delta_sec.lt(-0.4) & x.was_forward) | (
        x.delta_sec.gt(0.4) & x.early.ge(7)
    )
    x["late_move"] = x.final_corner - x.finish
    x["credit"] = x.finish.ge(4) & (x.late_move.ge(3) | x.split_rank.le(3) | x.hard)
    avail = {}
    for day, v in s.eh.read(s.OUT / "receipts.json")["days"].items():
        if day > "2026-11-08":
            receipt = Path("artifacts/jrdb-archive200/raw/receipts") / (
                v["ref"] + ".json"
            )
            avail[pd.Timestamp(day)] = pd.Timestamp(
                s.eh.read(receipt)["observed_at"]
            ).tz_convert("Asia/Tokyo").tz_localize(None).normalize() + pd.Timedelta(
                days=1
            )
    x["available"] = pd.concat(
        [x.day + pd.Timedelta(days=7), x.day.map(avail)], axis=1
    ).max(axis=1)
    assert not x.duplicated(["horse_id", "day"]).any()
    cols = "day race_id finish distance track_code venue field_size frame early final_corner split_rank scenario delta_sec late_move others_held cls relative_idm_rank fast_count".split()
    v = z[f.key + ["previous_days_ago", "previous_finish_order"]].copy()
    v["target"] = pd.to_datetime(v.race_date)
    v["day"] = v.target - pd.to_timedelta(v.previous_days_ago.astype(float), unit="D")
    v = v.merge(
        x[["horse_id", "available"] + cols].rename(
            columns={k: "prev_" + k for k in cols if k != "day"}
        ),
        on=["horse_id", "day"],
        how="left",
        validate="m:1",
    )
    ok = (
        v.target.ge(v.available)
        & v.prev_finish.eq(v.previous_finish_order.astype(float))
        & v.prev_finish.gt(0)
    )
    v["prev_valid"] = ok
    v.loc[~ok, ["prev_" + k for k in cols if k != "day"]] = np.nan
    v["prev_day"] = v.day.where(ok).dt.strftime("%Y-%m-%d")
    assert ((v.target - v.day)[ok].dt.days >= 7).all()
    # Aggregate the last three starts that were eligible by the decision date.
    hist = x[["horse_id", "day", "available", "hard", "credit"]].sort_values(
        ["horse_id", "day"]
    )
    assert hist.groupby("horse_id").available.diff().dt.days.dropna().ge(0).all()
    for k in ["hard", "credit"]:
        hist["hist_" + k] = hist[k].astype(int) + sum(
            hist.groupby("horse_id")[k].shift(j, fill_value=False).astype(int)
            for j in (1, 2)
        )
    v["row"] = np.arange(len(v))
    v = pd.merge_asof(
        v.sort_values("target"),
        hist.sort_values(["available", "day"]).rename(columns={"day": "latest"}),
        left_on="target",
        right_on="available",
        by="horse_id",
        direction="backward",
    ).sort_values("row")
    assert (v.latest.isna() | v.latest.lt(v.target)).all()
    h = v[f.key + [k for k in v if k.startswith(("prev_", "hist_"))]].copy()
    # Use the same pinned SED version as the passing positions, not a cached time gap.
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    margins = []
    needed = set(h.prev_day.dropna())
    for day, raw, _ in s.eh.members():
        if day not in needed:
            continue
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        times = []
        for b in raw.splitlines():
            if (
                len(b) < 316
                or b[66:67] not in (b"1", b"2")
                or b[142:143] in (b"1", b"2")
                or b[18:26] != day.replace("-", "").encode()
            ):
                continue
            v = b[143:147]
            if not (
                b[140:142].strip().isdigit() and int(b[140:142]) > 0 and v.isdigit()
            ):
                continue
            horse = s.eh.horse_id_from_blood_no(
                b[10:18].decode("ascii"), race_year=int(day[:4])
            )
            clock = int(v[:1]) * 600 + int(v[1:])
            if horse is not None and clock > 0:
                times.append((b[:8], horse, clock))
        best = {}
        for race, _, clock in times:
            best[race] = min(best.get(race, clock), clock)
        margins.extend(
            (day, horse, (clock - best[race]) / 10) for race, horse, clock in times
        )
    return h.merge(
        pd.DataFrame(margins, columns=["prev_day", "horse_id", "beaten"]),
        on=["prev_day", "horse_id"],
        how="left",
        validate="m:1",
    )


def main():
    z, _ = q.load()
    OUT.mkdir(exist_ok=True)
    h = prior_starts(z)
    assert (z[f.key].to_numpy() == h[f.key].to_numpy()).all()
    h.to_parquet(OUT / "history.parquet", index=False)
    s.eh.write(
        OUT / "inputs.json",
        {
            str(p): s.eh.sha(p)
            for p in [
                Path(__file__),
                Path(q.__file__),
                q.OUT / "delivery.json",
                q.OUT / "forecast.parquet",
                q.OUT / "tickets.csv",
                f.OUT / "fits.json",
                OUT / "history.parquet",
            ]
        },
    )
    print(h.prev_valid.sum())


if __name__ == "__main__":
    main()
