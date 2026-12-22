"""Annual estimates of moving up, winning from the front and winning otherwise."""

from pathlib import Path

import numpy as np
import pandas as pd
from margins import OUT as maiden
from margins import check, f, sc

s = sc.s
OUT = maiden.with_name("odds-forward-20261211-v1")


def record(name, files, **extra):
    s.eh.write(OUT / name, dict(**extra, hashes={str(k): s.eh.sha(k) for k in files}))


def cards():
    index = s.eh.INDEX
    assert (
        s.eh.sha(index)
        == s.eh.read(index.parent / "qualification.final.json")[
            "adopted_bundle_files_file_sha"
        ]
    )
    rows = []
    for v in s.eh.read(index):
        if v["kind"] != "BAC" or v["data_date"] < "2016":
            continue
        file = Path(v["path"])
        assert v["bytes_verified"] and s.eh.sha(file) == v["sha256"]
        for b in file.read_bytes().splitlines():
            if len(b) < 27 or b[24:25] not in [b"1", b"2"] or not b[20:27].isdigit():
                continue
            date = b[8:16].decode()
            if date != v["data_date"].replace("-", ""):
                continue
            rid = s.eh.race_id_from_key(b[:8].decode(), file_year=int(date[:4]))
            if rid:
                rows.append(
                    (
                        rid,
                        v["data_date"],
                        int(b[20:24]),
                        int(b[24:25]),
                        int(b[25:26]),
                        int(b[26:27]),
                    )
                )
    keys = ["race_id", "race_date", "distance", "track_code"]
    c = pd.DataFrame(rows, columns=keys + ["rotation", "lane"]).drop_duplicates()
    return c[~c.duplicated(keys, keep=False)]


def inputs():
    df = f.data()
    supp = pd.concat(
        [
            pd.read_parquet(k, columns=f.key + ["previous_finish_order", "idm"])
            for k in s.p.FILES
        ]
    )
    d = df.merge(supp, on=f.key, validate="1:1").merge(
        cards(),
        on=["race_id", "race_date", "distance", "track_code"],
        how="left",
        validate="m:1",
    )
    d["idm"] = d.idm.astype(float)
    d["card"] = d.rotation.notna()
    # For missing cards, infer only invariant layout fields observed before this year.
    for col, source in [("rotation", "turn"), ("lane", "inout")]:
        for yr in range(2018, 2027):
            before = d[d.year.lt(yr)].groupby("route")[source].agg(["min", "max"])
            ref = before["min"].where(before["min"].eq(before["max"]))
            m = d.year.eq(yr) & d[col].isna()
            d.loc[m, col] = d.loc[m, "route"].map(ref)
    d["event"] = pd.to_datetime(d.race_date)
    raw = pd.read_parquet(f.OUT / "labels.parquet").merge(
        pd.read_parquet(maiden / "margins.parquet"),
        on=["race_date", "horse_id"],
        how="left",
        validate="1:1",
    )
    raw = (
        raw.merge(
            d[f.key + ["draw", "fast_count", "idm"]],
            on=f.key,
            how="left",
            validate="1:1",
        )
        .sort_values(["horse_id", "race_date"])
        .reset_index(drop=True)
    )
    raw["old_date"] = pd.to_datetime(raw.race_date)
    raw["known_at"] = pd.concat(
        [raw.old_date + pd.Timedelta(days=7), raw.old_date.map(sc.t.availability())],
        axis=1,
    ).max(axis=1)
    raw["old_n"] = raw.groupby("race_id").horse_id.transform("size")
    raw["first_gap"] = (
        raw["first"] - raw.groupby("race_id")["first"].transform("min")
    ) / 10
    raw["prev_share"] = (raw.early - 1) / (raw.old_n - 1)
    raw["waslead"] = raw.early.le(3).astype(float).where(raw.early.notna())
    raw["history_front"] = raw.waslead
    for k in ["history_front", "prev_share", "first_gap"]:
        vals = pd.concat(
            [raw.groupby("horse_id")[k].shift(i) for i in range(5)], axis=1
        )
        raw["past_" + k] = vals.mean(axis=1)
        raw["best_" + k] = vals.min(axis=1)
    raw["prior_win"] = raw.finish.eq(1)
    raw["led_top"] = raw.waslead * raw.finish.between(1, 3)
    raw["all_led"] = raw.groupby("race_id").led_top.transform("sum")
    raw["prev_code"] = raw.race_id
    raw["prev_day"] = raw.old_date
    raw["prev_position"] = raw.early
    raw["prev_end"] = raw.final_corner
    raw["prev_meters"] = raw.meters
    raw["prev_surface"] = raw.track
    raw["prev_idm"] = raw.idm
    raw["prev_barrier"] = raw.draw
    raw["prev_turn_code"] = raw.turn
    raw["prev_fast_n"] = raw.fast_count
    raw["previous"] = raw.finish
    cols = "known_at prev_code prev_day prev_position prev_end prev_meters prev_surface prev_idm prev_barrier prev_turn_code prev_fast_n previous old_n first_gap prev_share past_history_front past_prev_share best_prev_share past_first_gap best_first_gap all_led seconds_back".split()
    d["expect"] = d.event - pd.to_timedelta(d.previous_days_ago, unit="D")
    d = d.merge(
        raw[["horse_id"] + cols],
        how="left",
        left_on=["horse_id", "expect"],
        right_on=["horse_id", "prev_day"],
        validate="m:1",
    )
    valid = (
        d.event.ge(d.known_at)
        & d.previous.eq(d.previous_finish_order.astype(float))
        & d.previous.gt(0)
    )
    d.loc[~valid, cols] = np.nan
    d["eligible"] = d.prev_position.ge(4)
    d["barrier_change"] = d.prev_barrier - d.draw
    d["less_fast"] = d.prev_fast_n - d.fast_count
    d["fewer"] = d.old_n - d.field_size
    d["improved"] = d.idm - d.prev_idm
    d["cut"] = d.prev_meters - d.distance
    d["switch"] = d.prev_surface * 10 + d.track_code
    d["bend"] = d.prev_turn_code * 10 + d.rotation
    d["advance"] = d.prev_position - d.prev_end
    g = d.race_id
    speed = d.form_first3f_frac_mean3
    quick = speed.le(1 / 3).astype(int)
    d["other_fast"] = d.fast_count - quick
    d["speed_rank"] = speed.groupby(g).rank(method="average", pct=True)
    d["speed_edge"] = speed - speed.groupby(g).transform("mean")
    d["inside_ratio"] = d.inside / (d.field_size - 1)
    d["outside_ratio"] = d.outside / (d.field_size - 1)
    d["speed_inside"] = speed.fillna(1).groupby(g).cummin().groupby(g).shift()
    d["unknown_rivals"] = speed.isna().groupby(g).transform(
        "sum"
    ) - speed.isna().astype(int)
    d["outer_bend"] = d.draw * d.lane
    d["width"] = d.draw * d.field_size
    d["fast_reduction"] = d.less_fast / d.field_size
    # Previous-year evidence for how often backmarkers move forward on this route from this draw.
    d["sector"] = (d.draw * 3).clip(0, 2).astype(int)
    d["switch_key"] = d.route * 10 + d.sector
    for year in range(2018, 2027):
        old = d[
            d.eligible
            & d.early.notna()
            & d.event.le(pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7))
        ]
        stat = old.groupby("switch_key").front.agg(["sum", "size"])
        hist = (stat["sum"] + 50 * old.front.mean()) / (stat["size"] + 50)
        te = d.year.eq(year)
        d.loc[te, "course_rate"] = d.loc[te, "switch_key"].map(hist)
    return d


basic = "age carried_weight field_size previous_days_ago idm idm_vs_field relative_idm_rank form_first3f_frac_last form_first3f_frac_mean3 form_early_pos_frac_mean3 form_last3f_frac_mean3 form_time_gap_km_mean3 form_finish_gain_frac_mean3 form_surface_starts cls prev_position prev_end previous first_gap prev_share past_history_front past_prev_share best_prev_share past_first_gap best_first_gap all_led seconds_back advance improved".split()
blocks = dict(
    draw="draw frame width prev_barrier barrier_change",
    change="distance track_code prev_meters prev_surface cut switch",
    course="venue rotation lane route bend outer_bend course_rate month",
    rivals="other_fast near inside_ratio outside_ratio speed_inside unknown_rivals fast_reduction fewer speed_rank speed_edge avg_speed best_speed top_gap dispersion",
)
blocks = {k: v.split() for k, v in blocks.items()}


def main():
    for k in ("inputs", "learn", "selection", "evaluated", "report", "verified"):
        check(maiden / (k + ".json"))
    OUT.mkdir(exist_ok=True)
    d = inputs()
    print(d.loc[d.eligible].groupby("year").card.agg(["size", "mean"]), flush=True)
    full = basic + sum(blocks.values(), [])
    tasks = {
        "neutral_switch": basic,
        "p_switch": full,
        **{"without_" + k: [c for c in full if c not in v] for k, v in blocks.items()},
        "p_hold": full,
        "p_back": full,
    }
    d["won"] = d.finish.eq(1).astype(float)
    folds = []
    u = d[d.eligible].copy().reset_index(drop=True)
    assert (u.known_at <= u.event).all() and ((u.event - u.prev_day).dt.days >= 7).all()
    for year in range(2021, 2027):
        old = (
            u.year.ge(2018)
            & u.event.le(pd.Timestamp(year, 1, 1) - pd.Timedelta(days=7))
            & u.early.notna()
        )
        te = u.year.eq(year)
        folds.append(
            dict(
                year=year,
                last=u.loc[old, "race_date"].max(),
                train=int(old.sum()),
                front=int(u.loc[old, "front"].sum()),
                test=int(te.sum()),
            )
        )
        print(folds[-1], flush=True)
        for k, cols in tasks.items():
            conditional = k in ["p_hold", "p_back"]
            tr = old & u.front.eq(int(k == "p_hold")) if conditional else old
            mask = tr | te
            part = u.loc[mask]
            u.loc[te, k] = f.fit(
                part[cols],
                part["won" if conditional else "front"].values,
                tr[mask].to_numpy(),
                te[mask].to_numpy(),
                True,
                rounds=60,
                cat=[x for x in ["route", "venue", "switch", "bend"] if x in cols],
            )
    out = u[u.year.ge(2021)][
        f.key + ["prev_code", "prev_day", "known_at", "card"] + full + list(tasks)
    ].copy()
    assert out[list(tasks)].notna().all().all()
    out.to_parquet(OUT / "forward.parquet", index=False)
    record(
        "fits.json",
        [
            Path(__file__),
            OUT / "forward.parquet",
            maiden / "verified.json",
            maiden / "margins.parquet",
            f.OUT / "labels.parquet",
            s.eh.INDEX,
            Path(f.__file__),
            *s.p.FILES,
        ],
        tasks=tasks,
        folds=folds,
    )


if __name__ == "__main__":
    main()
