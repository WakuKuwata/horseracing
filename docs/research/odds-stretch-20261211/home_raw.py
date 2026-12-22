"""Separate post-race ability labels from the BAC and pre-race surface estimates."""

import hashlib
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from bend_raw import KEY, check, s
from bend_raw import OUT as BEND
from forward_fit import cards
from margins import OUT as MAID

from scripts.jrdb_archive200 import candidate_sources

OUT = BEND.with_name("odds-stretch-20261211-v1")
KAB = Path("artifacts/jrdb-untested220/raw/KAB.parquet")
ARCH = Path("artifacts/jrdb-archive200")
DB = Path("artifacts/jrdb-candidates/inputs.sqlite3")
LENGTHS = [
    (266.1, 266.1, 264.3),
    (262.1, 262.1, 260.3),
    (292.0, 292.0, 295.7),
    (358.7, 658.7, 353.9),
    (525.9, 525.9, 501.6),
    (310.0, 310.0, 308.0),
    (412.5, 412.5, 410.7),
    (328.4, 403.7, 329.1),
    (356.5, 473.6, 352.7),
    (293.0, 293.0, 291.3),
]


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def geometry(venue, track, lane):
    v = venue.to_numpy(int) - 1
    data = np.array(LENGTHS)
    length = data[v, np.where(track == 2, 2, np.where(lane == 2, 1, 0))]
    length[track.eq(1) & venue.isin([4, 8, 9]) & ~lane.isin([1, 2])] = np.nan
    return length, venue.isin([5, 6, 7, 9]).astype(int)


def forecast(q, db):
    pins = {}
    day = q.race_date
    kab = pd.read_parquet(KAB)
    kab = kab[
        kab.data_kubun.eq("4") & (kab.member_time < pd.to_datetime(kab.date))
    ].copy()
    kab["date"] = pd.to_datetime(kab.date).dt.strftime("%Y-%m-%d")
    kab["venue"] = kab.kaisai_key.str[:2].astype(int)
    daily = []
    with sqlite3.connect(f"file:{ARCH}/catalog.sqlite3?mode=ro", uri=True) as cat:
        for d, sha in cat.execute(
            "select day,receipt_sha from targets where kind='KAB' and variant='daily' and outcome='CAPTURED' and url like '%.zip' and day between '2026-11-21' and '2026-12-06'"
        ):
            receipt = json.loads((ARCH / "raw/receipts" / (sha + ".json")).read_text())
            path = Path(receipt["raw_path"])
            assert s.eh.sha(path) == receipt["raw_sha256"]
            if (
                pd.Timestamp(receipt["observed_at"]).tz_convert("Asia/Tokyo").hour >= 9
                and str(
                    pd.Timestamp(receipt["observed_at"]).tz_convert("Asia/Tokyo").date()
                )
                == d
            ):
                continue
            if pd.Timestamp(receipt["observed_at"]) >= pd.Timestamp(
                d, tz="Asia/Tokyo"
            ) + pd.Timedelta(hours=9):
                continue
            with zipfile.ZipFile(path) as z:
                for line in z.read(z.namelist()[0]).splitlines():
                    if line[48:49] == b"4" and line[6:14].decode() == d.replace(
                        "-", ""
                    ):
                        daily.append(
                            dict(
                                date=d,
                                venue=int(line[:2]),
                                turf_state=line[22:24].decode(),
                                dirt_state=line[40:42].decode(),
                            )
                        )
            pins["KAB" + d] = receipt["raw_sha256"]
    kab = pd.concat([kab, pd.DataFrame(daily)], ignore_index=True)
    assert not kab.duplicated(["date", "venue"]).any()
    k = kab.set_index(["date", "venue"]).reindex(
        pd.MultiIndex.from_arrays([day, q.venue])
    )
    raw = np.where(q.track_code.eq(1), k.turf_state, k.dirt_state)
    q["state"] = pd.to_numeric(pd.Series(raw), errors="coerce")
    q["state_src"] = np.where(q.state.notna(), "KAB", "不明")
    c = cards()
    extra = []
    dec = pd.read_parquet(
        BEND / "decision.parquet",
        columns=["race_id", "decision", "source", "race_date"],
    ).drop_duplicates("race_id")
    dec = dec[dec.source.eq("JRA")]
    times = {
        r.race_id: pd.Timestamp(r.race_date, tz="Asia/Tokyo")
        + pd.Timedelta(minutes=r.decision)
        for r in dec.itertuples()
    }
    for d in sorted(set(dec.race_date)):
        root = Path("artifacts/jrdb-morning184/runs") / d / "morning/collector"
        for f in candidate_sources.morning_members(
            Path.cwd(), {"BAC"}, lambda _: False, collector=root.resolve()
        ):
            stamp = max(pd.Timestamp(f.available_at), pd.Timestamp(f.acquired_at))
            pins["BAC" + d] = hashlib.sha256(f.raw).hexdigest()
            for line in f.raw.splitlines():
                if len(line) < 27 or not line[20:27].isdigit():
                    continue
                rid = s.eh.race_id_from_key(line[:8].decode(), file_year=2026)
                if rid in times and stamp < times[rid]:
                    extra.append(
                        dict(
                            race_id=rid,
                            race_date=d,
                            track_code=int(line[24:25]),
                            distance=int(line[20:24]),
                            lane=int(line[26:27]),
                        )
                    )
    c = pd.concat([c, pd.DataFrame(extra)], ignore_index=True)
    q = q.merge(
        c[["race_id", "race_date", "track_code", "distance", "lane"]],
        on=["race_id", "race_date", "track_code", "distance"],
        how="left",
        validate="m:1",
    )
    # Use only same-race intraday going if actually received before the comparison time.
    prior = {}
    for day, sha, member, avail, acq in db.execute(
        "select day,raw_sha,member_sha,available_at,acquired_at from sources where kind='TYB' and variant='intraday' and day between '2026-11-21' and '2026-12-06'"
    ):
        stamp = max(pd.Timestamp(avail), pd.Timestamp(acq))
        path = ARCH / "raw/blobs/sha256" / sha
        if not path.exists() or not zipfile.is_zipfile(path):
            continue
        assert s.eh.sha(path) == sha
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                content = z.read(name)
                if hashlib.sha256(content).hexdigest() != member:
                    continue
                for line in content.splitlines():
                    if len(line) < 71 or not line[69:71].isdigit():
                        continue
                    rid = s.eh.race_id_from_key(line[:8].decode(), file_year=2026)
                    if (
                        rid in times
                        and stamp < times[rid]
                        and int(line[69:71]) // 10 in range(1, 5)
                    ):
                        if rid not in prior or prior[rid][0] < stamp:
                            prior[rid] = (stamp, int(line[69:71]) // 10, sha)
    for rid, (stamp, cond, sha) in prior.items():
        q.loc[q.race_id.eq(rid), ["state", "state_src"]] = [cond, "TYB"]
        pins["TYB" + rid] = [str(stamp), sha]
    q["straight"], q["hill"] = geometry(q.venue, q.track_code, q.lane)
    q["wet"] = q.state.gt(1).astype(float).where(q.state.notna())
    print(
        "conditions",
        q[q.evaluate].groupby("state_src").race_id.nunique(),
        q[q.evaluate].straight.isna().sum(),
        flush=True,
    )
    return q, pins


def facts(db):
    h = pd.read_parquet(BEND / "raw.parquet")
    h = h.merge(
        pd.read_parquet(MAID / "margins.parquet"),
        on=["race_date", "horse_id"],
        how="left",
        validate="1:1",
    )
    comments = pd.read_sql_query(
        "select day as race_date,race_id,horse_id,horse_number,race_comment,member_sha from rows_SKB where day between '2016-01-01' and '2026-12-06'",
        db,
    )
    h = h.merge(comments, on=KEY, how="left", validate="1:1")
    h["text_rally"] = (
        h.race_comment.str.contains("差し?返[すし]", na=False)
        .astype(float)
        .where(h.race_comment.notna())
    )
    h["text_hold"] = (
        h.race_comment.str.contains("粘っ|粘り|粘る", na=False)
        .astype(float)
        .where(h.race_comment.notna())
    )
    h["text_kick"] = (
        h.race_comment.str.contains("加速|伸びる|伸びた|伸びて|伸び脚", na=False)
        .astype(float)
        .where(h.race_comment.notna())
    )
    print("comments", h.text_rally.count(), h.text_rally.sum(), flush=True)
    h = h.drop(columns=["race_comment"])
    h["straight"], h["hill"] = geometry(
        h.race_id.str[4:6].astype(int), h.track, h.inout
    )
    h["actual_wet"] = h.going_code.ge(20).astype(float).where(h.going_code.notna())
    # The 600-m acceleration proxy compares the average of all preceding sections with the last 600 m.
    times = []
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    seen = set()
    for day, raw, _ in s.eh.members():
        if day < "2016" or day in seen:
            continue
        seen.add(day)
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        for b in raw.splitlines():
            if (
                len(b) < 316
                or b[66:67] not in [b"1", b"2"]
                or b[142:143] in (b"1", b"2")
                or b[18:26] != day.replace("-", "").encode()
                or not b[143:147].isdigit()
            ):
                continue
            hid = s.eh.horse_id_from_blood_no(b[10:18].decode(), race_year=int(day[:4]))
            if hid and int(b[143:147]) > 0:
                times.append((day, hid, (int(b[143:144]) * 600 + int(b[144:147])) / 10))
    h = h.merge(
        pd.DataFrame(times, columns=["race_date", "horse_id", "clock"]),
        on=["race_date", "horse_id"],
        how="left",
        validate="1:1",
    )
    h = h[h.turn.ne(3)].reset_index(drop=True)
    g = h.race_id
    h["endtime"] = h["last"].where(h["last"].between(250, 600)) / 10
    h["acc"] = (h.clock - h.endtime) * 600 / (h.meters - 600) - h.endtime
    h["acc"] = h.acc.where(h.acc.abs().le(15))
    h["surge"] = h.acc - h.acc.groupby(g).transform("median")
    h["late_rank"] = h.endtime.groupby(g).rank(method="min")
    h["late_edge"] = h.endtime.groupby(g).transform("median") - h.endtime
    h["kick"] = h.surge.ge(0.3).astype(float).where(h.surge.notna())
    h["blade"] = h.late_rank.le(3).astype(float).where(h.endtime.notna())
    h["front"] = h.s4.le(3).astype(float).where(h.s4.notna())
    h["into"] = h.s4 - h.finish.where(h.finish.gt(0))
    h["threat"] = h.s4.gt(3) & h.blade.eq(1)
    h["press"] = h.threat.groupby(g).transform("max").astype(float).where(h.front.eq(1))
    h["defend"] = h.placed.where(h.press.eq(1))
    h["repel"] = h.won.where(h.press.eq(1))
    h["sustain"] = h.placed.where(h.front.eq(1))
    h["attack"] = h.kick.where(h.front.eq(1))
    h["recover"] = (
        h.finish.between(1, 3)
        .mul(h.finish.lt(h.s4))
        .astype(float)
        .where(h.s3.lt(h.s4) & h.s4.notna())
    )
    h["reverse"] = h.won.where(h.s3.lt(h.s4) & h.front.eq(1))
    h["regain"] = (
        h.s3.lt(h.s4)
        .mul(h.finish.lt(h.s4) & h.finish.gt(0))
        .astype(float)
        .where(h.s3.notna() & h.front.eq(1))
    )
    h["gainwin"] = h.won.where(h.front.eq(1) & h.kick.eq(1))
    h["finishwin"] = h.won.where(h.front.eq(1))
    h["fromback"] = h.won.where(h.front.eq(0))
    h["chaser"] = h.threat.astype(float).where(h.front.notna() & h.blade.notna())
    return h


def main():
    OUT.mkdir(exist_ok=True)
    for path in [BEND / "raw.json", BEND / "panel.json", MAID / "inputs.json"]:
        check(path)
    with sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True) as db:
        q, pins = forecast(pd.read_parquet(BEND / "panel.parquet"), db)
        h = facts(db)
    for name, v in [("source", q), ("history", h)]:
        v.to_parquet(OUT / (name + ".parquet"), index=False)
    save(
        "raw",
        [
            Path(__file__),
            BEND / "panel.json",
            MAID / "inputs.json",
            s.eh.INDEX,
            KAB,
            OUT / "source.parquet",
            OUT / "history.parquet",
        ],
        pins=pins,
    )


if __name__ == "__main__":
    main()
