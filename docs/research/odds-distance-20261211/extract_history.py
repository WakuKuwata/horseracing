"""Decode official JRDB SED rows. Keep same-race facts separate from lagged history."""

import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import prepare_trust as p
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key

from scripts.jrdb_archive200 import candidate_sources

OUT = p.OUT.with_name("odds-distance-20261211-v1")
sha = p.h.c.a.sha
read = p.h.s.prev.read
write = p.h.s.prev.write
INDEX = Path("artifacts/source-exclusive180/dataset-base/adopted-bundle-files.v2.json")
CUTOFF = p.ROOT / "single-win-expansion100-round2-20261211-v1/report.json"


def members():
    assert (
        sha(INDEX)
        == read(INDEX.parent / "qualification.final.json")[
            "adopted_bundle_files_file_sha"
        ]
    )
    for row in read(INDEX):
        if (
            row["kind"] != "SED"
            or row["data_date"] < "2012"
            or row["data_date"] > "2026-11-08"
        ):
            continue
        path = Path(row["path"])
        assert row["bytes_verified"] and sha(path) == row["sha256"]
        yield row["data_date"], path.read_bytes(), row["sha256"]
    cutoff = dt.datetime.fromisoformat(read(CUTOFF)["cutoff"])
    daily = {}
    for receipt, items in candidate_sources.archive_members(
        Path.cwd(),
        {"SED"},
        lambda _: False,
        include=lambda x: (
            x["kind"] == "SED"
            and x["variant"] == "daily"
            and "2026-11-08" < x["day"] <= "2026-12-06"
            and dt.datetime.fromisoformat(x["observed_at"]) <= cutoff
        ),
    ):
        for item in items:
            day = item.day.isoformat()
            stamp = read(
                Path("artifacts/jrdb-archive200/raw/receipts") / (receipt + ".json")
            )["observed_at"]
            # For histories only date, horse ID, surface and distance may cross revisions.
            if day in daily:
                assert [l[:26] + l[62:67] for l in daily[day][1].splitlines()] == [
                    l[:26] + l[62:67] for l in item.raw.splitlines()
                ]
            if day not in daily or stamp > daily[day][0]:
                daily[day] = (stamp, item.raw, receipt)
    for day, (_, raw, receipt) in daily.items():
        yield day, raw, receipt


def decode():
    pins = {}
    rows = []
    for day, raw, ref in members():
        digest = hashlib.sha256(raw).hexdigest()
        if day in pins:
            assert pins[day]["sha"] == digest
            continue
        pins[day] = dict(sha=digest, ref=ref)
        year = int(day[:4])
        races = {}
        for b in raw.splitlines():
            if (
                len(b) < 316
                or b[66:67] not in [b"1", b"2"]
                or b[142:143] in (b"1", b"2")
            ):
                continue
            if b[18:26] != day.replace("-", "").encode():
                continue
            if b[:8] not in races:
                races[b[:8]] = race_id_from_key(b[:8].decode("ascii"), file_year=year)
            rid = races[b[:8]]
            hid = horse_id_from_blood_no(b[10:18].decode("ascii"), race_year=year)
            if rid is None or hid is None:
                continue

            def number(start, size):
                value = b[start : start + size].strip()
                return int(value) if value.isdigit() else None

            pos = [number(i, 2) for i in (308, 310, 312, 314)]
            pos = [i for i in pos if i and i <= 18]
            rows.append(
                (
                    rid,
                    day,
                    hid,
                    number(8, 2),
                    number(62, 4),
                    number(66, 1),
                    number(67, 1),
                    number(68, 1),
                    number(69, 2),
                    number(140, 2),
                    number(258, 3),
                    number(261, 3),
                    pos[0] if pos else None,
                    pos[-1] if pos else None,
                )
            )
    frame = pd.DataFrame(
        rows,
        columns=p.KEY
        + [
            "meters",
            "track",
            "turn",
            "inout",
            "going_code",
            "finish",
            "first",
            "last",
            "early",
            "final_corner",
        ],
    )
    assert not frame.duplicated(["horse_id", "race_date"]).any()
    return frame, pins


def main():
    frame, pins = decode()
    raw = pd.read_parquet(p.h.s.prev.SRC, columns=p.KEY + ["win", "refund"])
    today = raw.merge(frame, on=p.KEY, how="left", validate="1:1")
    print(
        len(frame),
        len(pins),
        today.meters.isna().sum(),
        today.refund.sum(),
        (today.win != today.finish.eq(1)).sum(),
    )
    print(today.groupby("track").going_code.value_counts(dropna=False))
    assert (
        today.loc[today.meters.notna(), "win"].equals(
            today.loc[today.meters.notna(), "finish"].eq(1)
        )
        or (today.win == today.finish.eq(1)).all()
    )
    hist = frame[["horse_id", "race_date", "meters", "track"]].copy()
    hist["effective"] = pd.to_datetime(hist.race_date) + pd.Timedelta(days=7)
    hist = hist.rename(
        columns={"race_date": "prev_date", "meters": "prev_m", "track": "prev_track"}
    )
    before = raw[p.KEY].copy()
    before["effective"] = pd.to_datetime(before.race_date)
    before["ix"] = np.arange(len(before))
    hist["horse_id"] = hist.horse_id.astype("string")
    before["horse_id"] = before.horse_id.astype("string")
    prior = pd.merge_asof(
        before.sort_values("effective"),
        hist.sort_values("effective"),
        by="horse_id",
        on="effective",
        direction="backward",
    ).sort_values("ix")
    assert (prior.prev_date.isna() | (prior.prev_date < prior.race_date)).all()
    OUT.mkdir(exist_ok=False)
    prior[p.KEY + ["prev_date", "prev_m", "prev_track"]].to_parquet(
        OUT / "history.parquet", index=False
    )
    today.drop(columns=["win", "refund"]).to_parquet(
        OUT / "postrace.parquet", index=False
    )
    write(
        OUT / "receipts.json",
        dict(
            days=pins,
            hashes={
                str(f): sha(f)
                for f in [
                    INDEX,
                    Path(__file__),
                    p.h.s.prev.SRC,
                    OUT / "history.parquet",
                    OUT / "postrace.parquet",
                ]
            },
        ),
    )


if __name__ == "__main__":
    main()
