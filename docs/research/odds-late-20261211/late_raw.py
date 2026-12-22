"""SRB group separations at turn four, kept distinct from the 600 m time deficit."""

import datetime as dt
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from home_raw import OUT as PREV
from home_raw import check, s

OUT = PREV.with_name("odds-late-20261211-v1")


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def members():
    assert (
        s.eh.sha(s.eh.INDEX)
        == s.eh.read(s.eh.INDEX.parent / "qualification.final.json")[
            "adopted_bundle_files_file_sha"
        ]
    )
    for row in s.eh.read(s.eh.INDEX):
        if row["kind"] == "SRB" and "2016" <= row["data_date"] <= "2026-11-08":
            raw = Path(row["path"]).read_bytes()
            assert (
                row["bytes_verified"]
                and hashlib.sha256(raw).hexdigest() == row["sha256"]
            )
            yield row["data_date"], raw, None
    cutoff = dt.datetime.fromisoformat(s.eh.read(s.eh.CUTOFF)["cutoff"])
    daily = {}
    for receipt, items in s.eh.candidate_sources.archive_members(
        Path.cwd(),
        {"SRB"},
        lambda _: False,
        include=lambda v: (
            v["kind"] == "SED"
            and v["variant"] == "daily"
            and "2026-11-08" < v["day"] <= "2026-12-06"
            and dt.datetime.fromisoformat(v["observed_at"]) <= cutoff
        ),
    ):
        for member in items:
            d = member.day.isoformat()
            stamp = pd.Timestamp(
                s.eh.read(
                    Path("artifacts/jrdb-archive200/raw/receipts") / (receipt + ".json")
                )["observed_at"]
            ).tz_convert("Asia/Tokyo")
            if d not in daily or daily[d][1] < stamp:
                daily[d] = (member.raw, stamp)
    for d, (raw, stamp) in daily.items():
        yield d, raw, stamp.tz_localize(None).normalize() + pd.Timedelta(days=1)


def decode(v):
    # No fixed distance for adjacent groups. Use a score, not elapsed seconds.
    groups = re.findall(r"([,=\-]?)(\([*0-9,]+\)|\*?\d+)", v)
    if "".join(a + b for a, b in groups) != v:
        return {}
    result = {}
    score = 0
    for i, (sep, cluster) in enumerate(groups, 1):
        score += {"": 0, ",": 1, "-": 2, "=": 5}[sep]
        rank = len(result) + 1
        for n in re.findall(r"\d+", cluster):
            if int(n) in result or not 1 <= int(n) <= 18:
                return {}
            r = (
                2
                if i == 1
                and "*" in cluster
                and re.search(r"\*(\d+)", cluster).group(1) != n
                else rank
            )
            result[int(n)] = (score, i, r)
    return result


def main():
    check(PREV / "raw.json")
    assert decode("(*1,2)3,4-(5,6)=7")[7] == (8, 5, 7)
    assert not decode("1,2,1")
    assert decode("(3,*1)2")[3] == (0, 1, 2)
    pins = {}
    rows = []
    for d, raw, avail in members():
        assert d not in pins
        pins[d] = [hashlib.sha256(raw).hexdigest(), str(avail)]
        for b in raw.splitlines():
            rid = s.eh.race_id_from_key(b[:8].decode("ascii"), file_year=int(d[:4]))
            if not rid:
                continue
            for n, values in decode(b[254:318].strip().decode("ascii")).items():
                rows.append((rid, d, n, *values, avail))
    key = ["race_id", "race_date", "horse_number"]
    pos = pd.DataFrame(rows, columns=key + ["space", "pack", "place4", "ready"])
    h = pd.read_parquet(PREV / "history.parquet")
    h = h.merge(pos, on=key, how="left", validate="1:1")
    h["known"] = h[["known", "ready"]].max(axis=1)
    good = h.s4.eq(h.place4)
    h.loc[~good, ["space", "pack"]] = np.nan
    h["split"] = h.clock - h.endtime
    h["deficit"] = (h.split - h.split.groupby(h.race_id).transform("min")).round(1)
    print(
        "days",
        len(pins),
        max(pins),
        "runs",
        len(h),
        "match",
        good.sum(),
        "miss",
        h.place4.isna().sum(),
        "mismatch",
        ((~good) & h.s4.notna() & h.place4.notna()).sum(),
    )
    print(
        h[h.race_date > "2026-11-08"].groupby("race_date").space.agg(["count", "size"])
    )
    print(
        h.loc[h.s4.notna() & h.place4.notna() & ~good, ["s4", "place4"]]
        .value_counts()
        .head()
    )
    assert good.mean() > 0.95
    h.to_parquet(OUT / "history.parquet", index=False)
    save(
        "raw",
        [
            Path(__file__),
            PREV / "raw.json",
            s.eh.INDEX,
            s.eh.CUTOFF,
            OUT / "history.parquet",
        ],
        pins=pins,
    )


if __name__ == "__main__":
    main()
