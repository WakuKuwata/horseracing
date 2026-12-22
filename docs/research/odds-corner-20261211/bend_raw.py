"""Reconstruct all four position slots from the pinned historical JRDB files."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from one_history import KEY, RIDER, check, s
from one_history import OUT as PREV

OUT = PREV.with_name("odds-corner-20261211-v1")


def save(k, paths, **kw):
    s.eh.write(
        OUT / (k + ".json"), dict(**kw, hashes={str(p): s.eh.sha(p) for p in paths})
    )


def main():
    OUT.mkdir(exist_ok=True)
    check(RIDER / "inputs.json")
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    seen = set()
    rows = []
    for day, raw, _ in s.eh.members():
        if day < "2016" or day in seen:
            continue
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        seen.add(day)
        for b in raw.splitlines():
            if (
                len(b) < 316
                or b[66:67] not in [b"1", b"2"]
                or b[142:143] in (b"1", b"2")
                or b[18:26] != day.replace("-", "").encode()
            ):
                continue
            rid = s.eh.race_id_from_key(b[:8].decode("ascii"), file_year=int(day[:4]))
            hid = s.eh.horse_id_from_blood_no(
                b[10:18].decode("ascii"), race_year=int(day[:4])
            )
            if rid is None or hid is None:
                continue

            def rank(i):
                num = b[i : i + 2].strip()
                return int(num) if num.isdigit() and 1 <= int(num) <= 18 else np.nan

            rows.append(
                (
                    rid,
                    day,
                    hid,
                    rank(8),
                    *(rank(i) for i in (308, 310, 312, 314)),
                    b[26:62].decode("cp932", errors="replace").strip(),
                )
            )
    cols = ["s1", "s2", "s3", "s4"]
    slot = pd.DataFrame(rows, columns=KEY + cols + ["name"])
    h = pd.read_parquet(RIDER / "history.parquet")
    t = h.merge(slot, on=KEY, validate="1:1")
    assert len(t) == len(h) == len(slot)
    assert np.allclose(t[cols].bfill(axis=1).s1, t.early, equal_nan=True)
    assert np.allclose(t[cols].ffill(axis=1).s4, t.final_corner, equal_nan=True)
    t["pattern"] = t[cols].notna().astype(int).to_numpy() @ np.array([1000, 100, 10, 1])
    print(t.groupby("pattern").size())
    print(
        t[t.race_id.str[4:6].eq("04") & t.meters.eq(1000) & t.track.eq(1)]
        .groupby(["turn", "pattern"])
        .size()
    )
    t.to_parquet(OUT / "raw.parquet", index=False)
    save(
        "raw",
        [
            Path(__file__),
            RIDER / "inputs.json",
            s.OUT / "receipts.json",
            OUT / "raw.parquet",
        ],
    )


if __name__ == "__main__":
    main()
