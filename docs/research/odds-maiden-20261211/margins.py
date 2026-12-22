"""Read only the SED bytes pinned by the pace/finish studies."""

import hashlib
from pathlib import Path

import pandas as pd
import screen_finish as sc

s, f = sc.s, sc.t.f
OUT = sc.OUT.with_name("odds-maiden-20261211-v2")


def check(path):
    d = s.eh.read(path)
    for name, expected in d.get("hashes", d).items():
        assert s.eh.sha(Path(name)) == expected, name


def save(path, files, **extra):
    s.eh.write(OUT / path, dict(**extra, hashes={str(k): s.eh.sha(k) for k in files}))


def main():
    OUT.mkdir(exist_ok=True)
    for k in ["report", "delivery", "checked", "manifest", "selection", "fits"]:
        check(sc.OUT / (k + ".json"))
    pins = s.eh.read(s.OUT / "receipts.json")["days"]
    rows = []
    for day, raw, _ in s.eh.members():
        if day < "2016":
            continue
        assert hashlib.sha256(raw).hexdigest() == pins[day]["sha"]
        clocks = []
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
                clocks.append((b[:8], horse, clock, int(b[140:142])))
        wins = {r: c for r, h, c, finish in clocks if finish == 1}
        rows.extend(
            (day, h, (c - wins[r]) / 10) for r, h, c, finish in clocks if r in wins
        )
    a = pd.DataFrame(rows, columns=["race_date", "horse_id", "seconds_back"])
    assert not a.duplicated(["race_date", "horse_id"]).any()
    print(a.seconds_back.describe())
    a.to_parquet(OUT / "margins.parquet", index=False)
    save(
        "inputs.json",
        [
            Path(__file__),
            OUT / "margins.parquet",
            sc.OUT / "report.json",
            s.OUT / "receipts.json",
            f.OUT / "labels.parquet",
            *s.p.FILES,
        ],
    )


if __name__ == "__main__":
    main()
