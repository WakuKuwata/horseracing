"""Match the stored KYI card to the existing decision and lagged SED facts."""

import hashlib
from pathlib import Path

import pandas as pd
from position_panel import f, raw_data
from racesim_fit import KEY, PREV, check, s
from racesim_fit import OUT as SIM

from scripts.jrdb_archive200 import candidate_sources as sources

OUT = SIM.with_name("odds-rider-20261211-v1")


def save(name, files, **data):
    s.eh.write(
        OUT / (name + ".json"),
        dict(**data, hashes={str(p): s.eh.sha(p) for p in files}),
    )


def digest(b):
    return hashlib.sha256(b).hexdigest()


def card_files(days):
    q = s.eh
    assert (
        q.sha(q.INDEX)
        == q.read(q.INDEX.parent / "qualification.final.json")[
            "adopted_bundle_files_file_sha"
        ]
    )
    for v in q.read(q.INDEX):
        d = v["data_date"]
        if v["kind"] == "KYI" and d in days and d <= "2026-11-08":
            b = Path(v["path"]).read_bytes()
            assert v["bytes_verified"] and digest(b) == v["sha256"]
            yield d, b, None
    for d in sorted(days):
        if d <= "2026-11-08":
            continue
        c = Path("artifacts/jrdb-morning184/runs") / d / "morning/collector"
        files = list(
            sources.morning_members(
                Path.cwd(), {"KYI"}, lambda _: False, collector=c.resolve()
            )
        )
        assert len(files) == 1 and files[0].day.isoformat() == d
        m = files[0]
        when = max(
            pd.Timestamp(m.available_at), pd.Timestamp(m.acquired_at)
        ).tz_convert("Asia/Tokyo")
        yield d, m.raw, when


def parse(files, kind):
    rows = []
    pins = {}
    for day, blob, ref in files:
        if day < "2016":
            continue
        sha = digest(blob)
        if day in pins:
            assert pins[day]["sha"] == sha
            continue
        pins[day] = dict(sha=sha, ref=str(ref))
        yr = int(day[:4])
        ids = {}
        for line in blob.splitlines():
            if kind == "SED" and (
                len(line) < 327
                or line[66:67] not in [b"1", b"2"]
                or line[142:143] in [b"1", b"2"]
                or line[18:26] != day.replace("-", "").encode()
            ):
                continue
            if len(line) < 18 or not line[8:10].isdigit():
                continue
            if line[:8] not in ids:
                ids[line[:8]] = s.eh.race_id_from_key(
                    line[:8].decode("ascii"), file_year=yr
                )
            rid = ids[line[:8]]
            hid = s.eh.horse_id_from_blood_no(line[10:18].decode("ascii"), race_year=yr)
            if rid is None or hid is None:
                continue

            def num(i, n):
                try:
                    return float(line[i - 1 : i + n - 1])
                except ValueError:
                    return None

            common = (rid, day, hid, int(line[8:10]))
            if kind == "SED":
                rows.append(common + (num(323, 5), num(195, 3)))
            else:
                rows.append(
                    common + (num(336, 5), num(520, 4), num(524, 4), num(530, 5))
                )
    cols = (
        ["actual_rider", "delay_code"]
        if kind == "SED"
        else ["rider", "start_idx", "start_delay", "refprev"]
    )
    return pd.DataFrame(rows, columns=KEY + cols), pins


def main():
    OUT.mkdir(exist_ok=True)
    for k in [
        "fit",
        "simulation",
        "selection",
        "score",
        "review",
        "sensitivity",
        "export",
    ]:
        check(SIM / (k + ".json"))
    ref = pd.concat(
        [
            pd.read_parquet(p, columns=KEY + ["jockey_id", "ref_win"])
            for p in f.s.p.FILES
        ],
        ignore_index=True,
    )
    card, pins = parse(card_files(set(ref.race_date)), "KYI")
    z = ref.merge(card, on=KEY, how="left", validate="1:1")
    print("card", len(z), z.isna().sum(), flush=True)
    z["mapped"] = pd.to_numeric(z.jockey_id.str.split(":").str[-1], errors="coerce")
    mism = z.rider.ne(z.mapped)
    print("different code", mism.sum(), z.loc[mism].head(), flush=True)
    z["start_delay"] = z.start_delay.where(z.start_delay.between(0, 100))
    z["rider"] = z.mapped.where(z.mapped.gt(0))
    z["refprev"] = z.refprev.where(z.refprev.gt(0))
    print(z[["start_idx", "start_delay"]].describe(), flush=True)
    fcast = pd.read_parquet(SIM / "forecasts.parquet", columns=KEY + ["decision"])
    stamps = {}
    for d, b in fcast.groupby("race_date"):
        if d > "2026-11-08":
            t = pd.Timestamp(pins[d]["ref"])
            first = pd.Timestamp(d, tz="Asia/Tokyo") + pd.Timedelta(
                minutes=int(b.decision.min())
            )
            assert t <= first
            stamps[d] = dict(known=str(t), first=str(first))
    fact, sedpins = parse(s.eh.members(), "SED")
    raw = raw_data()
    y = raw.merge(fact, on=KEY, validate="1:1")
    assert len(y) == len(raw)
    print(len(y), y[["actual_rider", "delay_code"]].describe(), flush=True)
    assert all(
        q["sha"] == s.eh.read(s.OUT / "receipts.json")["days"][d]["sha"]
        for d, q in sedpins.items()
    )
    z.to_parquet(OUT / "cards.parquet", index=False)
    y.to_parquet(OUT / "history.parquet", index=False)
    save(
        "inputs",
        [
            Path(__file__),
            *f.s.p.FILES,
            OUT / "cards.parquet",
            OUT / "history.parquet",
            SIM / "export.json",
            SIM / "simulation.json",
            PREV / "panel.parquet",
            s.eh.INDEX,
        ],
        card=pins,
        sed=sedpins,
        available=stamps,
    )


if __name__ == "__main__":
    main()
