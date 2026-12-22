"""Read only retrospective SED timing and going and audit SRB lap coverage."""

from datetime import date
import json
import pandas as pd

from scripts.jrdb_archive200 import stable_obstacle_clock_study as clock
from horseracing_scrape.jrdb.layout import srb
from . import hurdle_opposition_inputs as prior

c, n = prior.c, prior.n
OUT = prior.OUT.with_name("rolling-hurdle-clock-v1")
src = clock.src
FIELDS = {f.name: f for f in src.LAYOUT.fields}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = c.sealed(c.read(clock.ref.DATA / "manifest.json"), "manifest_sha")
    refs = json.loads(
        clock.v1._manifest_file(
            clock.ref.DATA, dataset, "formal-sed-sources.json"
        ).read_bytes()
    )
    inventory, proof = src.long_dataset._inventory(
        src.ROOT, src.ARCHIVE_START, src.ARCHIVE_END
    )
    lap = {}
    for ref in json.loads((src.ROOT / proof["path"]).read_bytes()):
        if (
            ref["kind"] == "SRB"
            and ref["source"] == "jrdb"
            and ref["bytes_verified"]
            and ref["variant"] == "archive"
        ):
            assert ref["data_date"] not in lap
            lap[ref["data_date"]] = ref
    records = []
    history = pd.read_parquet(
        clock.v1._manifest_file(clock.ref.DATA, dataset, "history.parquet"),
        columns=n.K,
        filters=[("track_code", "=", 3)],
    )
    days = set(history.race_date)
    for item in refs:
        stamp = item["day"]
        if stamp not in days:
            continue
        day = date.fromisoformat(stamp)
        (spec,) = [r for r in inventory[day]["SED"] if r["sha256"] == item["sha256"]]
        member = src.long_dataset._member(src.ROOT, spec, day)
        data, rejects, _ = src.split_records(member.raw, src.LAYOUT.data_length)
        assert not rejects
        laps = {}
        if stamp in lap:
            raw = src.long_dataset._member(src.ROOT, lap[stamp], day)
            cells, bad, _ = src.split_records(raw.raw, srb.LAYOUT.record_length - 2)
            assert not bad
            laps = {row[:8]: row[8:62] for _, _, row in cells}
        for line, _, row in data:
            if row[66:67] != b"3":
                continue
            assert row[18:26] == day.strftime("%Y%m%d").encode()
            rid = src.race_id_from_key(row[:8].decode(), file_year=day.year)
            horse = src.horse_id_from_blood_no(row[10:18].decode(), race_year=day.year)
            raw_lap = laps.get(row[:8], b"")
            records.append(
                [
                    stamp,
                    rid,
                    horse,
                    int(row[8:10]),
                    *[
                        row[FIELDS[k].slice].strip().decode("cp932")
                        for k in (
                            "going_code",
                            "first_3f",
                            "last_3f",
                            "race_pace_flow",
                            "course",
                            "turn_code",
                            "inout_code",
                        )
                    ],
                    raw_lap.decode("ascii"),
                ]
            )
    frame = pd.DataFrame(
        records,
        columns=n.K
        + ["going", "first", "last", "flow", "course_tag", "turn", "inout", "laps"],
    )
    frame = history.merge(frame, on=n.K, how="left", validate="one_to_one")
    assert frame.going.notna().all()
    for col in frame.columns[4:]:
        print(col, frame[col].value_counts().head(10).to_dict(), flush=True)
    path = OUT / "sectionals.parquet"
    frame.to_parquet(path, index=False)
    c.write(
        OUT / "source.json",
        c.seal(
            dict(
                dataset=dataset["manifest_sha"],
                inventory=proof,
                code=c.file_sha(__file__),
                file=c.file_sha(path),
            ),
            "source_sha",
        ),
    )


if __name__ == "__main__":
    run()
