"""Archive JRDB pre-race proxies for offline gap diagnostics only."""

from datetime import date
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from horseracing_scrape.jrdb.decode import split_records
from horseracing_scrape.jrdb.ids import horse_id_from_blood_no, race_id_from_key
from horseracing_scrape.jrdb.layout import kyi
from scripts.jrdb_archive200 import long_dataset as source
from scripts.jrdb_archive200.odds_ablation import _log_share
from scripts.jrdb_archive200.candidate_layout import FIELDS
from scripts.jrdb_archive200.no_current_odds_search import DATABASE
from scripts.jrdb_morning184 import common as c

ROOT = Path(__file__).resolve().parents[2]
AR = ROOT / "artifacts/jrdb-morning-dataset"
OUT = AR / "gap-research-v1"
BASE = AR / "market-progress-v1/adopted.parquet"
FLAT = AR / "stable-refinement300-20261130-v1/features.parquet"
JUMP = AR / "stable-obstacle-dataset-20261202-v1/features.parquet"
LONG = AR / "long-2007-20261108-v1"
K = ["race_date", "race_id", "horse_id", "horse_number"]
KY = {
    "preparation": "chokyo_index kyusha_index chokyo_arrow kyusha_hyoka rest_reason_code nyukyu_nth nyukyu_days_before kyusha_rank hoboku_rank",
    "aptitude": "distance_aptitude distance_aptitude_2 omo_aptitude turf_aptitude_code dirt_aptitude_code hoof_code blinker transport_kubun",
    "start": "start_index deokure_rate",
    "connections": "jockey_win_rate jockey_show_rate jockey_rentai_rate apprentice_code",
    "career": "earned_prize_man shutoku_prize_man joken_class rotation",
}
PREFIX = {
    "past_odds": ("past_",),
    "reference_odds": ("ref_", "reference_"),
    "form": (
        "form_",
        "last5_",
        "course_surface_",
        "band_surface_",
        "late_speed_vs_field",
        "finish_gain_vs_field",
    ),
    "pace": ("early_", "late_advantage_", "surface_late"),
    "preparation": ("workout_",),
    "rest": ("rest_", "distance_clock"),
    "relative": ("relative_", "idm_vs_field"),
    "connections": ("jockey_venue_surface_", "trainer_age_surface_"),
    "pedigree": ("sire_surface_", "damsire_surface_"),
}


def extra(days):
    refs, proof = source._inventory(
        ROOT, date.fromisoformat(min(days)), date.fromisoformat(max(days))
    )
    fields = {
        f.name: slice(f.start - 1, f.start - 1 + f.length) for f in kyi.LAYOUT.fields
    }
    names = " ".join(KY.values()).split()
    offsets = [fields[n] for n in names]
    rows = []
    for stamp in sorted(days):
        day = date.fromisoformat(stamp)
        (ref,) = refs[day]["KYI"]
        assert ref["variant"] == "archive"
        lines, bad, _ = split_records(
            source._member(ROOT, ref, day).raw, kyi.LAYOUT.data_length
        )
        assert not bad
        for _, _, raw in lines:
            race = race_id_from_key(raw[:8].decode(), file_year=day.year)
            if race is None:
                continue
            horse = horse_id_from_blood_no(raw[10:18].decode(), race_year=day.year)
            rows.append(
                (
                    stamp,
                    race,
                    horse,
                    int(raw[8:10]),
                    *[
                        raw[s].strip().decode("ascii", errors="replace")
                        for s in offsets
                    ],
                )
            )
    return pd.DataFrame(rows, columns=K + names), proof


def workouts(days):
    # Same single-version policy as no_current_odds_search._workouts.
    keys = ["race_date", "race_id", "horse_number"]
    rows = []
    with sqlite3.connect((ROOT / DATABASE).as_uri() + "?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        src = pd.read_sql_query(
            """
        SELECT v.kind,v.day,MIN(v.member_sha) AS sha FROM versions v
        WHERE v.kind IN ('CHA','CYB') AND v.day BETWEEN ? AND ? AND v.rejected=0
        AND EXISTS (SELECT 1 FROM sources s WHERE s.kind=v.kind AND s.day=v.day AND s.member_sha=v.member_sha)
        GROUP BY v.kind,v.day HAVING COUNT(*)=1 ORDER BY v.kind,v.day
        """,
            db,
            params=[min(days), max(days)],
        )
        src = src[src.day.isin(days)]
        db.execute(
            "CREATE TEMP TABLE chosen (kind TEXT, day TEXT, sha TEXT, PRIMARY KEY(kind,day)) WITHOUT ROWID"
        )
        db.executemany(
            "INSERT INTO chosen VALUES (?,?,?)", src.itertuples(index=False, name=None)
        )
        for kind in ("CHA", "CYB"):
            fields = [f.name for f in FIELDS[kind] if f.name != "weekday"]
            cols = ", ".join(f"r.{n} AS {kind.lower()}_{n}" for n in fields)
            rows.append(
                pd.read_sql_query(
                    f"""SELECT r.day AS race_date,r.race_id,r.horse_number,{cols}
                FROM chosen c CROSS JOIN rows_{kind} r ON c.kind='{kind}' AND c.day=r.day AND c.sha=r.member_sha""",
                    db,
                )
            )
    a, b = rows
    delta = (
        pd.to_datetime(a.race_date) - pd.to_datetime(a.pop("cha_workout_date"))
    ).dt.days
    a = a.assign(cha_workout_days_ago=delta).loc[delta.gt(0)]
    return a.merge(b, on=keys, how="outer", validate="1:1"), src.to_dict("records")


def main():
    assert c.sealed(c.read(BASE.with_name("report.json")), "report_sha")[
        "predictions"
    ] == c.file_sha(BASE)
    base = pd.read_parquet(BASE, columns=K)
    assert len(base) == 126422 and not base.duplicated().any()
    days = set(base.race_date)
    print("KYI", flush=True)
    ky, proof = extra(days)
    print("CHA CYB", flush=True)
    workout, versions = workouts(days)
    frame = base.merge(ky, on=K, how="left", validate="1:1", indicator=True)
    assert frame.pop("_merge").eq("both").all()
    frame = frame.merge(
        workout, on=["race_date", "race_id", "horse_number"], how="left", validate="1:1"
    )
    groups = {k: v.split() for k, v in KY.items()}
    for prefix in ("cha_", "cyb_"):
        groups[prefix[:-1]] = [n for n in workout if n.startswith(prefix)]
    print("history", flush=True)
    paths = [LONG / f"year={year}/features.parquet" for year in range(2017, 2027)]
    cards = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    cards = cards.drop(columns="entry_status")
    frame = frame.merge(cards, on=K, how="left", validate="1:1", indicator=True)
    assert frame.pop("_merge").eq("both").all()
    frame["class_level"] = frame.joken_code.map(
        {"A3": 0, "05": 1, "10": 2, "16": 3, "OP": 4}
    )
    groups["card"] = (
        "age distance venue_code sex_code frame field_size carried_weight class_level".split()
    )
    groups["pedigree"] = ["sire_line", "damsire_line"]
    groups["ability"] = ["idm"]
    groups["history"] = [
        "previous_finish_order",
        "previous_days_ago",
        "previous_top3_rate_last3_observed",
    ]
    labels = [p.with_name("labels.parquet") for p in paths]
    results = pd.concat(
        [pd.read_parquet(p, columns=K + ["result_status"]) for p in labels],
        ignore_index=True,
    )
    runs = cards.merge(results, on=K, validate="1:1")
    runs = runs.loc[
        runs.result_status.isin(["finished", "stopped", "disqualified"])
    ].copy()
    runs["stamp"] = pd.to_datetime(runs.race_date)
    runs = runs.sort_values("stamp")
    runs["career_starts"] = runs.groupby("horse_id").cumcount() + 1
    cols = (
        "jockey_id trainer_id track_code venue_code distance carried_weight idm".split()
    )
    runs["horse_id"] = runs.horse_id.astype(frame.horse_id.dtype)
    frame["cutoff"] = pd.to_datetime(frame.race_date) - pd.Timedelta(days=7)
    prior = (
        pd.merge_asof(
            frame[["horse_id", "cutoff"]]
            .assign(row=np.arange(len(frame)))
            .sort_values("cutoff"),
            runs[["horse_id", "stamp", "career_starts", *cols]],
            by="horse_id",
            left_on="cutoff",
            right_on="stamp",
            direction="backward",
        )
        .sort_values("row")
        .reset_index(drop=True)
    )
    assert (prior.stamp.isna() | prior.stamp.le(frame.cutoff)).all()
    for n in cols:
        key = (
            "delta_" + n
            if n in ("distance", "carried_weight", "idm")
            else "changed_" + n
        )
        frame[key] = (
            frame[n] - prior[n]
            if key.startswith("delta")
            else frame[n].ne(prior[n]).where(frame[n].notna() & prior[n].notna())
        )
        groups.setdefault("transition", []).append(key)
    frame["prior_starts_since_2017"] = prior.career_starts.fillna(0)
    groups["career"].append("prior_starts_since_2017")
    for group, prefixes in PREFIX.items():
        groups.setdefault(group, []).extend(
            [n for n in pq.ParquetFile(FLAT).schema.names if n.startswith(prefixes)]
        )
    flat = [n for group in PREFIX for n in groups[group] if n not in frame]
    groups["obstacle"] = [
        n
        for n in pq.ParquetFile(JUMP).schema.names
        if n not in frame and n not in ["grade_code", "venue"]
    ]
    for name, columns in [(FLAT, flat), (JUMP, groups["obstacle"])]:
        block = pd.read_parquet(
            name, columns=K + columns, filters=[("race_date", ">=", min(days))]
        )
        frame = frame.merge(block, on=K, how="left", validate="1:1", indicator=True)
        print(name.parent.name, frame.pop("_merge").value_counts(), flush=True)
    refs = [LONG / f"year={year}/comparison.parquet" for year in range(2024, 2027)]
    kijun = pd.concat(
        [
            pd.read_parquet(p, columns=K + ["kijun_odds", "kijun_place_odds"])
            for p in refs
        ],
        ignore_index=True,
    )
    price = frame[K].merge(kijun, on=K, how="left", validate="1:1")
    jump = frame.jump_starts.notna() | frame.open_race.notna()
    assert jump.sum() == 3777 and frame.loc[jump, "ref_win"].isna().all()
    for name, value in [("ref_win", "kijun_odds"), ("ref_place", "kijun_place_odds")]:
        frame.loc[jump, name] = _log_share(price[value], price.race_id)[jump]
    j = frame.loc[jump]
    by = j.groupby("race_id", sort=False)
    rank = by.ref_win.rank(pct=True)
    frame.loc[jump, "reference_rank"] = rank
    frame.loc[jump, "reference_front_gap"] = j.ref_win - by.ref_win.transform("max")
    frame.loc[jump, "reference_entropy"] = (
        (-j.ref_win * np.exp(j.ref_win))
        .groupby(j.race_id)
        .transform("sum")
        .where(j.ref_win.notna())
    )
    frame.loc[jump, "reference_win_place_gap"] = j.ref_win - j.ref_place
    frame.loc[jump, "reference_idm_rank_gap"] = rank - by.idm.rank(pct=True)
    data = {}
    for group, items in groups.items():
        for key in list(items):
            x = frame[key]
            if key in ("cyb_quantity_grade", "hoboku_rank"):
                x = x.map({letter: i + 1 for i, letter in enumerate("SABCDE")})
            if key == "cha_paired_class":
                x = x.map(
                    {"A1": -2, "A2": -1, "A3": 0, "05": 1, "10": 2, "16": 3, "OP": 4}
                )
            if key == "cha_paired_age":
                x = x.where(x.between(2, 12))
            x = pd.to_numeric(x, errors="coerce").astype("float32")
            if x.nunique() < 2:
                items.remove(key)
            else:
                assert key not in data
                data[key] = x
    assert frame.previous_days_ago.dropna().min() >= 7
    assert frame.jump_days.dropna().min() >= 7
    assert len(frame) == len(base) and (frame[K].to_numpy() == base.to_numpy()).all()
    numeric = pd.DataFrame(data)
    assert not np.isinf(numeric.values).any()
    OUT.mkdir(exist_ok=True)
    path = OUT / "inputs.parquet"
    pd.concat([base, numeric], axis=1).to_parquet(path, index=False)
    stats = dict(
        groups=groups,
        keys=K,
        sha=c.file_sha(path),
        rows=len(frame),
        n_features=len(data),
        coverage=numeric.count().to_dict(),
        workouts=versions,
        inventory=proof,
        sources={
            str(p.relative_to(ROOT)): c.file_sha(p)
            for p in [
                Path(__file__).resolve(),
                BASE,
                JUMP,
                FLAT,
                *paths,
                *labels,
                *refs,
            ]
        },
    )
    c.write(OUT / "inputs.json", c.seal(stats, "input_sha"))
    print("finished", len(data))


if __name__ == "__main__":
    main()
