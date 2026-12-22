"""Outcome-free inventory of first observed birth dates and strict-prior coverage."""
# ruff: noqa: E402 -- constrain native pools before numerical imports.
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/birthdate-inventory-20261106"
PARENT = ROOT / "artifacts/track-variant-20261104"
INPUTS = ("prepared-input.parquet", "replay-judged389.parquet", "replay-nearpost21.parquet")
COLUMNS = ["race_id", "horse_id", "race_date", "year", "age", "career_starts"]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def clean(value):
    return str(value).strip().replace("\u3000", "")


def race_day(value):
    return datetime.strptime(clean(value), "%Y.%m.%d").date().isoformat()


def birth_day(value):
    value = clean(value)
    if len(value) != 8 or not value.isdigit():
        raise ValueError("not an eight-digit birth date")
    return datetime.strptime(value, "%Y%m%d").date().isoformat()


def scan(paths):
    counts, years, seen, events = Counter(), {}, {}, {}
    for path in paths:
        per = Counter()
        with path.open("rb") as stream:
            for line_no, raw in enumerate(stream, 1):
                per["raw_lines"] += 1
                if not raw.strip():
                    per["empty_lines"] += 1
                    continue
                try:
                    row = next(csv.reader([raw.rstrip(b"\r\n").decode("cp932")]))
                except (UnicodeDecodeError, csv.Error):
                    per["decode_or_csv_errors"] += 1
                    continue
                if len(row) != 73:
                    per["wrong_column_count"] += 1
                    continue
                # The only raw fields accessed are date, blood registration ID and DOB.
                try:
                    day, horse = race_day(row[3]), clean(row[61])
                except ValueError:
                    per["invalid_race_date"] += 1
                    continue
                if len(horse) != 10 or not horse.isdigit():
                    per["invalid_horse_id"] += 1
                    continue
                if int(day[:4]) != int(path.name):
                    per["filename_year_mismatch"] += 1
                    continue
                per["eligible_identity_rows"] += 1
                if horse not in seen or day < seen[horse]:
                    seen[horse] = day
                try:
                    dob = birth_day(row[72])
                except ValueError:
                    per["missing_or_invalid_DOB"] += 1
                    continue
                if dob >= day:
                    per["DOB_not_before_race"] += 1
                    continue
                key = horse, dob
                prior = events.get(key)
                if prior is None or (day, str(path), line_no) < (prior["first_observed_date"], str(ROOT / prior["raw_path"]), prior["line_no"]):
                    events[key] = {"horse_id": horse, "birth_date": dob, "first_observed_date": day,
                        "raw_path": str(path.relative_to(ROOT)), "line_no": line_no,
                        "raw_line_sha256": hashlib.sha256(raw).hexdigest()}
                per["valid_DOB_rows"] += 1
        counts.update(per)
        years[path.name] = dict(per)
        print(f"birth_inventory year={path.name} valid_DOB_rows={per['valid_DOB_rows']}", flush=True)
    return counts, years, seen, events


def prior_birth(events, horse, day):
    eligible = [v for v in events.get(horse, ()) if v["first_observed_date"] < day]
    if not eligible:
        return None, "no_prior_valid_DOB"
    dates = {v["birth_date"] for v in eligible}
    if len(dates) != 1:
        return None, "conflicting_prior_DOB"
    return next(iter(dates)), "known_prior_DOB"


def group_summary(frame, keys):
    result = []
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        values = values if isinstance(values, tuple) else (values,)
        result.append({**dict(zip(keys, values)), "rows": len(group), "horses": int(group.horse_id.nunique()),
            "known_rows": int(group.birth_date.notna().sum()), "coverage": float(group.birth_date.notna().mean()),
            "reasons": {str(k): int(v) for k, v in group.reason.value_counts(dropna=False).items()}})
    return result


def main():
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=False)
    paths = sorted(p for p in (ROOT / "raw_data/jra-van").iterdir() if p.is_file() and p.name.isdigit() and 1986 <= int(p.name) <= 2025)
    assert len(paths) == 40 and {int(p.name) for p in paths} == set(range(1986, 2026))
    bindings = {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), *paths, *[PARENT / n for n in INPUTS]]}
    write(OUT / "protocol.json", {"source_and_input_sha256": bindings, "raw_fields_accessed": [3, 61, 72],
        "parquet_columns_read": COLUMNS, "availability": "valid DOB first observed on a raw race date strictly before target date",
        "conflicts": "only prior distinct DOB values cause unknown; later conflicts cannot change earlier availability",
        "raw_years": [1986, 2025], "new_fits": 0, "outcome_columns_read": [], "database_calls": 0})
    shutil.copyfile(Path(__file__), OUT / "frozen-source.py")
    counts, yearly, seen, flat_events = scan(paths)
    import pandas as pd
    events = {}
    for record in flat_events.values():
        events.setdefault(record["horse_id"], []).append(record)
    event_frame = pd.DataFrame(sorted(flat_events.values(), key=lambda v: (v["horse_id"], v["first_observed_date"], v["birth_date"])))
    event_frame["first_any_observed_date"] = event_frame.horse_id.map(seen)
    with (OUT / "birth-events.parquet").open("xb") as stream:
        event_frame.to_parquet(stream, index=False)
    conflicts = {h: e for h, e in events.items() if len(e) > 1}
    write(OUT / "conflicts.json", conflicts)
    cohorts = {}
    for name in INPUTS:
        target = pd.read_parquet(PARENT / name, columns=COLUMNS)
        target["race_date"] = pd.to_datetime(target.race_date).dt.strftime("%Y-%m-%d")
        resolved = [prior_birth(events, h, d) for h, d in zip(target.horse_id, target.race_date)]
        target["birth_date"] = [x[0] for x in resolved]
        target["reason"] = [x[1] for x in resolved]
        target["first_any_observed_date"] = target.horse_id.map(seen)
        target["first_valid_observed_date"] = [min((e["first_observed_date"] for e in events.get(h, ())), default=None) for h in target.horse_id]
        known = target.birth_date.notna()
        assert target.loc[known, "birth_date"].lt(target.loc[known, "race_date"]).all()
        assert target.loc[known, "first_valid_observed_date"].lt(target.loc[known, "race_date"]).all()
        target["birth_year_matches_nominal_age"] = None
        nominal = pd.to_numeric(target.age, errors="coerce")
        calculated = target.year - pd.to_datetime(target.birth_date).dt.year
        target.loc[known, "birth_year_matches_nominal_age"] = nominal.loc[known].eq(calculated.loc[known])
        with (OUT / f"availability-{name}").open("xb") as stream:
            target.to_parquet(stream, index=False)
        cohorts[name] = {"rows": len(target), "horses": int(target.horse_id.nunique()), "races": int(target.race_id.nunique()),
            "min_date": target.race_date.min(), "max_date": target.race_date.max(),
            "known_rows": int(known.sum()), "coverage": float(known.mean()),
            "known_nominal_age_mismatches": int((~target.loc[known, "birth_year_matches_nominal_age"].astype(bool)).sum()),
            "by_year": group_summary(target, ["year"]), "by_age": group_summary(target, ["age"]),
            "by_year_age": group_summary(target, ["year", "age"]),
            "by_career_zero": group_summary(target.assign(career_zero=target.career_starts.eq(0)), ["career_zero"]),
            "reasons": target.reason.value_counts().to_dict()}
    for name, digest in bindings.items():
        assert sha(ROOT / name) == digest, name
    report = {"status": "PASS", "raw_counts": dict(counts), "raw_by_year": yearly,
        "raw_horses": len(seen), "valid_DOB_horses": len(events), "distinct_horse_DOB_events": len(flat_events),
        "conflicting_DOB_horses": len(conflicts), "cohorts": cohorts, "elapsed_seconds": time.monotonic() - started,
        "source_and_input_sha256": bindings, "new_fits": 0, "outcome_columns_read": [], "database_calls": 0,
        "limitations": ["Raw date availability is chronological and is not a capture-time attestation.",
            "Raw files end in2025; later first appearances cannot be populated from these files.",
            "First raw appearance itself is unavailable under strict-before-date contract."]}
    write(OUT / "report.json", report)
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}
    write(OUT / "output-sha256.json", manifest)
    print(json.dumps({"status": "PASS", "raw_horses": len(seen), "conflicts": len(conflicts),
        "coverage": {k: v["coverage"] for k, v in cohorts.items()}, "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
