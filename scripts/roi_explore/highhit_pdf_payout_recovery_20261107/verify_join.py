"""Offline strict join of decoded official PDF labels to saved pre-existing fields."""

from pathlib import Path
import argparse
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PREPARED = ROOT / "artifacts/highhit-place-subset-20261107/score/prepared.parquet"
RAW = ROOT / "artifacts/highhit-inventory-20261107/db-results.parquet"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_race(r, field, raw):
    rid = r["race_id"]
    n = r["n"]
    numbers = r["field_horse_numbers"]
    if (
        type(n) is not int
        or not 5 <= n <= 18
        or not 1 <= r["race"] <= 12
        or rid != f"2024080505{r['race']:02d}"
        or r["race_date"] != "2024-10-19"
    ):
        raise ValueError("Decoded header identity differs")
    if (
        len(numbers) != n
        or len(set(numbers)) != n
        or any(not 1 <= v <= 18 for v in numbers)
    ):
        raise ValueError("Invalid decoded field")
    if (
        len(field) != n
        or field.race_id.nunique() != 1
        or not field.race_id.eq(rid).all()
        or field.duplicated("horse_number").any()
        or field.horse_id.duplicated().any()
    ):
        raise ValueError("Saved field identity mismatch")
    if (
        set(field.horse_number) != set(numbers)
        or not field.n.eq(n).all()
        or not field.race_date.eq(r["race_date"]).all()
    ):
        raise ValueError("Saved field/date/size mismatch")
    if not field.price_consistent.eq(True).all():
        raise ValueError("Inherited price-quality exclusion")
    win = r["win"]
    place = r["place"]
    k = 2 if 5 <= n <= 7 else 3
    for pairs, count in [(win, 1), (place, k)]:
        if len(pairs) != count or len({p["horse_number"] for p in pairs}) != count:
            raise ValueError("Incomplete/duplicate positive payouts")
        if any(
            type(p["horse_number"]) is not int
            or type(p["payout_yen"]) is not int
            or p["horse_number"] not in numbers
            or p["payout_yen"] < 100
            or p["payout_yen"] % 10
            for p in pairs
        ):
            raise ValueError("Invalid payout member/units")
    if not field[["y_win", "y_place"]].isin([0, 1]).all().all():
        raise ValueError("Invalid saved teachers")
    if {x["horse_number"] for x in win} != set(
        field.loc[field.y_win.eq(1), "horse_number"]
    ) or {x["horse_number"] for x in place} != set(
        field.loc[field.y_place.eq(1), "horse_number"]
    ):
        raise ValueError("Decoded official winners disagree with frozen teacher sets")
    started = raw.loc[raw.entry_status.eq("started")].copy()
    if (
        len(started) != n
        or started.duplicated(["race_id", "horse_number"]).any()
        or started.horse_id.duplicated().any()
    ):
        raise ValueError("Raw started field mismatch")
    joined = field[["race_id", "horse_id", "horse_number", "race_date"]].merge(
        started,
        on=["race_id", "horse_id"],
        suffixes=("", "_raw"),
        validate="one_to_one",
    )
    if (
        len(joined) != n
        or not joined.horse_number.eq(joined.horse_number_raw).all()
        or not joined.race_date.eq(joined.race_date_raw).all()
        or not joined.n_started.eq(n).all()
    ):
        raise ValueError("Raw identity/number/date/headcount mismatch")
    finished = started.loc[started.result_status.eq("finished")].copy()
    if (
        finished.finish_order.isna().any()
        or finished.finish_order.le(0).any()
        or finished.finish_order.duplicated().any()
    ):
        raise ValueError("Missing/invalid/tied raw ranks")
    if not started.result_status.isin(["finished", "stopped"]).all():
        raise ValueError("Unsupported/incomplete raw status")
    for head, limit in [("y_win", 1), ("y_place", k)]:
        expected = set(finished.loc[finished.finish_order.le(limit), "horse_number"])
        if expected != set(field.loc[field[head].eq(1), "horse_number"]):
            raise ValueError("Raw teacher cardinality/member mismatch")
    actual_finished = finished.sort_values("finish_order").horse_number.tolist()
    if numbers[: len(actual_finished)] != actual_finished:
        raise ValueError(
            "Printed finished field order differs from raw result; no automatic relabel"
        )
    if set(numbers[len(actual_finished) :]) != set(
        started.loc[started.result_status.eq("stopped"), "horse_number"]
    ):
        raise ValueError("Printed trailing stopped field differs from raw result")
    mapping = {x["horse_number"]: x["payout_yen"] for x in place}
    wm = {x["horse_number"]: x["payout_yen"] for x in win}
    rows = []
    for row in field.sort_values("horse_number").itertuples():
        rows.append(
            dict(
                race_id=rid,
                horse_id=row.horse_id,
                horse_number=int(row.horse_number),
                race_date=r["race_date"],
                n=n,
                y_win=int(row.y_win),
                y_place=int(row.y_place),
                official_win_return_yen=wm.get(row.horse_number, 0),
                place_return_yen=mapping.get(row.horse_number, 0),
                source="JRA original PDF with exact outline recovery",
                printed_race_number=r["race"],
                program_race_number_annotation=r.get("program_race_number_annotation"),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError("New offline join output required")
    protocol = json.loads(a.protocol.read_text())
    bindings = protocol["inputs_and_source_sha256"]
    for p, d in bindings.items():
        if sha(ROOT / p if not Path(p).is_absolute() else Path(p)) != d:
            raise ValueError(f"Frozen input changed:{p}")
    for p in [PREPARED, RAW, Path(__file__).resolve(), a.extracted.resolve()]:
        if str(p.relative_to(ROOT)) not in bindings:
            raise ValueError(f"Missing required binding:{p.relative_to(ROOT)}")
    races = json.loads(a.extracted.read_text())
    ids = [r["race_id"] for r in races]
    if len(ids) != 12 or len(set(ids)) != 12:
        raise ValueError("Twelve immutable decoded races required")
    a.out.mkdir(parents=True, exist_ok=False)
    before = {str(p): sha(p) for p in [PREPARED, RAW, a.extracted]}
    prepared = pd.read_parquet(PREPARED, filters=[("race_id", "in", ids)])
    raw = pd.read_parquet(RAW, filters=[("race_id", "in", ids)])
    raw["race_date"] = pd.to_datetime(raw.race_date).dt.strftime("%Y-%m-%d")
    all_rows = []
    audits = []
    for r in races:
        try:
            rows = verify_race(
                r,
                prepared.loc[prepared.race_id.eq(r["race_id"])],
                raw.loc[raw.race_id.eq(r["race_id"])],
            )
            all_rows.extend(rows)
            audits.append(
                dict(
                    race_id=r["race_id"],
                    status="VERIFIED_OFFLINE_LABELS_PENDING_FINAL_INDEPENDENT_REVIEW",
                    n=len(rows),
                    place_winners=len(r["place"]),
                    program_note_not_remapped=True,
                )
            )
        except ValueError as exc:
            audits.append(dict(race_id=r["race_id"], status="HELD", reason=str(exc)))
    pd.DataFrame(all_rows).to_parquet(a.out / "matched-labels.parquet", index=False)
    obj = {
        "status": "PASS"
        if all(x["status"] != "HELD" for x in audits)
        else "PARTIAL_HELD",
        "races": audits,
        "verified_races": sum(x["status"] != "HELD" for x in audits),
        "matched_rows": len(all_rows),
        "new_place_winner_labels": sum(
            x["place_winners"] for x in audits if x["status"] != "HELD"
        ),
        "raw_bindings_unchanged": all(sha(p) == d for p, d in before.items()),
        "source_protocol_sha256": sha(a.protocol),
        "extraction_sha256": sha(a.extracted),
        "ML_fits": 0,
        "ROI_scoring": 0,
        "database_calls": 0,
        "network_calls": 0,
        "can_adopt": False,
        "not_general_pdf_parser": True,
        "formal_training_rows_promoted": 0,
        "eligible_for_training_before_final_independent_review": False,
    }
    if not obj["raw_bindings_unchanged"]:
        raise ValueError("Raw join input binding changed")
    (a.out / "audit.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    print(json.dumps(obj, ensure_ascii=False))


if __name__ == "__main__":
    main()
