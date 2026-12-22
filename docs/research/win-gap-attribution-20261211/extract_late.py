"""Fill the four starters absent from the day-frozen historical feature table."""

import json
from collections import defaultdict
from datetime import datetime
from hashlib import sha256

import pandas as pd
from horseracing_training.market_ev import canon_class

from scripts.jrdb_archive200 import candidate_layout, candidate_sources, stable_slot_roi

ROOT = stable_slot_roi.ROOT
ARTIFACTS = ROOT / "artifacts/jrdb-morning-dataset"
OUTPUT_DIRECTORY = ARTIFACTS / "win-gap-attribution-20261211-v1"
REPLAY = ARTIFACTS / "five-year-purchase-replay-20261205-v1"
ROUND_TWO = ARTIFACTS / "single-win-expansion100-round2-20261211-v1"
FEATURES = ROOT / "artifacts/source-exclusive180/dataset-base/features77.parquet"
KEY = ["day", "race_id", "horse_number", "horse_id"]
EXPECTED_MISSING = 4


def missing_starters():
    types = {"race_id": str, "horse_id": str}
    tickets = pd.read_csv(OUTPUT_DIRECTORY / "tyb.csv", usecols=KEY, dtype=types)
    historical_keys = pd.read_parquet(
        FEATURES,
        columns=["race_date", "race_id", "horse_number", "horse_id"],
    ).rename(columns={"race_date": "day"})
    historical_keys["day"] = historical_keys.day.astype(str)
    historical_keys = historical_keys.loc[historical_keys.day.isin(tickets.day)]
    check = tickets.merge(
        historical_keys, on=KEY, how="left", validate="one_to_one", indicator=True
    )
    missing = check.loc[check._merge.eq("left_only"), KEY]
    assert len(missing) == EXPECTED_MISSING
    return set(missing.itertuples(index=False, name=None))


def odds_receipts(starters, cutoff):
    columns = [
        "race_id",
        "horse_number",
        "horse_id",
        "line",
        *(field.name for field in candidate_layout.FIELDS["SED"]),
    ]
    days = {key[0] for key in starters}
    receipts = defaultdict(list)
    for receipt_sha, members in candidate_sources.archive_members(
        ROOT,
        {"SED"},
        lambda _: False,
        include=lambda record: (
            record["kind"] == "SED"
            and record["variant"] == "daily"
            and record["day"] in days
            and datetime.fromisoformat(record["observed_at"]) <= cutoff
        ),
    ):
        for member in members:
            day = member.day.isoformat()
            if day not in days:
                continue
            rows, rejected, _, _ = candidate_layout.decode_member(
                "SED", member.day, member.raw
            )
            if rejected:
                continue
            for values in rows:
                row = dict(zip(columns, values, strict=True))
                key = day, row["race_id"], row["horse_number"], row["horse_id"]
                price = row["final_win_odds"]
                if key in starters and price is not None and price >= 1:
                    receipts[key].append(
                        {
                            "odds": price,
                            "sed_finish_order": row["finish_order"],
                            "sed_receipt_sha": receipt_sha,
                            "sed_archive_sha": member.raw_sha256,
                            "sed_member_sha256": sha256(member.raw).hexdigest(),
                            "sed_observed_at": member.available_at,
                        }
                    )
    assert set(receipts) == starters
    return receipts


def materialize():
    cutoff = datetime.fromisoformat(
        json.loads((ROUND_TWO / "report.json").read_text())["cutoff"]
    )
    starters = missing_starters()
    receipts = odds_receipts(starters, cutoff)
    replay = (
        pd.read_parquet(
            REPLAY / "jrdb-price-evidence.parquet",
            filters=[("slot", "=", "t15"), ("market", "=", "win")],
            columns=["race_date", "race_id", "sed_sha"],
        )
        .set_index(["race_date", "race_id"])
        .sed_sha
    )

    rows = []
    for key in sorted(starters):
        day, race_id, horse_number, horse_id = key
        proof, _ = stable_slot_roi._outcome(day, race_id, cutoff)
        (label,) = (
            item
            for item in proof["labels"]
            if item["horse_id"] == horse_id and item["horse_number"] == horse_number
        )
        (results,) = (
            item
            for item in proof["source"]["official_receipts"]
            if item["kind"] == "results"
        )
        header = results["race_header"]
        assert (header["race_date"], header["race_id"]) == (day, race_id)

        candidates = receipts[key]
        (price,) = {row["odds"] for row in candidates}
        (finish_order,) = {row["sed_finish_order"] for row in candidates}
        assert label["finish_order"] == finish_order
        previous_sed = replay.get((day, race_id))
        if pd.notna(previous_sed):
            candidates = [
                row for row in candidates if row["sed_archive_sha"] == previous_sed
            ]
            assert candidates
        sed = min(
            candidates, key=lambda row: (row["sed_observed_at"], row["sed_receipt_sha"])
        )
        course = {"芝": "芝", "ダ": "ダ", "ダート": "ダ"}[header["track_type"]]
        race_class = canon_class(header["race_class"])
        assert race_class in {"maiden", "C1", "C2", "C3"}
        rows.append(
            {
                **dict(zip(KEY, key, strict=True)),
                "track_type": course,
                "distance": header["distance"],
                "race_class_canon": race_class,
                "going": header["going"],
                "odds": price,
                "finish_order": finish_order,
                "jra_result_body_sha256": results["body_sha256"],
                "jra_settlement_commit_sha": proof["marker"]["commit_sha"],
                "sed_receipt_sha": sed["sed_receipt_sha"],
                "sed_archive_sha": sed["sed_archive_sha"],
                "sed_member_sha256": sed["sed_member_sha256"],
                "sed_observed_at": sed["sed_observed_at"],
                "agreeing_sed_receipts": len(receipts[key]),
                "matches_original_sed_archive": pd.notna(previous_sed),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIRECTORY / "late.csv", index=False)
    print(f"Wrote {len(result)} starters to {OUTPUT_DIRECTORY / 'late.csv'}")


if __name__ == "__main__":
    materialize()
