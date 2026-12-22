"""Recover TYB attributes from the receipts that supplied the compared T15 odds."""

from decimal import Decimal
from hashlib import sha256

import pandas as pd
from horseracing_eval.stable_slots import _price

from scripts.jrdb_archive200 import candidate_layout, candidate_sources
from scripts.jrdb_archive200.stable_slot_roi import ROOT
from scripts.jrdb_archive200.stable_slot_roi_archive import _minutes

ARTIFACTS = ROOT / "artifacts/jrdb-morning-dataset"
REFERENCE = ARTIFACTS / "five-year-purchase-replay-20261205-v1"
VOLUME = ARTIFACTS / "purchase-volume-replay-20261205-v1"
OLD_SUPPLEMENT = (
    ARTIFACTS / "single-win-expansion100-five-year-20261205-v1/raw-archive-supplement"
)
ROUND_TWO = ARTIFACTS / "single-win-expansion100-round2-20261211-v1"
OUTPUT = ARTIFACTS / "win-gap-attribution-20261211-v1/tyb.csv"
KEY = ["day", "race_id"]
HORSE = ["horse_number", "horse_id"]
ATTRIBUTES = {
    "weight": "tyb_weight_kg",
    "weight_diff": "tyb_weight_diff_kg",
    "paddock_index": "tyb_paddock_index",
    "paddock_mark": "tyb_paddock_mark",
    "gear_change": "tyb_gear_change",
    "leg_condition": "tyb_leg_condition",
    "batai_code": "tyb_batai_code",
    "kehai_code": "tyb_kehai_code",
}
BOUNDARY = "2021-12-12"


def purchase_sample():
    older = pd.read_parquet(VOLUME / "extension-runner-fields.parquet")
    obstacles = pd.concat(
        [
            pd.read_parquet(VOLUME / f"obstacle-{year}.parquet", columns=["race_id"])
            for year in range(2018, 2021)
        ]
        + [pd.read_parquet(REFERENCE / "obstacle.parquet", columns=["race_id"])]
    )
    older = older.loc[
        older.slot.eq("t15")
        & older.day.lt(BOUNDARY)
        & ~older.race_id.isin(obstacles.race_id)
    ].copy()
    older["ev"] = [
        float(Decimal(str(p)) * Decimal(str(odds)))
        for p, odds in zip(older.p_win, older.low, strict=True)
    ]

    recent_path = ROUND_TWO / "paired-runner-evidence.parquet"
    assert sha256(recent_path.read_bytes()).hexdigest() == (
        "1c3a5b0ca0072fc11004635af97910fa371e53860980a6f3e1ddf5dd719e19cf"
    )
    recent = pd.read_parquet(recent_path)
    assert recent.slot.eq("t15").all()
    runners = pd.concat(
        [older, recent.loc[recent.surface.eq("flat")]], ignore_index=True
    )
    runners = runners.loc[runners.source.eq("JRDB")].copy()
    assert not runners.duplicated([*KEY, "horse_number"]).any()
    assert runners.day.ge("2018-01-01").all()
    assert runners.baseline.eq(runners.ev.gt(1.20)).all()
    fields = runners.groupby(KEY)
    model_rank = fields.p_win.rank(method="min", ascending=False)
    market_rank = fields.low.rank(method="min")
    tickets = runners.loc[
        runners.ev.gt(1.50) & model_rank.le(3) & market_rank.sub(model_rank).ge(3)
    ]
    assert len(tickets) == 785
    return runners, tickets


def quote_evidence():
    opening = pd.read_parquet(REFERENCE / "jrdb-price-evidence.parquet")
    opening = opening.loc[opening.market.eq("win")].rename(
        columns={
            "race_date": "day",
            "decision_minute": "decision",
        }
    )
    extensions = []
    for original in (VOLUME, OLD_SUPPLEMENT):
        frame = pd.read_parquet(original / "older-price-evidence.parquet")
        extensions.append(
            frame.assign(decision=frame.quote_min, quote_minute=frame.quote_min)
        )
    columns = [*KEY, "decision", "quote_minute", "receipt_sha", "member_sha"]
    return (
        pd.concat(
            [
                frame.loc[frame.slot.eq("t15"), columns]
                for frame in [opening, *extensions]
            ],
            ignore_index=True,
        )
        .drop_duplicates()
        .rename(columns={"member_sha": "quote_archive_sha"})
    )


def observed_rows(proofs):
    fields = [
        "race_id",
        "horse_number",
        "unused_horse",
        "line",
        *(field.name for field in candidate_layout.FIELDS["TYB"]),
    ]
    relevant = {
        key: set(group.race_id)
        for key, group in proofs.groupby(["receipt_sha", "quote_archive_sha", "day"])
    }
    receipt_ids = set(proofs.receipt_sha)
    for receipt, members in candidate_sources.archive_members(
        ROOT,
        {"TYB"},
        lambda _: False,
        include=lambda record: record["receipt_sha"] in receipt_ids,
    ):
        for member in members:
            day = member.day.isoformat()
            wanted = relevant.get((receipt, member.raw_sha256, day))
            if not wanted:
                continue
            raw, rejected, _, _ = candidate_layout.decode_member(
                "TYB", member.day, member.raw
            )
            if rejected:
                continue
            member_sha = sha256(member.raw).hexdigest()
            for values in raw:
                if values[0] in wanted:
                    row = dict(zip(fields, values, strict=True))
                    yield {
                        "day": day,
                        "race_id": row["race_id"],
                        "horse_number": row["horse_number"],
                        "receipt_sha": receipt,
                        "quote_archive_sha": member.raw_sha256,
                        "tyb_member_sha256": member_sha,
                        "tyb_variant": member.variant,
                        "tyb_archive_available_at": member.available_at,
                        "quote_minute": _minutes(row["odds_taken_at"])
                        if row["odds_taken_at"]
                        else None,
                        "low": _price(row["tyb_win_odds_snapshot"]),
                        "cancelled": row["cancelled"],
                        **{
                            target: row[source] for source, target in ATTRIBUTES.items()
                        },
                    }


def materialize():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    runners, tickets = purchase_sample()
    targets = tickets[[*KEY, "decision"]].drop_duplicates()
    proofs = targets.merge(
        quote_evidence(), on=[*KEY, "decision"], validate="one_to_many"
    )
    assert len(proofs[[*KEY, "decision"]].drop_duplicates()) == len(targets)
    raw = pd.DataFrame(observed_rows(proofs))
    exact_fields = {
        key: dict(zip(group.horse_number, group.low, strict=True))
        for key, group in runners.groupby(KEY)
    }
    key_columns = [*KEY, "receipt_sha", "quote_archive_sha", "quote_minute"]
    columns = [*KEY, *HORSE, "decision", "low"]
    matches = []
    for key, group in raw.groupby(key_columns):
        expected = exact_fields[key[:2]]
        observed = dict(zip(group.horse_number, group.low, strict=True))
        if (
            len(group) == len(expected)
            and observed == expected
            and group.cancelled.isin([False, 0]).all()
        ):
            matches.append(group)
    accepted = proofs.merge(
        pd.concat(matches, ignore_index=True), on=key_columns, validate="one_to_many"
    )
    ticket_keys = [*KEY, "horse_number"]
    selected = tickets[columns].merge(
        accepted, on=[*ticket_keys, "decision", "low"], validate="one_to_many"
    )
    assert len(selected[ticket_keys].drop_duplicates()) == len(tickets)
    assert selected.tyb_weight_kg.notna().all()
    for name in ATTRIBUTES.values():
        # Keep blanks if the supporting receipts disagree about a supplemental field.
        count = selected.groupby(ticket_keys)[name].transform("nunique", dropna=False)
        if name in {"tyb_weight_kg", "tyb_weight_diff_kg"}:
            assert count.eq(1).all(), name
        selected.loc[count.gt(1), name] = None
    rows = selected.sort_values([*ticket_keys, "receipt_sha"]).drop_duplicates(
        ticket_keys
    )
    for name in ("tyb_weight_kg", "tyb_weight_diff_kg"):
        rows[name] = rows[name].astype("Int64")
    result = rows.drop(columns="cancelled").rename(
        columns={"low": "tyb_win_odds", "decision": "decision_minute"}
    )
    result.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(result)} tickets to {OUTPUT}")


if __name__ == "__main__":
    materialize()
