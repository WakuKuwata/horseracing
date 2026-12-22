"""Regression coverage for the morning clock and the separation of outcomes."""

import datetime as dt
import hashlib
import json

import pandas as pd
import pytest

from scripts.jrdb_archive200 import morning_dataset as dataset
from scripts.jrdb_archive200.candidate_sources import Member
from scripts.tests.test_source_exclusive180_entries import DAY, record


def make_member(kind, day, ready, *rows):
    raw = b"".join(rows)
    digest = hashlib.sha256(raw).hexdigest()
    return Member(
        kind,
        day,
        raw,
        digest,
        "daily" if kind == "SED" else "morning",
        ready,
        ready,
        digest,
    )


def meeting_key(day):
    return {
        "venue": "05",
        "yy": 26,
        "kai": 5,
        "day_hex": "1" if day == DAY else "2",
        "r": 1,
    }


def morning_sources(post=dt.time(10)):
    key = meeting_key(DAY)
    ready = f"{DAY}T08:00:00+09:00"
    return {
        "BAC": make_member(
            "BAC",
            DAY,
            ready,
            record(
                "BAC",
                {
                    **key,
                    "race_date": DAY,
                    "post_time": post,
                    "head_count": 3,
                    "race_name": "合成",
                    "distance": 1600,
                    "track_code": 1,
                },
            ),
        ),
        "KYI": make_member(
            "KYI",
            DAY,
            ready,
            *(
                record(
                    "KYI",
                    {
                        **key,
                        "horse_number": n,
                        "blood_reg_no": f"2310000{n}",
                        "frame": n,
                        "carried_weight": 55,
                        "cancelled": False,
                    },
                )
                for n in (1, 2, 3)
            ),
        ),
        "UKC": make_member(
            "UKC",
            DAY,
            ready,
            *(
                record(
                    "UKC",
                    {
                        "blood_reg_no": f"2310000{n}",
                        "birth_date": dt.date(2023, 4, 1),
                        "sex_code": 1,
                        "data_date": DAY,
                    },
                )
                for n in (1, 2, 3)
            ),
        ),
    }


def sed_member(day, ready, ranks, *, formal=True):
    return make_member(
        "SED",
        day,
        ready,
        *(
            record(
                "SED",
                {
                    **meeting_key(day),
                    "race_date": day,
                    "horse_number": n,
                    "blood_reg_no": f"2310000{n}",
                    "finish_order": rank,
                    "abnormal_code": 0 if rank else 1,
                    "first_3f": 36 if formal else None,
                    "last_3f": 35 if formal else None,
                },
            )
            for n, rank in enumerate(ranks, start=1)
        ),
    )


def test_export_uses_captured_history_and_keeps_morning_field(tmp_path, monkeypatch):
    past = dt.date(2026, 11, 14)
    available = sed_member(past, "2026-11-19T19:00:00+09:00", (3, 2, 1))
    revision = sed_member(past, "2026-11-21T17:00:00+09:00", (1, 2, 3))
    result = sed_member(DAY, "2026-11-27T19:00:00+09:00", (1, 2, None))
    prelim = sed_member(DAY, "2026-11-28T19:00:00+09:00", (2, 1, 3), formal=False)
    morning = morning_sources()
    monkeypatch.setattr(
        dataset.candidate_sources, "morning_members", lambda *_: iter(morning.values())
    )

    def archives(*_, include):
        for member in (available, revision, result, prelim):
            if include(
                {
                    "kind": "SED",
                    "year": 2026,
                    "variant": "daily",
                    "day": member.day.isoformat(),
                    "acquired_at": member.acquired_at,
                }
            ):
                yield member.source_id, (member,)

    monkeypatch.setattr(dataset.candidate_sources, "archive_members", archives)
    output = tmp_path / "dataset"
    now = dt.datetime.fromisoformat("2026-11-29T21:00:00+09:00")
    assert dataset.export(tmp_path, DAY, DAY, output, now=now)["eligible_rows"] == 0
    features = pd.read_parquet(output / "features.parquet")
    labels = pd.read_parquet(output / "labels.parquet")
    manifest = json.loads((output / "manifest.json").read_text())
    assert features.horse_number.tolist() == [1, 2, 3]
    assert features.previous_finish_order.tolist() == [3, 2, 1]
    assert features.entry_status.tolist() == ["started"] * 3
    assert set(dataset.LABEL_DTYPES) & set(features) == set(dataset.KEYS)
    assert labels.reason.unique().tolist() == ["FIELD_CHANGED_AFTER_MORNING"]
    assert labels.loc[0, "finish_order"] == 1
    assert pd.isna(labels.loc[2, "win"])
    assert (
        manifest["days"][DAY.isoformat()]["label_source"]["source_id"]
        == result.source_id
    )
    assert (
        manifest["days"][DAY.isoformat()]["history_sources"][0]["source_id"]
        == available.source_id
    )
    dataset.export(tmp_path, DAY, DAY, output, now=now)


def test_morning_uses_jst_post_times_with_a_utc_cutoff():
    with pytest.raises(ValueError, match="MORNING_CUTOFF_NOT_BEFORE_POST"):
        dataset.build_features(
            DAY, morning_sources(dt.time(8, 45)), dataset.morning_cutoff(DAY)
        )


def test_verified_history_requires_both_capture_cutoff_and_training_lag(
    tmp_path, monkeypatch
):
    old = DAY - dt.timedelta(days=7)
    short = DAY - dt.timedelta(days=6)
    retained = sed_member(old, f"{DAY}T08:00:00+09:00", (3, 1, 2))
    revision = sed_member(old, f"{DAY}T12:00:00+09:00", (1, 2, 3))
    recent = sed_member(short, f"{DAY}T08:30:00+09:00", (1, 2, 3))
    monkeypatch.setattr(
        dataset.candidate_sources,
        "morning_members",
        lambda *_: iter(morning_sources().values()),
    )
    monkeypatch.setattr(
        dataset, "collect_results", lambda *_: {old: [revision], short: [recent]}
    )
    monkeypatch.setattr(
        dataset,
        "verified_history",
        lambda *_: ({old: [retained]}, {"verified_at": retained.available_at}),
    )
    output = tmp_path / "with-history"

    dataset.export(
        tmp_path,
        DAY,
        DAY,
        output,
        now=dt.datetime.fromisoformat(f"{DAY}T20:00:00+09:00"),
        include_verified_history=True,
    )

    features = pd.read_parquet(output / "features.parquet")
    assert features.previous_finish_order.tolist() == [3, 1, 2]
    assert features.previous_days_ago.tolist() == [7, 7, 7]
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["history_min_days"] == 7
    proofs = manifest["days"][DAY.isoformat()]["history_sources"]
    assert [ref["source_id"] for ref in proofs] == [retained.source_id]
