"""Exact181 arithmetic and prospective original/field/timing guards with invented bytes."""

from __future__ import annotations

import copy
import datetime as dt
import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest

from horseracing_scrape.fetch import FetchRefused
from horseracing_scrape.jrdb.errors import JrdbNotFound
from horseracing_scrape.jrdb.fetch import source_url_sha256
from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from horseracing_training.source_exclusive180.dataset import (
    NativeDataset,
    native_frame_sha,
)
from horseracing_live.source_exclusive180_seal import fast_frame_sha
from scripts.jrdb_feature_probe181 import features as old
from scripts.jrdb_production187 import past as P


def source_frames(days=("2026-10-04", "2026-10-10", "2026-10-11", "2026-10-18")):
    native = pd.DataFrame(
        [
            dict(
                race_id=f"202605050{r}01",
                horse_id=f"202100000{n}",
                horse_number=n,
                race_date=day,
                field_size=2.0,
                result_status="finished",
                finish_order=n,
                days_since_last=7.0,
            )
            for r, day in enumerate(days, 1)
            for n in (1, 2)
        ]
    )
    sed = native[P.KEYS].copy()
    sed["head_count"] = 2
    sed["finish_order"] = [1, 2] * (len(sed) // 2)
    sed["corner_1"] = [2, 1] * (len(sed) // 2)
    sed["corner_2"] = [1, 2] * (len(sed) // 2)
    sed["corner_3"] = np.nan
    sed["corner_4"] = np.nan
    sed["first_3f"] = [36.0, 35.0] * (len(sed) // 2)
    sed["last_3f"] = [34.0, 35.0] * (len(sed) // 2)
    return native, sed


def test_exact181_facts_and_all_feature_cells_without_historical_date_cap():
    native, sed = source_frames()
    expected_facts, _ = old.build_sed_facts(native, sed)
    facts = P.facts_from_sed(native, sed)
    pd.testing.assert_frame_equal(facts, expected_facts)
    expected, _ = old.build_p_features(native, expected_facts)
    pd.testing.assert_frame_equal(
        P.p_features(native, facts)[list(P.P_FEATURES)], expected
    )
    target = native.iloc[:2].copy()
    target["race_date"] = "2026-11-21"
    assert P.p_features(target, facts)["jrdb181_p_days_since_source_race"].eq(34).all()


def test_real_parquet_empty_base_horse_scope_preserves_schema(tmp_path):
    native, sed = source_frames(("2026-10-04",))
    facts = P.facts_from_sed(native, sed)
    # pandas 3 writes these IDs as Arrow large_string. An untyped ``in []``
    # filter raises ArrowTypeError before any rows can be returned.
    facts["horse_id"] = facts.horse_id.astype("str")
    path = tmp_path / "facts.parquet"
    facts.to_parquet(path, index=False)
    empty = P._read_base_facts(path, set())
    pd.testing.assert_frame_equal(empty, facts.iloc[:0])
    P._keys(empty)
    pd.testing.assert_frame_equal(
        P._read_base_facts(path, None), facts
    )
    pd.testing.assert_frame_equal(
        P._read_base_facts(path, {"2021000002"}),
        facts.loc[facts.horse_id.eq("2021000002")].reset_index(drop=True),
    )


@pytest.mark.parametrize(
    "mutation", ["missing_row", "missing_clock", "zero_clock", "infinite_clock"]
)
def test_full_source_field_clock_rank_never_uses_partial_horses(mutation):
    native, sed = source_frames(("2026-10-04",))
    if mutation == "missing_row":
        sed = sed.iloc[:1]
    else:
        sed.loc[1, "first_3f"] = {
            "missing_clock": np.nan,
            "zero_clock": 0,
            "infinite_clock": np.inf,
        }[mutation]
    assert P.facts_from_sed(native, sed).estimated_first3f_rank_frac.isna().all()


def test_unknown_first_corner_not_backfilled_and_last_corner_is_last_valid():
    native, sed = source_frames(("2026-10-04",))
    sed.loc[0, "corner_1"] = 0
    facts = P.facts_from_sed(native, sed)
    assert pd.isna(facts.loc[0, "early_position_frac"])
    assert facts.loc[0, "final_recorded_position_frac"] == 0.5


def test_missing_measurement_does_not_skip_source_or_change_source_count():
    native, sed = source_frames()
    facts = P.facts_from_sed(native, sed)
    facts.loc[0, "early_position_frac"] = np.nan
    facts.loc[2, "early_position_frac"] = 0.2
    facts.loc[4, "early_position_frac"] = np.nan
    result = P.p_features(native, facts)
    assert pd.isna(result.loc[6, "jrdb181_p_prev_early_position_frac"])
    assert result.loc[6, "jrdb181_p_mean3_early_position_frac"] == pytest.approx(0.2)
    assert result.loc[6, "jrdb181_p_eligible_source_count_max3"] == 3
    assert result.loc[6, "jrdb181_p_days_since_source_race"] == 7


def test_future_and_six_day_sources_cannot_change_same_target_values():
    native, sed = source_frames()
    facts = P.facts_from_sed(native, sed)
    expected = P.p_features(native, facts)
    facts.loc[4:5, list(P.METRICS)] = 0.1234
    changed = P.p_features(native, facts)
    pd.testing.assert_frame_equal(expected.iloc[:6], changed.iloc[:6])
    assert expected.iloc[:4][list(P.P_FEATURES)].isna().all().all()


def test_unknown_horse_keeps_all_sixteen_na_and_duplicate_horse_day_refuses():
    native, sed = source_frames()
    facts = P.facts_from_sed(native, sed)
    target = native.iloc[:1].copy()
    target["horse_id"] = "2021000099"
    assert P.p_features(target, facts)[list(P.P_FEATURES)].isna().all().all()
    with pytest.raises(ValueError, match="AMBIGUOUS"):
        P.p_features(pd.concat([target, target]), facts)


def sed_bytes(day=dt.date(2026, 11, 14), *, details=True):
    records = []
    for n in (1, 2):
        data = bytearray(b" " * (P.SED_LAYOUT.record_length - 2))
        data[:8] = b"05265101"
        values = {
            "horse_number": f"{n:02d}",
            "blood_reg_no": f"2100000{n}",
            "race_date": day.strftime("%Y%m%d"),
            "head_count": "02",
            "finish_order": f"{n:02d}",
            "first_3f": "350" if details else "",
            "last_3f": "340" if details else "",
            "corner_1": f"{n:02d}" if details else "",
            "corner_2": f"{3 - n:02d}" if details else "",
        }
        for name, value in values.items():
            field = P.SED_LAYOUT.field(name)
            data[field.slice] = value.rjust(field.length).encode()
        records.append(bytes(data) + b"\r\n")
    return b"".join(records)


def packed_sed(raw, day=dt.date(2026, 11, 14), *, extra=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(f"SED{day:%y%m%d}.txt", raw)
        z.writestr(f"SRB{day:%y%m%d}.txt", b"unused race-level original")
        if extra:
            z.writestr(extra, b"bad")
    return buffer.getvalue()


class Fetcher:
    min_interval_s = 5.0

    def __init__(self, clock, raw, *, error=None):
        self.clock, self.raw, self.error = clock, raw, error
        self.requests_sent = 0
        self._before_send = None

    def get(self, url):
        self._before_send(url)
        self.requests_sent += 1
        if self.error:
            raise self.error
        return SimpleNamespace(
            raw=packed_sed(self.raw),
            name="SED261114.zip",
            url_sha256=source_url_sha256(url),
            fetched_at=self.clock(),
            last_modified=None,
        )


def test_raw_decodes_blood_id_and_rejects_wrong_day_and_foreign_zip_member():
    frame = P.decode_sed(sed_bytes(), dt.date(2026, 11, 14))
    assert frame.horse_id.tolist() == ["2021000001", "2021000002"]
    assert frame.first_3f.eq(35).all()
    with pytest.raises(ValueError, match="DAY_DIFFERS"):
        P.decode_sed(sed_bytes(), dt.date(2026, 11, 15))
    with pytest.raises(ValueError, match="MEMBER_SCOPE"):
        P._unpack_sed(
            packed_sed(sed_bytes(), extra="SED261115.txt"),
            "SED261114.zip",
            dt.date(2026, 11, 14),
        )


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    day = dt.date(2026, 11, 21)
    tick = [dt.datetime(2026, 11, 21, 8, tzinfo=P.JST)]
    def clock():
        return tick[0]
    decoded = P.decode_sed(sed_bytes(), dt.date(2026, 11, 14))
    native = decoded[P.KEYS + ["finish_order"]].copy()
    native["result_status"] = "finished"
    history = NativeDataset(
        native,
        pd.DataFrame(),
        pd.DataFrame(),
        {
            "raw_rows_sha": native_frame_sha(native),
            "fast_frame_sha": fast_frame_sha(native),
        },
    )
    source = tmp_path / "history.parquet"
    native.to_parquet(source, index=False)
    rows = [
        dict(
            race_id="202605050201",
            horse_id=f"202100000{n}",
            horse_number=n,
            race_date=day.isoformat(),
            entry_status="started",
        )
        for n in (1, 2)
    ]
    entry = {
        "day": day.isoformat(),
        "status": "COMMITTED",
        "decode_profile": "jrdb_canonical",
        "legacy_mapping_dependency": False,
        "source_contract_sha": P.CONTRACT_SHA,
        "source_contract_version": P.VERSION,
        "observed_at": dt.datetime(2026, 11, 21, 7, tzinfo=P.JST).isoformat(),
        "native_rows": rows,
        "entries": 2,
        "races": 1,
        "raw_sha256": {"KYI": "a" * 64, "BAC": "b" * 64, "UKC": "c" * 64},
    }
    entry_path = P.C.write(tmp_path / "entry.json", entry)
    activation = {
        "status": "ACTIVE",
        "source_contract_sha": P.CONTRACT_SHA,
        "source_contract_version": P.VERSION,
        "past_schema_sha": P.SCHEMA_SHA,
        "past_base_bundle": {
            "manifest_path": "fixture",
            "file_sha": "base",
            "receipt_sha": "base",
        },
        "past_inputs": {},
        "entry_receipts": {
            day.isoformat(): {
                "path": str(entry_path),
                "file_sha": P.file_sha(entry_path),
                "semantic_sha": identity_sha(entry),
            }
        },
        "history_raw_rows_sha": native_frame_sha(native),
        "history_raw_path": str(source),
        "history_raw_file_sha": P.file_sha(source),
        "serving_through": "2026-12-31",
        "official_calendar": {
            "source": "jra_official",
            "status": "OFFICIAL_CALENDAR_VERIFIED",
            "coverage_from": "2026-11-09",
            "coverage_through": "2026-12-31",
            "venues_by_day": {
                "2026-11-14": ["05"],
                "2026-11-15": ["05"],
                "2026-11-21": ["05"],
                "2026-11-22": ["05"],
                "2026-11-23": ["05"],
            },
        },
    }
    activation["activation_sha"] = identity_sha(activation)
    config = P.C.write(tmp_path / "config.json", activation)
    policy = P.C.write(
        tmp_path / "policy.json",
        {
            "jrdb_enabled": True,
            "collection_paused": False,
            "capture_only_dates": [day.isoformat()],
            "jrdb_interval_seconds": 5,
        },
    )
    settings = {
        "model_config_path": str(config),
        "policy_path": str(policy),
        "past_source_root": str(tmp_path / "artifacts/cache"),
    }
    before = decoded.copy()
    before["race_id"] = "202605040101"
    before["race_date"] = "2026-11-08"
    before_native = before[P.KEYS + ["finish_order"]].assign(result_status="finished")
    old_facts = P.facts_from_sed(before_native, before)
    base_doc = {"observed_at": dt.datetime(2026, 11, 17, 8, tzinfo=P.JST).isoformat()}
    monkeypatch.setattr(
        P, "_open_base", lambda metadata, clock, horse_ids=None: (base_doc, old_facts)
    )
    monkeypatch.setattr(P, "_load_native_history", lambda activation: history)
    return SimpleNamespace(
        day=day,
        tick=tick,
        clock=clock,
        native=native,
        history=history,
        activation=activation,
        config=config,
        entry=entry,
        settings=settings,
        out=tmp_path / "artifacts/day",
    )


def test_calendar_scope_includes_holiday_and_changes_lag_cutoff(context):
    a = context.activation
    assert P.required_days(a, dt.date(2026, 11, 21)) == [dt.date(2026, 11, 14)]
    assert P.required_days(a, dt.date(2026, 11, 22)) == [
        dt.date(2026, 11, 14),
        dt.date(2026, 11, 15),
    ]
    assert P.required_days(a, dt.date(2026, 11, 23)) == [
        dt.date(2026, 11, 14),
        dt.date(2026, 11, 15),
    ]


def test_whole_day_seal_registration_replay_and_later_cancelled_subset(context):
    c = context
    f = Fetcher(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "READY_B50_INPUTS" and result["requests_sent"] == 1
    activation = P.read(c.config)
    c.tick[0] = dt.datetime(2026, 11, 21, 10, tzinfo=P.JST)
    loaded = P.load_past(
        result["metadata"], c.history, c.entry, activation, clock=c.clock
    )
    assert loaded["frame"]["jrdb181_p_days_since_source_race"].eq(7).all()
    projection = SimpleNamespace(
        current_rows=pd.DataFrame(c.entry["native_rows"]).iloc[:1],
        audit={
            "cutoff": c.clock().isoformat(),
            "day": c.day.isoformat(),
            "entry_receipt_sha": identity_sha(c.entry),
            "entry_raw_sha256": c.entry["raw_sha256"],
        },
    )
    assert len(P.validate_past(projection, loaded, activation)) == 2
    again = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert (
        again["status"] == "READY_B50_INPUTS"
        and again["requests_sent"] == 0
        and f.requests_sent == 1
    )


def test_after09_verification_only_never_fetches_or_creates_seal(context):
    c = context
    c.tick[0] = dt.datetime(2026, 11, 21, 9, tzinfo=P.JST)
    f = Fetcher(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "NOT_READY" and f.requests_sent == 0
    assert not (c.out / "sealed/past-input.json").exists()


def test_404_can_resume_missing_only_and_is_bounded(context):
    c = context
    f = Fetcher(c.clock, sed_bytes(), error=JrdbNotFound("not published"))
    for i in range(4):
        result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
        assert result["status"] == "NOT_READY" and result["retryable"] == (i < 3)
    assert f.requests_sent == 4
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert f.requests_sent == 4 and not result["retryable"]


@pytest.mark.parametrize(
    "error",
    [FetchRefused(403), FetchRefused(429), TimeoutError("private endpoint text")],
)
def test_refusal_or_unconfirmed_send_is_not_retried(context, error):
    c = context
    f = Fetcher(c.clock, sed_bytes(), error=error)
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["terminal_refusal"] and f.requests_sent == 1
    again = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert not again["retryable"] and f.requests_sent == 1
    assert "private endpoint" not in str(result)


def test_source_detail_empty_is_not_formal_and_can_wait_later_slot(context):
    c = context
    f = Fetcher(c.clock, sed_bytes(details=False))
    first = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert first["status"] == "NOT_READY" and first["retryable"]
    assert not (
        Path(c.settings["past_source_root"]) / "2026-11-14/source.json"
    ).exists()
    f.raw = sed_bytes()
    second = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert second["status"] == "READY_B50_INPUTS" and f.requests_sent == 2


def source_capture_across_day(c, day, fetcher):
    policy = P.read(c.settings["policy_path"])
    policy["capture_only_dates"] = ["2026-11-21", "2026-11-22"]
    P.C.write(c.settings["policy_path"], policy)
    c.tick[0] = dt.datetime.combine(day, dt.time(8), P.JST)
    state = {"day": day.isoformat(), "sources": {}, "requests_sent": 0}
    result = P._capture_one(
        c.settings, day, dt.date(2026, 11, 14),
        Path(c.settings["past_source_root"]) / "2026-11-14",
        c.out / day.isoformat() / "state.json", state, fetcher, c.clock, c.native,
    )
    return result, state


@pytest.mark.parametrize(
    "error", [FetchRefused(403), FetchRefused(429), TimeoutError("unknown")]
)
def test_source_terminal_is_shared_across_target_days(context, error):
    c = context
    f = Fetcher(c.clock, sed_bytes(), error=error)
    with pytest.raises(P.PastNotReady):
        source_capture_across_day(c, c.day, f)
    with pytest.raises(P.PastNotReady, match="REQUIRES_RECONCILIATION"):
        source_capture_across_day(c, c.day + dt.timedelta(days=1), f)
    assert f.requests_sent == 1
    control = P.read(Path(c.settings["past_source_root"]) / "2026-11-14/control.json")
    assert control["status"] == "TERMINAL" and control["attempts"] == 1


@pytest.mark.parametrize("details", [True, False])
def test_source_four_attempt_budget_is_shared_across_target_days(context, details):
    c = context
    f = Fetcher(
        c.clock, sed_bytes(details=False),
        error=JrdbNotFound("404") if details else None,
    )
    for offset in (0, 0, 1, 1):
        result, state = source_capture_across_day(c, c.day + dt.timedelta(days=offset), f)
        assert result is None and state["requests_sent"] == 1
    with pytest.raises(P.PastNotReady, match="ATTEMPTS_EXHAUSTED"):
        source_capture_across_day(c, c.day + dt.timedelta(days=1), f)
    assert f.requests_sent == 4


def test_source_started_reservation_is_durable_and_blocks_later_target(context):
    c = context
    target = Path(c.settings["past_source_root"]) / "2026-11-14"

    class Interrupted(Fetcher):
        def get(self, url):
            self._before_send(url)
            control = P.sealed(P.read(target / "control.json"), "control_sha")
            assert control["status"] == "STARTED" and control["attempts"] == 1
            raise KeyboardInterrupt()

    f = Interrupted(c.clock, sed_bytes())
    with pytest.raises(KeyboardInterrupt):
        source_capture_across_day(c, c.day, f)
    assert P.read(target / "control.json")["status"] == "STARTED"
    with pytest.raises(P.PastNotReady, match="REQUIRES_RECONCILIATION"):
        source_capture_across_day(c, c.day + dt.timedelta(days=1), f)
    assert f.requests_sent == 0


def test_source_lock_serializes_target_days_and_success_cache_is_immutable(context):
    c = context
    target = Path(c.settings["past_source_root"]) / "2026-11-14"
    f = Fetcher(c.clock, sed_bytes())
    with P.C.lock(target / "source.lock"):
        with pytest.raises(ValueError, match="PAST_OPERATION_BUSY"):
            source_capture_across_day(c, c.day, f)
    assert f.requests_sent == 0
    result, _ = source_capture_across_day(c, c.day, f)
    before = result.read_bytes()
    later, _ = source_capture_across_day(c, c.day + dt.timedelta(days=1), f)
    assert later == result and later.read_bytes() == before and f.requests_sent == 1


def test_changed_sealed_frame_and_unregistered_horse_refuse(context):
    c = context
    result = P.prepare_day(
        c.settings, c.day, c.out, clock=c.clock, fetcher=Fetcher(c.clock, sed_bytes())
    )
    activation = P.read(c.config)
    loaded = P.load_past(
        result["metadata"], c.history, c.entry, activation, clock=c.clock
    )
    projection = SimpleNamespace(
        current_rows=pd.DataFrame(c.entry["native_rows"]),
        audit={
            "cutoff": c.clock().isoformat(),
            "day": c.day.isoformat(),
            "entry_receipt_sha": identity_sha(c.entry),
            "entry_raw_sha256": c.entry["raw_sha256"],
        },
    )
    changed = copy.deepcopy(loaded)
    changed["frame"].loc[0, P.P_FEATURES[0]] = 9
    with pytest.raises(ValueError, match="LOADED_BUNDLE_CHANGED"):
        P.validate_past(projection, changed, activation)
    projection.current_rows.loc[0, "horse_id"] = "2021000099"
    with pytest.raises(ValueError, match="CURRENT_HORSE_MISSING"):
        P.validate_past(projection, loaded, activation)


def test_wait_after_shared_interval_cannot_send_after0855(context):
    c = context

    class Late(Fetcher):
        def get(self, url):
            c.tick[0] = dt.datetime(2026, 11, 21, 8, 56, tzinfo=P.JST)
            return super().get(url)

    f = Late(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "NOT_READY" and f.requests_sent == 0


def test_dependency_closure_has_id_formal_edition_and_sed_layout_sources():
    paths = P.required_code_paths()
    for suffix in (
        "jrdb/ids.py",
        "jrdb/files.py",
        "jrdb/decode.py",
        "jrdb/layout/sed.py",
        "jrdb/layout/__init__.py",
        "jrdb/request_gate.py",
        "jrdb_production187/past_io.py",
    ):
        assert any(p.endswith(suffix) for p in paths)
    assert all(Path(p).is_absolute() for p in paths)


def test_config_publication_crossing09_restores_previous_pointer(context, monkeypatch):
    c = context
    write = P.C.write

    def late(path, value, **kwargs):
        result = write(path, value, **kwargs)
        if Path(path) == c.config and value.get("past_inputs"):
            c.tick[0] = dt.datetime(2026, 11, 21, 9, tzinfo=P.JST)
        return result

    monkeypatch.setattr(P.C, "write", late)
    result = P.prepare_day(
        c.settings, c.day, c.out, clock=c.clock, fetcher=Fetcher(c.clock, sed_bytes())
    )
    assert result["status"] == "NOT_READY"
    assert P.read(c.config) == c.activation
    assert (c.out / "sealed/unusable.json").exists()


def test_manifest_publication_crossing09_can_never_be_registered(context, monkeypatch):
    c = context
    write = P.ArtifactStore.write_json

    def late(store, path, value):
        result = write(store, path, value)
        if str(path) == "past-input.json":
            c.tick[0] = dt.datetime(2026, 11, 21, 9, tzinfo=P.JST)
        return result

    monkeypatch.setattr(P.ArtifactStore, "write_json", late)
    result = P.prepare_day(
        c.settings, c.day, c.out, clock=c.clock, fetcher=Fetcher(c.clock, sed_bytes())
    )
    assert result["status"] == "NOT_READY" and P.read(c.config)["past_inputs"] == {}
    assert (c.out / "sealed/unusable.json").exists()


def test_durable_unregistered_checkpoint_resumes_without_second_get(
    context, monkeypatch
):
    c = context
    real_register = P._register
    monkeypatch.setattr(
        P,
        "_register",
        lambda *a, **k: (_ for _ in ()).throw(P.PastNotReady("PAST_OPERATION_BUSY")),
    )
    f = Fetcher(c.clock, sed_bytes())
    first = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert (
        first["status"] == "NOT_READY" and first["retryable"] and f.requests_sent == 1
    )
    monkeypatch.setattr(P, "_register", real_register)
    again = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert (
        again["status"] == "READY_B50_INPUTS"
        and again["requests_sent"] == 0
        and f.requests_sent == 1
    )


def test_future_readonly_preflight_never_constructs_fetcher_or_writes(
    context, monkeypatch
):
    c = context
    c.tick[0] = dt.datetime(2026, 11, 17, 11, tzinfo=P.JST)
    before = c.config.read_bytes()
    result = P.preflight(c.settings, c.day, clock=c.clock)
    assert result["missing_formal_days"] == ["2026-11-14"]
    assert result["status"] == "PAST_SOURCE_PREFLIGHT_NOT_READY"
    assert (
        result["HTTP"] == 0
        and result["config_writes"] == 0
        and c.config.read_bytes() == before
    )
    assert not c.out.exists()


def test_actual_native_transport_uses_real_wall_clock_not_fake_future(
    context, monkeypatch
):
    from horseracing_scrape.jrdb.fetch import JrdbFetcher

    c = context

    class RealTransportFixture(Fetcher, JrdbFetcher):
        pass

    monkeypatch.setattr(
        P, "_wall_now", lambda: dt.datetime(2026, 11, 17, 8, tzinfo=P.JST)
    )
    f = RealTransportFixture(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "NOT_READY" and f.requests_sent == 0


def test_actual_transport_refuses_same_day_backdated_clock(context, monkeypatch):
    from horseracing_scrape.jrdb.fetch import JrdbFetcher

    c = context

    class RealTransportFixture(Fetcher, JrdbFetcher):
        pass

    monkeypatch.setattr(
        P, "_wall_now", lambda: dt.datetime(2026, 11, 21, 8, 30, tzinfo=P.JST)
    )
    c.tick[0] = dt.datetime(2026, 11, 21, 7, 30, tzinfo=P.JST)
    f = RealTransportFixture(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "NOT_READY" and f.requests_sent == 0
    assert result["reasons"] == ["PAST_REAL_CLOCK_DIFFERS"]
    assert not (Path(c.settings["past_source_root"]) / "2026-11-14").exists()


def test_actual_transport_records_wall_request_response_and_generation_times(
    context, monkeypatch
):
    from horseracing_scrape.jrdb.fetch import JrdbFetcher

    c = context
    wall_start = c.tick[0]
    wall = [wall_start]

    def wall_clock():
        wall[0] += dt.timedelta(milliseconds=100)
        return wall[0]

    class RealTransportFixture(Fetcher, JrdbFetcher):
        def get(self, url):
            response = super().get(url)
            # This is how genuine JrdbFetcher timestamps the completed GET.
            response.fetched_at = self._clock()
            return response

    monkeypatch.setattr(P, "_wall_now", wall_clock)
    c.tick[0] -= dt.timedelta(milliseconds=500)
    f = RealTransportFixture(c.clock, sed_bytes())
    def injected_fetch_clock():
        return c.tick[0] - dt.timedelta(hours=1)

    f._clock = injected_fetch_clock
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["status"] == "READY_B50_INPUTS" and f.requests_sent == 1
    source = P.read(
        Path(c.settings["past_source_root"]) / "2026-11-14/source.json"
    )
    requested, fetched, processed = [
        dt.datetime.fromisoformat(source[k])
        for k in ("requested_at", "fetched_at", "processed_at")
    ]
    assert wall_start < requested < fetched < processed
    assert f._clock is injected_fetch_clock
    manifest = P.read(result["metadata"]["manifest_path"])
    assert dt.datetime.fromisoformat(manifest["started_at"]) >= processed
    assert dt.datetime.fromisoformat(manifest["inputs_durable_at"]) >= processed


def test_source_saved_after_claimed_morning_seal_is_not_available(context):
    c = context
    result = P.prepare_day(
        c.settings, c.day, c.out, clock=c.clock, fetcher=Fetcher(c.clock, sed_bytes())
    )
    assert result["status"] == "READY_B50_INPUTS"
    source = Path(c.settings["past_source_root"]) / "2026-11-14/source.json"
    doc = P.read(source)
    late = dt.datetime(2026, 11, 21, 8, 30, tzinfo=P.JST).isoformat()
    doc.update(fetched_at=late, processed_at=late)
    doc["receipt_sha"] = identity_sha(
        {k: v for k, v in doc.items() if k != "receipt_sha"}
    )
    P.C.write(source, doc)
    with pytest.raises(ValueError, match="AVAILABILITY_INVALID"):
        P._source_replay(source, c.native, c.clock, c.day)


def test_policy_change_is_detected_before_any_get(context):
    c = context
    c.settings["policy_file_sha"] = P.file_sha(c.settings["policy_path"])
    policy = P.read(c.settings["policy_path"])
    policy["extra_change"] = "changed"
    P.C.write(c.settings["policy_path"], policy)
    f = Fetcher(c.clock, sed_bytes())
    result = P.prepare_day(c.settings, c.day, c.out, clock=c.clock, fetcher=f)
    assert result["reasons"] == ["PAST_POLICY_CHANGED"] and f.requests_sent == 0
