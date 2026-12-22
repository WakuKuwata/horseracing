"""Twelve invented scheduled days, with the real research pipeline and a fake clock."""

import datetime as dt
import socket

import numpy as np
import pandas as pd

from horseracing_live import jrdb_feature_shadow179 as shadow
from horseracing_live.near_post import frame_sha256
from horseracing_training.jrdb_feature_cycle179.features import make_morning_freeze
from horseracing_training.jrdb_feature_cycle179.shadow_io import settle_records
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from tests._jrdb_shadow179_synth import base_rows, quote


def test_twelve_compressed_days_freeze_observe_predict_settle_handoff(tmp_path, monkeypatch):
    def deny(*_args, **_kwargs):
        raise AssertionError("synthetic pipeline cannot use the network")

    monkeypatch.setattr(socket.socket, "connect", deny)
    store = ArtifactStore(tmp_path)
    days = [dt.date(2026, 11, 8) + dt.timedelta(days=i) for i in range(12)]
    candidate = None
    labels = []
    for i, day in enumerate(days):
        date = day.isoformat()
        race_id = f"20260505{i + 1:02d}01"
        base = base_rows()
        base["race_id"], base["race_date"] = race_id, date
        frozen = make_morning_freeze(
            base,
            pd.DataFrame(),
            day=date,
            groups=["E1"],
            started_at=f"{day - dt.timedelta(days=1)}T23:59:00Z",
            completed_at=f"{date}T00:00:01Z",
        )
        if candidate is None:
            candidate = shadow.register_horizon(
                {
                    "candidate_id": "pipeline-synthetic",
                    "baseline_feature_contract_sha": "synthetic-contract",
                    "schema_sha": frozen.schema_sha,
                },
                [d.isoformat() for d in days],
                registered_at="2026-11-07T00:00:00Z",
            )
        q = quote()
        q.update(
            race_id=race_id,
            race_date=date,
            decision_quote_id=f"synthetic-{i}",
            captured_at=f"{date}T01:57:00Z",
            official_at=f"{date}T01:56:00Z",
            post_time=f"{date}T02:00:00Z",
            features_sha256=frame_sha256(base),
        )
        now = [dt.datetime.combine(day, dt.time(1, 57, 1), dt.UTC)]
        monkeypatch.setattr(shadow, "load_quote_snapshots", lambda *_args: [q])

        def advance(_seconds):
            now[0] = dt.datetime.combine(day, dt.time(10), dt.UTC)

        def evaluate(observed):
            return shadow.evaluate_shadow_quote(
                quote=observed,
                base_rows=base,
                addition=frozen,
                candidate=candidate,
                baseline_feature_contract_sha="synthetic-contract",
                predict_v5=lambda _: np.array([0.6, 0.4]),
                predict_b179=lambda _: np.array([0.5, 0.5]),
                predict_candidate=lambda _: np.array([0.7, 0.3]),
                clock=lambda: now[0],
            )

        report = shadow.shadow_watch(
            engine=None,
            day=date,
            candidate=candidate,
            store=store,
            evaluate=evaluate,
            clock=lambda: now[0],
            sleep=advance,
        )
        assert report["records"] == 1
        for number, horse in enumerate(base.horse_id, 1):
            labels.append(
                {
                    "race_id": race_id,
                    "horse_id": horse,
                    "horse_number": number,
                    "entry_status": "started",
                    "won": float(number == 1),
                    "complete_results": True,
                    "official_payout_yen": 200.0 if number == 1 else None,
                }
            )
    records = [
        store.read_json(p) for p in sorted(store.path("shadow/pipeline-synthetic").glob("*/*.json"))
    ]
    assert len(records) == 12 and all(r["eligible"] for r in records)
    settled = settle_records(
        candidate, records, pd.DataFrame(labels), store=store, now="2026-11-20T00:00:00Z"
    )
    assert settled["missing_settlement_days"] == []
    assert settled["economics"]["candidate"]["stake"] == 1200
    assert settled["economics"]["candidate"]["payout"] == 2400
    assert settled["status"] == "INSUFFICIENT"  # only twelve bets, below the existing 300 rule
    handoff = shadow.handoff_payload(
        candidate, records, settlement=settled, now="2026-11-20T00:00:00Z"
    )
    assert handoff["status"] == "INSUFFICIENT"
    assert handoff["formal_display_eligibility"] is False
