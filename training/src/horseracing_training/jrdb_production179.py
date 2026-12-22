"""Publish the explicitly adopted 179 head from sealed input and the same V5 frame.

The ordinary V5 computation commits first. A missing/refused 179 input preserves
that real V5 result; it is never copied under the adopted model version.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_db.models import MarketEvPrediction, Race
from horseracing_eval import independent_heads
from horseracing_eval import jrdb_adoption179 as contract
from sqlalchemy import select, text

from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore

from . import market_ev
from .jrdb_native179 import NativeEnsemble179


def _require(condition, code):
    if not condition:
        raise ValueError(code)


def _stored(session, race_id, version):
    return list(
        session.scalars(
            select(MarketEvPrediction)
            .where(
                MarketEvPrediction.race_id == race_id,
                MarketEvPrediction.model_version == version,
            )
            .execution_options(populate_existing=True)
        )
    )


def _reason(error):
    value = str(error)
    return value if re.fullmatch(r"[A-Z][A-Z0-9_]{1,95}", value) else type(error).__name__


def publish_for_computation(
    session,
    features,
    baseline_pred,
    *,
    model_version,
    run_id,
    clock=lambda: dt.datetime.now(dt.UTC),
):
    activation = contract.load_activation()
    if activation is None:
        return {"status": "inactive", "published_races": 0}
    _require(model_version == contract.FALLBACK_VERSION, "V5_BASELINE_REQUIRED")
    # The ops producer runs from training/, whose local scripts namespace differs.
    # The production interpreter is the registered live project (it owns this
    # optional integration's live/scrape dependencies).
    owner = str(Path(__file__).resolve().parents[3])
    if owner not in sys.path:
        sys.path.insert(0, owner)
    from horseracing_live.jrdb_shadow_identity179 import build_identity_bridge
    from scripts.jrdb179_forward.common import ART, ROOT, sha
    from scripts.jrdb179_forward.provision import observer_engine
    from scripts.jrdb179_forward.qualify import (
        JST,
        _kyi_source,
        _readonly_session,
        load_qualified_input,
    )
    from scripts.jrdb179_forward.runtime import RECIPE, baseline_parity, verify_runtime

    store = ArtifactStore(ART, owner_root=ROOT)
    summary = {
        "status": "fallback",
        "published_races": 0,
        "fallback_races": 0,
        "reasons": {},
        "model_version": contract.VERSION,
    }
    runtime = native = None
    days = {}
    read_engine = None
    try:
        for race_id, frame in features.groupby("race_id", sort=True):
            race_id = str(race_id)
            try:
                dates = pd.to_datetime(frame.race_date).dt.date
                day = dates.iloc[0]
                now = clock()
                _require(
                    dates.eq(day).all() and now.astimezone(JST).date() == day,
                    "NOT_CURRENT_PRODUCTION_DAY",
                )
                input_path = (
                    ART
                    / "forward-inputs"
                    / activation["runtime_registration_sha"]
                    / str(day)
                    / "qualified-input.json"
                )
                _require(input_path.is_file(), "NO_ORIGINAL_0900_INPUT_SEAL")
                if runtime is None:
                    runtime = verify_runtime(activation["runtime_path"])
                    _require(
                        runtime["operational_registration_sha"]
                        == activation["runtime_registration_sha"],
                        "ACTIVATION_RUNTIME_CHANGED",
                    )
                    native = NativeEnsemble179(
                        runtime["model_dirs"][RECIPE],
                        year=runtime["year"],
                        recipe=RECIPE,
                        training_registration_sha=runtime["training_registration_sha"],
                        expected_files=runtime["model_files"],
                    )
                    read_engine = observer_engine()
                if day not in days:
                    days[day] = load_qualified_input(input_path, runtime, store)
                sealed, base, addition = days[day]
                mine = base.loc[base.race_id.astype(str).eq(race_id)].copy()
                current = frame.sort_values(["race_id", "horse_id"]).reset_index(drop=True).copy()
                mine = mine.sort_values(["race_id", "horse_id"]).reset_index(drop=True)
                _require(
                    len(mine) == len(current)
                    and len(mine) >= 2
                    and mine[["race_id", "horse_id", "horse_number"]].equals(
                        current[["race_id", "horse_id", "horse_number"]]
                    ),
                    "SEALED_PRODUCTION_FIELD_DIFFERS",
                )
                # Only the current price/popularity block may replace sealed baseline values.
                for column in ("odds", "popularity"):
                    mine[column] = current[column].to_numpy()
                mine = market_ev.market_structure(mine)
                baseline_parity(current, mine)
                source = _kyi_source(store, sealed["selected_kyi_member"])
                reference = sealed["identity_bridges"][race_id]
                morning_bridge = store.read_json(reference["path"])
                with _readonly_session(read_engine) as ro:
                    bridge = build_identity_bridge(
                        ro, source=source, morning_rows=base, race_id=race_id, clock=clock
                    )
                    _require(
                        bridge["rows"] == morning_bridge["rows"]
                        and bridge["database_snapshot_sha"]
                        == morning_bridge["database_snapshot_sha"],
                        "IDENTITY_CHANGED_SINCE_MORNING",
                    )
                    ro.rollback()
                extras = addition.frame.loc[addition.frame.race_id.astype(str).eq(race_id)].drop(
                    columns="race_date"
                )
                joined = current.merge(
                    extras, on=["race_id", "horse_id", "horse_number"], validate="one_to_one"
                )
                _require(len(joined) == len(current), "ADDITIONAL_FIELD_INCOMPLETE")
                probability = native.predict(joined)
                prediction = current[
                    ["race_id", "horse_id", "horse_number", "odds", "horse_row_updated_at"]
                ].copy()
                prediction = prediction.rename(
                    columns={"odds": "odds_used", "horse_row_updated_at": "odds_observed_at"}
                )
                prediction["win_prob"] = probability
                prediction["expected_return"] = probability * prediction.odds_used.to_numpy(float)
                prediction["odds_observed_fallback"] = market_ev._fallback_flags(current)
                _require(
                    not prediction.odds_observed_fallback.any(), "ORIGINAL_MARKET_QUOTE_REQUIRED"
                )
                prediction["booster"] = "ensemble_2026.json"
                prediction["booster_sha256"] = activation["model_manifest_sha"]
                _require(
                    np.isfinite(prediction.odds_used.to_numpy(float)).all()
                    and prediction.odds_used.ge(1).all(),
                    "INVALID_PRODUCTION_PRICE",
                )
                computed_at = clock()
                post = session.scalar(select(Race.post_time).where(Race.race_id == race_id))
                _require(
                    post is not None and computed_at < post, "PRODUCTION_PREDICTION_AFTER_POST"
                )
                path = contract.receipt_path(race_id)
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with path.with_suffix(".lock").open("a") as lock:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    try:
                        session.execute(
                            text("select pg_advisory_xact_lock(hashtext(:key))"),
                            {"key": f"jrdb179:{race_id}"},
                        )
                        baseline_rows = _stored(session, race_id, model_version)
                        _require(
                            baseline_rows
                            and {str(r.run_id) for r in baseline_rows} == {str(run_id)},
                            "V5_RUN_CHANGED",
                        )
                        _require(
                            all(r.result_pending_at_compute for r in baseline_rows)
                            and not market_ev._races_with_results(session, [race_id]),
                            "RESULT_ALREADY_KNOWN",
                        )
                        expected = baseline_pred.loc[baseline_pred.race_id.astype(str).eq(race_id)]
                        _require(
                            contract.field_keys(baseline_rows)
                            == contract.field_keys(expected.to_dict("records")),
                            "V5_FIELD_CHANGED",
                        )
                        observed = {str(r.horse_id): float(r.odds_used) for r in baseline_rows}
                        _require(
                            all(
                                observed[str(r.horse_id)] == float(r.odds_used)
                                for r in prediction.itertuples()
                            ),
                            "V5_PRICE_CHANGED",
                        )
                        baseline_binding = contract.binding(baseline_rows)
                        market_ev._replace_rows(
                            session,
                            prediction,
                            model_version=contract.VERSION,
                            logic_version="jrdb179-user-adopted;input=original-0900;oddsobs=quote",
                            with_results=set(),
                            run_id=uuid.uuid4(),
                            computed_at=computed_at,
                        )
                        candidate_rows = _stored(session, race_id, contract.VERSION)
                        receipt = {
                            "schema_version": 1,
                            "race_date": day.isoformat(),
                            "activation_sha": activation["activation_sha"],
                            "runtime_registration_sha": activation["runtime_registration_sha"],
                            "input_manifest": str(input_path),
                            "input_manifest_file_sha": sha(input_path),
                            "input_seal_sha": sealed["input_seal_sha"],
                            "completion_witness_sha": sha(
                                input_path.parent / "completion-witness.json"
                            ),
                            "binding": contract.binding(candidate_rows),
                            "baseline_binding": baseline_binding,
                            "field_keys": contract.field_keys(candidate_rows),
                            "identity_bridge_sha": bridge["bridge_sha"],
                        }
                        receipt["receipt_sha"] = contract.digest(receipt)
                        verify_runtime(activation["runtime_path"])
                        _require(contract.load_activation() == activation, "ACTIVATION_CHANGED")
                        session.commit()
                        independent_heads.atomic_write(path, receipt)
                    except Exception:
                        session.rollback()
                        raise
                    finally:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                summary["published_races"] += 1
            except Exception as error:
                session.rollback()
                reason = _reason(error)
                summary["fallback_races"] += 1
                summary["reasons"][reason] = summary["reasons"].get(reason, 0) + 1
        if summary["published_races"]:
            summary["status"] = "adopted"
        return summary
    finally:
        if read_engine is not None:
            read_engine.dispose()
