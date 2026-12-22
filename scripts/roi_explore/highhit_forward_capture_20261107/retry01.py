"""Two-snapshot, file-only six-member research prediction capture. No fitting or DB writes."""
# ruff: noqa: E402 -- numerical thread limits must precede package imports.
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path(__file__).resolve().parents[3]
for _package in ("db", "features", "training", "serving", "eval", "probability"):
    sys.path.insert(0, str(ROOT / _package / "src"))
_spec = importlib.util.spec_from_file_location("highhit_forward_contract", Path(__file__).with_name("contract.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

PLAN = ROOT / "docs/plan/highhit-forward-capture-20261107.md"
TEST = ROOT / "scripts/tests/test_highhit_forward_capture_20261107.py"
STAGE = ROOT / "artifacts/132-accuracy-first-batch/topk/summary.json"
DATABASE = "postgresql+psycopg://aiuma:aiuma@127.0.0.1:15432/horseracing"
RACE_COLUMNS = ("race_id", "race_date", "venue_code", "distance", "track_type", "going", "weather",
                "race_class", "race_number", "prize_money", "post_time", "win_odds_observed_at",
                "win_odds_official_at", "place_odds_observed_at", "place_odds_official_at", "race_status")
ENTRY_COLUMNS = ("race_id", "horse_id", "age", "sex", "frame", "horse_number", "jockey_id",
                 "trainer_id", "weight", "weight_diff", "jockey_weight", "entry_status", "running_style",
                 "popularity", "odds", "place_odds_low", "place_odds_high", "place_popularity")
PROOF_SQL = "select transaction_timestamp() as snapshot_begin,clock_timestamp() as db_wall_at_open,current_setting('transaction_read_only') as read_only,current_setting('transaction_isolation') as isolation"
RACE_SQL = "select " + ",".join(RACE_COLUMNS) + " from races where race_date=:day and post_time>:cutoff order by post_time,race_id"
ENTRY_SQL = "select " + ",".join(ENTRY_COLUMNS) + " from race_horses where race_id=:rid order by horse_number,horse_id"
PROV_SQL = "select * from race_field_provenance where race_id=:rid and field_group in ('win_odds','place_odds') order by field_group"
RESULT_PRESENCE_SQL = "select count(*) from race_results where race_id=:rid"
HORSE_ATTRIBUTES_SQL = "select "+",".join(C.HORSE_ATTRIBUTES)+" from horses where horse_id=ANY(:horse_ids) order by horse_id"
CLOCKS = []


def now():
    wall, mono = dt.datetime.now(dt.timezone.utc), time.monotonic_ns()
    if CLOCKS:
        prior = CLOCKS[-1]
        elapsed = (wall-C.aware(prior["at"])).total_seconds()
        monotonic_elapsed = (mono-prior["monotonic_ns"])/1e9
        if elapsed < 0 or monotonic_elapsed < 0:
            raise ValueError("host_clock_reversal")
        if abs(elapsed-monotonic_elapsed) > C.MAX_CLOCK_SKEW_SECONDS:
            raise ValueError("host_wall_monotonic_discontinuity")
    CLOCKS.append({"at": wall.isoformat(), "monotonic_ns": mono})
    return wall


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sync_dir(directory):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(path, value):
    """Exclusive write, fsync, directory fsync, and exact bytes readback."""
    path = Path(path)
    body = (json.dumps(C.encode(value), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    with path.open("xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    _sync_dir(path.parent)
    if path.read_bytes() != body:
        raise ValueError("durable_json_readback_failed")
    return {"sha256": hashlib.sha256(body).hexdigest(), "completed_at": now().isoformat()}


def publish_frame(path, frame):
    with Path(path).open("xb") as f:
        frame.to_parquet(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    _sync_dir(Path(path).parent)
    expected = sha(path)
    reread = pd.read_parquet(path)
    if len(reread) != len(frame) or list(reread.columns) != list(frame.columns) or sha(path) != expected:
        raise ValueError("parquet_readback_failed")
    return {"sha256": expected, "rows": len(frame), "columns": list(frame.columns),
            "source_dtypes": {k: str(v) for k, v in frame.dtypes.items()},
            "readback_dtypes": {k: str(v) for k, v in reread.dtypes.items()}, "completed_at": now().isoformat()}


def required_paths(bundle_path):
    bundle_path = Path(bundle_path).resolve()
    manifest = json.loads(bundle_path.read_text())
    paths = [Path(__file__), Path(__file__).with_name("contract.py"), PLAN, TEST, STAGE, bundle_path]
    for member in manifest["members"]:
        paths.extend(bundle_path.parent / member["artifact_dir"] / name for name in member["files"])
    for package in ("db", "features", "training", "serving", "eval", "probability"):
        paths.extend((ROOT / package / "src").rglob("*.py"))
    return sorted(set(paths))


def _resolve(path):
    p = Path(path)
    p = p if p.is_absolute() else ROOT/p
    if not p.resolve().is_relative_to(ROOT):
        raise ValueError("path_outside_workspace")
    return p.resolve()


def load_protocol(path, day):
    protocol = json.loads(Path(path).read_text())
    if protocol.get("recipe") != C.RECIPE or protocol.get("day") != day.isoformat():
        raise ValueError("protocol_recipe_or_day_mismatch")
    if _resolve(protocol["stage_discount_source"]) != STAGE.resolve():
        raise ValueError("wrong_fixed_stage_source")
    bundle_path = _resolve(protocol["model_bundle"])
    bindings = {_resolve(p): value for p, value in protocol["inputs_and_source_sha256"].items()}
    for p in required_paths(bundle_path):
        if p not in bindings or sha(p) != bindings[p]:
            raise ValueError("required_protocol_binding_missing_or_changed:"+str(p))
    for p, value in bindings.items():
        if sha(p) != value:
            raise ValueError("protocol_binding_changed:"+str(p))
    bundle = json.loads(bundle_path.read_text())
    if len(bundle["members"]) != 6 or len(bundle["feature_profile"]["full_columns"]) != 138:
        raise ValueError("expected_original_six_member_138_recipe")
    metadata = {}
    for member in bundle["members"]:
        folder = bundle_path.parent/member["artifact_dir"]
        for name, expected in member["files"].items():
            if sha(folder/name) != expected:
                raise ValueError("bundle_member_sha_mismatch")
        metadata[member["id"]] = json.loads((folder/"metadata.json").read_text())
    stages = json.loads(STAGE.read_text())["regimes"]["preweight"]["annual_stage_fits"]
    selected = [x for x in stages if x["year"] == day.year]
    if len(selected) != 1:
        raise ValueError("fixed_stage_year_unavailable")
    C.prior_dates(bundle, metadata, selected[0], day)
    return protocol, bundle_path, bundle, selected[0], bindings


def mirror_model_bodies(out, bundle_path, bundle, bindings):
    """Exclusive durable local copies; model deserialization never uses mutable originals."""
    paths = [bundle_path, STAGE]
    for member in bundle["members"]:
        paths += [bundle_path.parent/member["artifact_dir"]/name for name in member["files"]]
    mirror = out/"frozen-model-repo"
    for source in paths:
        target = mirror/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            while chunk := src.read(1024*1024):
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        _sync_dir(target.parent)
        if sha(target) != bindings[source]:
            raise ValueError("model_copy_readback_mismatch")
        target.chmod(0o444)
    for directory in sorted((p for p in mirror.rglob("*") if p.is_dir()), reverse=True):
        directory.chmod(0o555)
    mirror.chmod(0o555)
    publish(out/"model-copy-receipt.json", {
        "mode": "durable_readonly_local_repo_mirror", "original_bodies_not_used_for_inference": True,
        "files": {str(p.relative_to(ROOT)): {"sha256": bindings[p], "copy": str(mirror/p.relative_to(ROOT))} for p in paths}})
    return mirror/bundle_path.relative_to(ROOT)


def verify_model_mirror(out):
    receipt = json.loads((out/"model-copy-receipt.json").read_text())
    if any(sha(item["copy"]) != item["sha256"] for item in receipt["files"].values()):
        raise ValueError("local_model_mirror_changed")


def local_recipe(out, bundle_path, day):
    """Re-parse the actual immutable bodies used by inference, including all cutoffs."""
    verify_model_mirror(out)
    bundle = json.loads(bundle_path.read_text())
    metadata = {m["id"]: json.loads((bundle_path.parent/m["artifact_dir"]/"metadata.json").read_text())
                for m in bundle["members"]}
    local_stage = out/"frozen-model-repo"/STAGE.relative_to(ROOT)
    selected = [x for x in json.loads(local_stage.read_text())["regimes"]["preweight"]["annual_stage_fits"] if x["year"] == day.year]
    if len(selected) != 1:
        raise ValueError("local_fixed_stage_year_unavailable")
    C.prior_dates(bundle, metadata, selected[0], day)
    publish(out/"actual-model-recipe.json", {"bundle_copy": str(bundle_path), "stage_copy": str(local_stage),
                                             "stage": selected[0], "metadata": metadata,
                                             "all_cutoffs_prior_to": day.isoformat(), "new_fits": 0})
    return bundle, selected[0]


def _engine(day, ledger):
    from sqlalchemy import create_engine, event
    engine = create_engine(DATABASE, isolation_level="REPEATABLE READ", hide_parameters=True,
                           connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=60000"})

    @event.listens_for(engine, "before_cursor_execute")
    def guard(conn, cursor, statement, parameters, context, executemany):
        C.guard_sql(statement, parameters, day)
        ledger.append({"statement": statement, "parameters": C.encode(parameters), "at": now().isoformat()})
    return engine


def _snapshot(engine):
    """Caller closes this connection/transaction; never a commit path."""
    from sqlalchemy import text
    from sqlalchemy.orm import Session
    conn = engine.connect()
    transaction = conn.begin()
    session = Session(bind=conn)
    session.execute(text("SET TRANSACTION READ ONLY"))
    before = now()
    proof = dict(session.execute(text(PROOF_SQL)).mappings().one())
    after = now()
    proof.update(host_before_clock=before, host_after_clock=after)
    if proof["read_only"] != "on" or proof["isolation"] != "repeatable read":
        session.close()
        transaction.rollback()
        conn.close()
        raise ValueError("readonly_repeatable_snapshot_required")
    errors = C.clock_reasons(before, after, proof["db_wall_at_open"], db_begin=proof["snapshot_begin"])
    if errors:
        session.close()
        transaction.rollback()
        conn.close()
        raise ValueError("/".join(errors))
    return conn, transaction, session, proof


def _finish_snapshot_clock(session, proof):
    from sqlalchemy import text
    before = now()
    wall = session.execute(text("select clock_timestamp() as db_wall_at_close")).scalar_one()
    after = now()
    errors = C.clock_reasons(before, after, wall, db_begin=proof["snapshot_begin"])
    if wall < proof["db_wall_at_open"]:
        errors.append("database_clock_reversal")
    if errors:
        raise ValueError("/".join(errors))
    return {"host_before": before, "host_after": after, "db_wall_at_close": wall}


def first_snapshot(day, out):
    from sqlalchemy import text
    from horseracing_features.loader import Frames, load_frames
    ledger = []
    engine = _engine(day, ledger)
    conn, transaction, session, proof = _snapshot(engine)
    try:
        C.day_is_today(day, proof["snapshot_begin"])
        cutoff = max(proof["host_after_clock"], proof["db_wall_at_open"])+dt.timedelta(seconds=C.MARGIN_SECONDS)
        races = [dict(r) for r in session.execute(text(RACE_SQL), {"day": day, "cutoff": cutoff}).mappings()]
        targets, rejected = [], []
        for race in races:
            entries = [dict(r) for r in session.execute(text(ENTRY_SQL), {"rid": race["race_id"]}).mappings()]
            result_count = session.execute(text(RESULT_PRESENCE_SQL), {"rid": race["race_id"]}).scalar_one()
            try:
                if not race["race_id"].isdigit() or len(race["race_id"]) != 12:
                    raise ValueError("invalid_race_id")
                if C.status_reason(race) == "race_not_confirmed_prestart":
                    raise ValueError("race_not_confirmed_prestart")
                if type(result_count) is not int or result_count != 0:
                    raise ValueError("target_results_present_or_presence_unknown")
                C.field(entries)
                targets.append({"race": race, "entries": entries, "result_presence_count": result_count,
                                "static_digest": C.static_digest(race, entries)})
            except ValueError as exc:
                rejected.append({"race_id": race["race_id"], "reason": str(exc)})
        if not targets:
            finish = _finish_snapshot_clock(session, proof)
            publish(out/"first-snapshot.json", {"proof": proof, "clock_close": finish,
                                                 "targets": [], "rejected": rejected, "sql": ledger})
            return []
        frames = load_frames(session, end_date=day-dt.timedelta(days=1))
        if not pd.to_datetime(frames.races.race_date).lt(pd.Timestamp(day)).all():
            raise ValueError("history_frame_contains_today_or_future")
        historical_ids = set(frames.races.race_id)
        if not set(frames.race_results.race_id) <= historical_ids:
            raise ValueError("history_results_outside_prior_races")
        for target in targets:
            ids = {h for h, _ in C.field(target["entries"])}
            attrs = frames.horses.loc[frames.horses.horse_id.isin(ids), list(C.HORSE_ATTRIBUTES)]
            if set(attrs.horse_id) != ids or attrs.horse_id.duplicated().any():
                raise ValueError("target_horse_attributes_missing")
            target["horse_attributes"] = attrs.sort_values("horse_id").to_dict("records")
            target["static_digest"] = C.static_digest(target["race"], target["entries"], target["horse_attributes"])
        publish(out/"raw-target-sql-before-coercion.json", {
            "recipe": C.RECIPE, "proof": proof, "targets": targets, "rejected": rejected, "sql": ledger,
            "decimal_encoding": "C.encode exact numeric Decimal strings before DataFrame conversion",
            "numeric_conversion": "pandas.DataFrame.from_records(coerce_float=True), same contract as read_sql",
            "static_and_price_comparisons_use_original_sql_dicts": True,
            "new_fits": 0,
        })
        target_races = pd.DataFrame.from_records([r["race"] for r in targets], coerce_float=True)
        target_races["race_date"] = pd.to_datetime(target_races.race_date)
        target_entries = pd.DataFrame.from_records([e for r in targets for e in r["entries"]], coerce_float=True)
        combined = Frames(pd.concat([frames.races, target_races], ignore_index=True),
                          pd.concat([frames.race_horses, target_entries], ignore_index=True),
                          frames.race_results, frames.horses)
        receipts = {name: publish_frame(out/f"raw-{name}.parquet", getattr(combined, name))
                    for name in ("races", "race_horses", "race_results", "horses")}
        finish = _finish_snapshot_clock(session, proof)
        publish(out/"first-snapshot.json", {"proof": proof, "clock_close": finish, "targets": targets, "rejected": rejected,
                                             "raw_files": receipts, "sql": ledger,
                                             "historical_results_strictly_before": day.isoformat()})
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        conn.close()
        engine.dispose()
    return targets


def _frozen_frames(out):
    from horseracing_features.loader import Frames
    manifest = json.loads((out/"first-snapshot.json").read_text())
    values = {}
    for name, receipt in manifest["raw_files"].items():
        path = out/f"raw-{name}.parquet"
        if sha(path) != receipt["sha256"]:
            raise ValueError("raw_snapshot_changed")
        values[name] = pd.read_parquet(path)
    return Frames(**values)


def display_heads(ids, win, fixed_stage):
    from horseracing_eval.stage_discount import StageDiscount
    from horseracing_training.predictor import assemble_predictions
    stage = StageDiscount(lambda2=fixed_stage["lambda2"], lambda3=fixed_stage["lambda3"],
                          n_races_l2=fixed_stage["n_stage2"], n_races_l3=fixed_stage["n_stage3"], fallback=False)
    heads = assemble_predictions(ids, win, eps=0., stage_discount=stage)
    return [{"horse_id": hid, "p_win": float(win[i]), "p_top2": heads[hid].top2,
             "p_top3": heads[hid].top3, "p_place": heads[hid].top2 if len(ids) <= 7 else heads[hid].top3}
            for i, hid in enumerate(ids)]


def infer_files(day, out, bundle_path, bundle_manifest, fixed_stage, targets, expected_bundle_sha):
    """DB is closed: consume only saved source tables and frozen artifact bodies."""
    from horseracing_features.builder import assemble_feature_matrix
    from horseracing_serving.mixture_model import load_mixture_bundle, predict_mixture, prepare_race_inputs, predict_base, average_for_profile
    from horseracing_serving.mixture_correction import build_correction_inputs, correct_member_predictions
    from horseracing_serving.mixture_serving import history_for, assert_history_matches_features
    frames = _frozen_frames(out)
    verify_model_mirror(out)
    race_ids = frozenset(r["race"]["race_id"] for r in targets)
    columns = bundle_manifest["feature_profile"]["full_columns"]
    matrix = assemble_feature_matrix(frames, start_date=day, end_date=day,
                                     wanted=frozenset(columns), target_race_ids=race_ids,
                                     use_materialized=False)
    matrix = matrix[["race_id", "horse_id", *columns]].copy()
    matrix["race_date"] = day.isoformat()
    matrix[list(C.WEIGHT_MASK)] = np.nan
    publish_frame(out/"features-preweight.parquet", matrix)
    raw_history = frames.race_horses[["race_id", "horse_id", "entry_status"]].merge(
        frames.races[["race_id", "race_date"]], on="race_id", validate="many_to_one")
    bundle = load_mixture_bundle(bundle_path, expected_sha256=expected_bundle_sha)
    if any(m.model.booster.params.get("num_threads") != 1 for m in bundle.members):
        raise ValueError("saved_member_thread_configuration_not_one")
    output = []
    for target in targets:
        rid = target["race"]["race_id"]
        rows, regime = prepare_race_inputs(matrix, rid, "preweight")
        history = history_for(rows, raw_history)
        assert_history_matches_features(rows, history)
        ids = rows.horse_id.tolist()
        if sorted(zip(ids, rows.horse_number.astype(int))) != C.field(target["entries"]):
            raise ValueError("feature_started_field_mismatch")
        prediction = predict_mixture(bundle, rid, matrix, history, regime="preweight")
        win = np.array([prediction.predictions[h].win for h in ids])
        heads = display_heads(ids, win, fixed_stage)
        C.validate_heads(heads)
        correction = build_correction_inputs(rows, history)
        members, corrected = [], []
        for member in bundle.members:
            base, encoded = predict_base(member.model, rows)
            values = np.array([base[h].win for h in ids])
            member_heads = correct_member_predictions(ids, values, correction, member.terms, member.coefficients)
            corrected.append(member_heads)
            encoded_receipt = publish_frame(out/f"encoded-{rid}-{member.id}.parquet", encoded)
            members.append({"member_id": member.id, "base_win": dict(zip(ids, values.tolist())),
                            "corrected_research_heads": {h: [member_heads[h].win, member_heads[h].top2, member_heads[h].top3] for h in ids},
                            "encoded_matrix": encoded_receipt})
        repeated = average_for_profile(bundle.manifest["profile"], corrected,
                                       [m["weight"] for m in bundle.manifest["members"]])
        if any(repeated[h].win != prediction.predictions[h].win for h in ids):
            raise ValueError("member_replay_mismatch")
        history_receipt = publish_frame(out/f"history-{rid}.parquet", history)
        for row in heads:
            row["horse_number"] = dict(C.field(target["entries"]))[row["horse_id"]]
        result = {"race_id": rid, "race_date": day.isoformat(), "computed_at": now(),
                  "regime": regime, "rows": heads, "members": members, "history": history_receipt,
                  "stage_discount": fixed_stage, "display_recipe": "original132_2026_preweight_fixed_lambda_eps0_research",
                  "member_head_mean_is_not_display_head": True, "audit": prediction.audit,
                  "native_prediction_calls": 12, "new_fits": 0}
        publish(out/f"prediction-{rid}.json", result)
        output.append(result)
    payload = {"recipe": C.RECIPE, "predictions": output, "native_prediction_calls": 12*len(output),
               "new_model_fits": 0, "new_calibrator_fits": 0, "new_lambda_fits": 0}
    receipt = publish(out/"predictions.json", payload)
    ready = now()
    publish(out/"ready.json", {"forecast_ready": ready, "prediction_file": receipt,
                              "raw_input_snapshot": sha(out/"first-snapshot.json")})
    return ready


def second_snapshot(day, out, ready, targets):
    from sqlalchemy import text
    ledger = []
    engine = _engine(day, ledger)
    conn, transaction, session, proof = _snapshot(engine)
    records = []
    try:
        C.day_is_today(day, proof["snapshot_begin"])
        if ready > proof["db_wall_at_open"]:
            raise ValueError("second_snapshot_before_forecast_ready")
        for target in targets:
            rid = target["race"]["race_id"]
            stmt = "select "+",".join(RACE_COLUMNS)+" from races where race_id=:rid"
            current = session.execute(text(stmt), {"rid": rid}).mappings().one_or_none()
            entries = [dict(r) for r in session.execute(text(ENTRY_SQL), {"rid": rid}).mappings()]
            provenance = [dict(r) for r in session.execute(text(PROV_SQL), {"rid": rid}).mappings()]
            result_count = session.execute(text(RESULT_PRESENCE_SQL), {"rid": rid}).scalar_one()
            ids = [h for h, _ in C.field(target["entries"])]
            attrs = [dict(r) for r in session.execute(text(HORSE_ATTRIBUTES_SQL), {"horse_ids": ids}).mappings()]
            records.append({"race_id": rid, "race": None if current is None else dict(current),
                            "entries": entries, "provenance": provenance, "result_presence_count": result_count,
                            "horse_attributes": attrs})
        close_clock = _finish_snapshot_clock(session, proof)
        read_finished = now()
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        conn.close()
        engine.dispose()
    publish(out/"second-snapshot.json", {"proof": proof, "clock_close": close_clock, "read_finished_at": read_finished,
                                         "records": records, "sql": ledger})
    decisions = []
    by_id = {t["race"]["race_id"]: t for t in targets}
    for rec in records:
        target = by_id[rec["race_id"]]
        at = now()
        reasons = (["race_missing"] if rec["race"] is None else C.decision_reasons(
            target["race"], target["entries"], rec["race"], rec["entries"], rec["provenance"],
            ready=ready, decision=at, result_presence_count=rec["result_presence_count"],
            first_horse_attributes=target["horse_attributes"], horse_attributes=rec["horse_attributes"]))
        decision = {"recipe": C.RECIPE, "race_id": rec["race_id"], "decision_at": at,
                    "forecast_ready": ready, "pre_durable_eligible": not reasons, "reasons": reasons,
                    "quote_snapshot_sha256": sha(out/"second-snapshot.json"),
                    "prediction_sha256": sha(out/f"prediction-{rec['race_id']}.json"),
                    "all_material_known_at_decision": not reasons,
                    "result_presence_count": rec["result_presence_count"],
                    "race_status_unknown": rec["race"] is None or rec["race"].get("race_status") in (None, "", "unknown"),
                    "pool_observation_gap_seconds": (None if rec["race"] is None or rec["race"]["win_odds_observed_at"] is None or rec["race"]["place_odds_observed_at"] is None else abs((rec["race"]["win_odds_observed_at"]-rec["race"]["place_odds_observed_at"]).total_seconds())),
                    "pool_official_gap_seconds": (None if rec["race"] is None or rec["race"]["win_odds_official_at"] is None or rec["race"]["place_odds_official_at"] is None else abs((rec["race"]["win_odds_official_at"]-rec["race"]["place_odds_official_at"]).total_seconds())),
                    "price_semantics": "two separately observed pools both available at the same decision, not one simultaneous HTTP quote",
                    "can_adopt": False}
        receipt = publish(out/f"decision-{rec['race_id']}.json", decision)
        completed = C.aware(receipt["completed_at"])
        if rec["race"] is not None and completed >= C.aware(rec["race"]["post_time"]):
            reasons = [*reasons, "preserved_after_post"]
        status = {"recipe": C.RECIPE, "race_id": rec["race_id"], "candidate_eligible_before_status_durable_check": not reasons,
                  "reasons": reasons, "decision_durable_receipt": receipt,
                  "final_admission_requires_completion_receipt": True}
        status_receipt = publish(out/f"decision-status-{rec['race_id']}.json", status)
        final = {"recipe": C.RECIPE, "race_id": rec["race_id"], "status_durable_receipt": status_receipt,
                 **C.completion_status(status, status_completed_at=status_receipt["completed_at"],
                                       post_time=None if rec["race"] is None else rec["race"]["post_time"])}
        final_receipt = publish(out/f"admission-completion-{rec['race_id']}.json", final)
        decisions.append({**final, "completion_receipt": final_receipt})
    return decisions


def parser():
    p = argparse.ArgumentParser(description="Local research capture; actual JST today only; no fetching or training")
    p.add_argument("--day", required=True, type=dt.date.fromisoformat)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--protocol", required=True, type=Path)
    return p


def main():
    args = parser().parse_args()
    C.day_is_today(args.day, now())
    protocol, bundle_path, bundle, fixed_stage, bindings = load_protocol(args.protocol, args.day)
    args.out.mkdir(parents=True, exist_ok=False)
    started = now()
    publish(args.out/"protocol.json", protocol)
    try:
        local_bundle = mirror_model_bodies(args.out, bundle_path, bundle, bindings)
        bundle, fixed_stage = local_recipe(args.out, local_bundle, args.day)
        targets = first_snapshot(args.day, args.out)
        decisions, ready = [], None
        if targets:
            ready = infer_files(args.day, args.out, local_bundle, bundle, fixed_stage, targets, bindings[bundle_path])
            verify_model_mirror(args.out)
            decisions = second_snapshot(args.day, args.out, ready, targets)
        verify_model_mirror(args.out)
        if any(sha(path) != expected for path, expected in bindings.items()):
            raise ValueError("frozen_binding_changed_during_capture")
        report = {"status": "CAPTURED", "recipe": C.RECIPE, "day": args.day.isoformat(),
                  "future_day_support": False, "started_at": started, "finished_at": now(),
                  "candidate_races": len(targets), "eligible_races": sum(x["eligible"] for x in decisions),
                  "forecast_ready": ready, "decisions": decisions,
                  "new_model_fits": 0, "new_calibrator_fits": 0, "new_lambda_fits": 0,
                  "database_writes": 0, "network_fetches": 0,
                  "results_values_read": False, "result_presence_count_read": True, "payout_values_read": False,
                  "old_snapshot_promoted": False, "can_adopt": False,
                  "race_status_unknown_policy": "diagnostic flag; exact zero target-result count and all timing/field guards required",
                  "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "threads": 1}}
        publish(args.out/"report.json", report)
        publish(args.out/"clock.json", {"actual_host_clocks": CLOCKS, "max_db_host_skew_seconds": C.MAX_CLOCK_SKEW_SECONDS})
        publish(args.out/"files-sha256.json", {str(p.relative_to(args.out)): sha(p) for p in sorted(args.out.rglob("*")) if p.is_file()})
        print(json.dumps(C.encode({k: report[k] for k in ("status", "recipe", "candidate_races", "eligible_races")})))
    except Exception as exc:
        publish(args.out/"failure.json", {"status": "FAIL", "error_type": type(exc).__name__,
                                          "message": str(exc), "at": now(), "new_fits": 0})
        raise


if __name__ == "__main__":
    main()
