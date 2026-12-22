"""One fixed final look for a prospective all-seed ensemble confirmation.

Before the window closes this module reads neither capture records nor result DBs.
Pending-result checks expose coverage only; the fixed FINAL is independent of output_path.
"""
from __future__ import annotations

from collections import Counter
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .contract import JST, ROOT, load_registration, publish, read_json, sha, stages
from horseracing_db.enums import ResultStatus
from horseracing_eval.dataset import EvalRace, ScoringLabel, population_masks
from horseracing_eval.metrics import ece_equal_mass
from horseracing_eval.predictor import HorseEntry, RaceContext
from horseracing_eval.subgroups import horse_subgroup_labels, race_subgroup_labels, three_way

ARMS = ("control", "candidate")
HEADS = ("win", "top2", "top3")


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def aware(value):
    result = value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value))
    if result.tzinfo is None:
        raise ValueError("timezone_missing")
    return result.astimezone(dt.timezone.utc)


def window_end(reg):
    return dt.datetime.combine(dt.date.fromisoformat(reg["window"]["to"])+dt.timedelta(days=1),
        dt.time(), tzinfo=JST)


def bound_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("study_path_not_relative")
    path = ROOT/path
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("study_path_outside_workspace")
    return path.resolve()


def child_path(directory, name):
    name = Path(name)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("record_reference_escapes_directory")
    value = directory/name
    if value.is_symlink() or not value.resolve().is_relative_to(directory.resolve()):
        raise ValueError("record_reference_symlink_or_escape")
    return value


def validate_heads(rows, field):
    ids = [row["horse_id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(field):
        raise ValueError("partial_or_duplicate_prediction_field")
    by_id = {row["horse_id"]: row for row in rows}
    values = np.asarray([[by_id[horse][f"p_{head}"] for head in HEADS] for horse in field], float)
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 1+1e-10).any()
        or (values[:, 0] <= 0).any() or (np.diff(values, axis=1) < -1e-10).any()
        or not np.allclose(values.sum(axis=0), [min(k, len(field)) for k in (1, 2, 3)], rtol=0, atol=1e-8)):
        raise ValueError("invalid_prediction_probabilities")


def validate_pair(pair, reg, registration_sha):
    if pair.get("recipe") != "forecast_adoption_pair_v1" or pair.get("registration_sha256") != registration_sha:
        raise ValueError("wrong_pair_registration")
    day = dt.date.fromisoformat(pair["day"])
    if not reg["window"]["from"] <= str(day) <= reg["window"]["to"]:
        raise ValueError("pair_outside_registered_window")
    if not re.fullmatch(r"\d{12}", pair["race_id"]):
        raise ValueError("invalid_race_id")
    field = [horse["horse_id"] for horse in pair["started_field"]]
    if not field or len(field) != len(set(field)) or not all(isinstance(horse, str) and horse for horse in field):
        raise ValueError("ambiguous_started_field")
    binding = json.dumps(reg["source_and_artifact_sha256"], sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()
    if pair["source_binding_sha256"] != hashlib.sha256(binding).hexdigest():
        raise ValueError("pair_source_binding_changed")
    frozen_stages = stages(reg)
    for regime in ("preweight", "full"):
        observed = pair["stage_discount"][regime]
        for name in ("lambda2", "lambda3"):
            if float(observed[name]) != float(getattr(frozen_stages[regime], name)):
                raise ValueError("pair_stage_discount_changed")
        values = pair["regimes"][regime]
        if not re.fullmatch(r"[a-f0-9]{64}", values["input_sha256"]):
            raise ValueError("input_binding_missing")
        for arm in ARMS:
            output = values["arms"][arm]
            if any(output[key] != reg["arms"][arm][key] for key in ("model_version", "bundle_sha256")):
                raise ValueError("pair_model_identity_changed")
            if output["input_sha256"] != values["input_sha256"]:
                raise ValueError("arms_do_not_share_input")
            validate_heads(output["rows"], field)
            numbers = {horse["horse_id"]: horse["horse_number"] for horse in pair["started_field"]}
            if any(row["horse_number"] != numbers[row["horse_id"]] for row in output["rows"]):
                raise ValueError("prediction_horse_number_changed")


def load_pairs(reg, records_dir, registration_sha):
    """Select the earliest durable eligible completion; never select by outcomes or predictions."""
    selected, attempts, exclusions = {}, 0, Counter()
    bindings = {}
    for seal_path in sorted(Path(records_dir).rglob("seal-*.json")):
        if seal_path.is_symlink():
            raise ValueError("record_symlink")
        seal = read_json(seal_path)
        if seal.get("registration_sha256") != registration_sha:
            raise ValueError("seal_registration_changed")
        attempts += 1
        directory = seal_path.parent
        report_path = directory/"report.json"
        if not report_path.exists():
            exclusions["capture_report_missing"] += 1
            continue
        report = read_json(report_path)
        if report.get("registration_sha256") != registration_sha:
            raise ValueError("capture_report_registration_changed")
        if report.get("status") != "CAPTURED":
            exclusions["capture_report_not_completed"] += 1
            continue
        outer_receipt = report["seal_receipts"][seal["race_id"]]
        if outer_receipt["file"] != seal_path.name or outer_receipt["sha256"] != sha(seal_path):
            raise ValueError("seal_self_durability_receipt_changed")
        bindings[str(report_path)] = sha(report_path)
        completion_path = child_path(directory, seal["completion_file"])
        if sha(completion_path) != seal["completion_sha256"]:
            raise ValueError("completion_hash_changed")
        completion = read_json(completion_path)
        if completion.get("registration_sha256") != registration_sha:
            raise ValueError("completion_registration_changed")
        for key in ("day", "race_id"):
            if completion[key] != seal[key]:
                raise ValueError("seal_identity_changed")
        bindings[str(seal_path)] = sha(seal_path)
        bindings[str(completion_path)] = seal["completion_sha256"]
        if not seal["eligible"]:
            exclusions.update(seal.get("reasons", ["capture_ineligible"]))
            continue
        pair_path = child_path(directory, completion["pair_file"])
        status_path = child_path(directory, completion["status_file"])
        if sha(pair_path) != completion["pair_sha256"] or sha(status_path) != completion["status_sha256"]:
            raise ValueError("pair_or_status_hash_changed")
        pair, status = read_json(pair_path), read_json(status_path)
        validate_pair(pair, reg, registration_sha)
        for name in ("first-snapshot.json", "fresh-snapshot.json"):
            snapshot = child_path(directory, name)
            expected = pair[name.removesuffix(".json").replace("-", "_")+"_sha256"]
            if sha(snapshot) != expected:
                raise ValueError("capture_snapshot_changed")
            bindings[str(snapshot)] = expected
        for regime in ("preweight", "full"):
            for name in ("input", "history"):
                path = child_path(directory, pair["regimes"][regime][name+"_file"])
                expected = pair["regimes"][regime][name+"_sha256"]
                if sha(path) != expected:
                    raise ValueError("captured_input_or_history_changed")
                bindings[str(path)] = expected
        if any(pair[key] != completion[key] for key in ("day", "race_id")):
            raise ValueError("pair_completion_identity_changed")
        if status.get("registration_sha256") != registration_sha or status["pair_sha256"] != completion["pair_sha256"]:
            raise ValueError("status_binding_changed")
        if not completion["eligible"] or not status["eligible_before_completion"]:
            raise ValueError("eligible_seal_has_ineligible_inner_receipt")
        if completion["post_time"] != seal["post_time"] or status["post_time"] != completion["post_time"]:
            raise ValueError("record_post_time_changed")
        post = aware(seal["post_time"])
        ready, status_ready, completed, sealed = map(aware, [pair["forecast_ready_at"], status["ready_at"],
            completion["completed_at"], seal["completed_at"]])
        pair_completed = aware(status["pair_completed_at"])
        own_completion = aware(outer_receipt["completed_at"])
        margin = dt.timedelta(seconds=reg["capture"]["margin_seconds"])
        if not ready <= status_ready <= pair_completed <= completed <= sealed < post-margin:
            raise ValueError("pair_not_durably_completed_before_deadline")
        if own_completion < sealed:
            raise ValueError("seal_self_completion_precedes_inner_completion")
        if own_completion >= post-margin:
            exclusions["seal_itself_preserved_after_deadline"] += 1
            continue
        bindings[str(pair_path)] = completion["pair_sha256"]
        bindings[str(status_path)] = completion["status_sha256"]
        candidate = {"pair": pair, "completed_at": own_completion.isoformat(), "post_time": post.isoformat(),
            "completion_durable_at": sealed.isoformat(), "seal_durable_at": own_completion.isoformat(),
            "seal_path": str(seal_path), "pair_sha256": completion["pair_sha256"]}
        rid = pair["race_id"]
        key = (own_completion, str(seal_path))
        if rid not in selected or key < (aware(selected[rid]["completed_at"]), selected[rid]["seal_path"]):
            selected[rid] = candidate
    return selected, {"capture_attempts": attempts, "capture_exclusion_reasons": dict(exclusions),
        "selected_pairs": len(selected), "record_sha256": bindings}


def field_state(record, race, entries):
    pair = record["pair"]
    if race is None:
        return "EXCLUDED", "race_missing"
    if str(race["race_date"])[:10] != pair["day"]:
        return "EXCLUDED", "race_date_changed"
    if race.get("post_time") is None:
        return "PENDING", "current_post_missing"
    if aware(record["completed_at"]) >= aware(race["post_time"])-dt.timedelta(seconds=record.get("margin_seconds", 300)):
        return "EXCLUDED", "post_moved_before_completion_deadline"
    current = [row["horse_id"] for row in entries if row["entry_status"] == "started"]
    original = [row["horse_id"] for row in pair["started_field"]]
    if len(current) != len(set(current)) or set(current) != set(original):
        return "EXCLUDED", "started_field_changed"
    return "READY", None


def calendar_pending(planned, reg):
    cancelled = set(reg.get("official_cancelled_race_statuses", []))
    pending = []
    for row in planned:
        if row.get("race_status") in cancelled:
            continue
        if int(row["n_started"]) <= 0 or int(row["n_result_rows"]) < int(row["n_started"]):
            pending.append(row["race_id"])
    return pending


def fetch_evidence(reg, records, database_url, *, labels_allowed, before_labels):
    """Read-only RR snapshot; result values are queried only after all coverage checks pass."""
    from sqlalchemy import create_engine, text
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        raise ValueError("database_url_required_after_window")
    engine = create_engine(url, hide_parameters=True)
    keys = [{"race_id": rid, "horse_id": horse["horse_id"]}
        for rid, record in records.items() for horse in record["pair"]["started_field"]]
    params = {"start": reg["window"]["from"], "end": reg["window"]["to"], "ids": list(records),
        "keys": json.dumps(keys)}
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as connection:
            with connection.begin():
                connection.execute(text("SET TRANSACTION READ ONLY"))
                opening = dict(connection.execute(text("SELECT transaction_timestamp() AS snapshot_begin, clock_timestamp() AS db_wall, current_setting('transaction_read_only') AS read_only, current_setting('transaction_isolation') AS isolation")).mappings().one())
                if opening["read_only"] != "on" or opening["isolation"].lower() != "repeatable read":
                    raise ValueError("readonly_repeatable_read_proof_failed")
                if aware(opening["db_wall"]) < window_end(reg) or aware(opening["snapshot_begin"]) < window_end(reg):
                    return {"window_not_closed_on_database_clock": True, "opening": opening}
                races = [dict(row) for row in connection.execute(text("""
                    SELECT r.race_id, r.race_date, r.post_time, r.race_status,
                           count(h.horse_id) FILTER(WHERE h.entry_status='started') AS n_started,
                           count(o.horse_id) FILTER(WHERE h.entry_status='started') AS n_result_rows
                    FROM races r LEFT JOIN race_horses h ON h.race_id=r.race_id
                    LEFT JOIN race_results o ON o.race_id=h.race_id AND o.horse_id=h.horse_id
                    WHERE (r.race_date BETWEEN CAST(:start AS date) AND CAST(:end AS date)) OR r.race_id=ANY(:ids)
                    GROUP BY r.race_id, r.race_date, r.post_time, r.race_status ORDER BY r.race_date,r.race_id
                """), params).mappings()]
                planned = [row for row in races if reg["window"]["from"] <= str(row["race_date"]) <= reg["window"]["to"]]
                entries = [dict(row) for row in connection.execute(text("SELECT race_id,horse_id,entry_status,horse_number FROM race_horses WHERE race_id=ANY(:ids) ORDER BY race_id,horse_id"), params).mappings()]
                pending = calendar_pending(planned, reg)
                evidence = {"opening": opening, "planned_races": planned, "current_races": races,
                    "entries": entries, "calendar_pending_race_ids": pending, "results": [], "labels_read": False}
                captured_fraction = len(set(records)&{row["race_id"] for row in planned})/len(planned) if planned else 0.
                evidence["captured_race_fraction"] = captured_fraction
                if pending or not labels_allowed or captured_fraction < reg["coverage"]["minimum_race_fraction"]:
                    return evidence
                current = {row["race_id"]: row for row in races}
                ready = []
                potential_days, pending_metadata = set(), []
                for rid, record in records.items():
                    status, reason = field_state(record, current.get(rid), [row for row in entries if row["race_id"] == rid])
                    if status == "READY":
                        potential_days.add(record["pair"]["day"])
                        ready.extend({"race_id": rid, "horse_id": horse["horse_id"]} for horse in record["pair"]["started_field"])
                    elif status == "PENDING":
                        pending_metadata.append({"race_id": rid, "reason": reason})
                evidence["potential_eval_days"] = len(potential_days)
                evidence["pending_record_metadata"] = pending_metadata
                if pending_metadata or len(potential_days) < reg["window"]["min_eval_days"]:
                    return evidence
                params["keys"] = json.dumps(ready)
                # Claim the single outcome-dependent attempt before a result query can run.
                # A crash/network ambiguity after this point must not trigger a new snapshot.
                before_labels(evidence)
                evidence["results"] = [dict(row) for row in connection.execute(text("""
                    WITH target AS MATERIALIZED (
                        SELECT * FROM jsonb_to_recordset(CAST(:keys AS jsonb)) AS t(race_id text,horse_id text)
                    ) SELECT o.race_id,o.horse_id,o.result_status,o.finish_order FROM race_results o
                    JOIN target t ON t.race_id=o.race_id AND t.horse_id=o.horse_id
                    ORDER BY o.race_id,o.horse_id
                """), params).mappings()]
                evidence["labels_read"] = True
                return evidence
    finally:
        engine.dispose()


def build_frames(records, evidence):
    current = {row["race_id"]: row for row in evidence["current_races"]}
    entries = pd.DataFrame(evidence["entries"])
    result_rows = evidence["results"]
    frames, states = [], []
    for rid, record in sorted(records.items()):
        pair = record["pair"]
        selected_entries = [] if entries.empty else entries.loc[entries.race_id.eq(rid)].to_dict("records")
        state, reason = field_state(record, current.get(rid), selected_entries)
        if state != "READY":
            states.append({"race_id": rid, "day": pair["day"], "state": state, "reason": reason})
            continue
        ids = [horse["horse_id"] for horse in pair["started_field"]]
        observed = [row for row in result_rows if row["race_id"] == rid]
        if len(observed) != len(ids) or {row["horse_id"] for row in observed} != set(ids):
            states.append({"race_id": rid, "day": pair["day"], "state": "PENDING", "reason": "result_field_incomplete"})
            continue
        labels = []
        invalid = False
        for row in observed:
            if row["result_status"] not in ResultStatus.ALL:
                invalid = True
            elif row["result_status"] == ResultStatus.FINISHED:
                rank = row["finish_order"]
                if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank <= 0:
                    invalid = True
                else:
                    labels.append(ScoringLabel(row["horse_id"], int(rank == 1), int(rank <= 2), int(rank <= 3)))
        if invalid:
            states.append({"race_id": rid, "day": pair["day"], "state": "PENDING", "reason": "invalid_result_status_or_rank"})
            continue
        date = dt.date.fromisoformat(pair["day"])
        context = RaceContext(rid, date, tuple(HorseEntry(horse) for horse in ids))
        population = population_masks(EvalRace(context, tuple(labels), len(observed)))
        states.append({"race_id": rid, "day": pair["day"], "state": "COMPLETE",
            "eligible": population.eligible, "complete_results": population.complete_results,
            "n_winners": population.n_winners})
        for regime in ("preweight", "full"):
            for arm in ARMS:
                for prediction in pair["regimes"][regime]["arms"][arm]["rows"]:
                    horse = prediction["horse_id"]
                    frames.append({"race_id": rid, "race_date": date, "horse_id": horse,
                        "horse_number": prediction.get("horse_number"), "arm": arm, "regime": regime,
                        "eligible": population.eligible, "complete_results": population.complete_results,
                        **{f"p_{head}": float(prediction[f"p_{head}"]) for head in HEADS},
                        **{f"y_{head}": int(getattr(population, f"started_{head}")[horse]) for head in HEADS}})
    return pd.DataFrame(frames), states


def paired_interval(day_sums, day_counts, bootstrap):
    days = sorted(day_sums)
    numerator = np.asarray([day_sums[day] for day in days], float)
    denominator = np.asarray([day_counts[day] for day in days], float)
    if not len(days) or (denominator <= 0).any() or not np.isfinite(numerator).all():
        return {"point": None, "ci_low": None, "ci_high": None, "n_days": len(days)}
    point = float(numerator.sum()/denominator.sum())
    if len(days) < 2:
        return {"point": point, "ci_low": None, "ci_high": None, "n_days": len(days)}
    rng = np.random.default_rng(bootstrap["seed"])
    repetitions = []
    for start in range(0, bootstrap["b"], 128):
        count = min(128, bootstrap["b"]-start)
        draw = rng.multinomial(len(days), np.full(len(days), 1/len(days)), size=count)
        repetitions.extend(((draw@numerator)/(draw@denominator)).tolist())
    low, high = np.quantile(repetitions, [bootstrap["alpha"]/2, 1-bootstrap["alpha"]/2])
    return {"point": point, "ci_low": float(low), "ci_high": float(high), "n_days": len(days),
        "n_observations": int(denominator.sum()), "confidence": 1-bootstrap["alpha"]}


def arm_metrics(frame):
    complete = frame.loc[frame.complete_results]
    winners = frame.loc[frame.eligible & frame.y_win.eq(1)]
    heads = {}
    for head in HEADS:
        p, y = complete[f"p_{head}"].to_numpy(float), complete[f"y_{head}"].to_numpy(float)
        q = np.clip(p, 1e-15, 1-1e-15)
        heads[head] = {"logloss": float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()) if len(p) else None,
            "brier": float(np.square(p-y).mean()) if len(p) else None,
            "ece": ece_equal_mass(p, y, bins=10)["ece"] if len(p) else None, "n_rows": len(complete)}
    ranking = frame.loc[frame.eligible].sort_values(["race_id", "p_win", "horse_number", "horse_id"],
        ascending=[True, False, True, True], na_position="last", kind="stable")
    top1 = ranking.groupby("race_id").head(1)
    top3 = ranking.groupby("race_id").head(3)
    return {"n_races": int(frame.race_id.nunique()), "n_eligible_races": len(winners),
        "n_complete_races": int(complete.race_id.nunique()), "n_complete_rows": len(complete),
        "n_days": int(winners.race_date.nunique()), "winner_nll": float(-np.log(winners.p_win).mean()) if len(winners) else None,
        "heads": heads, "mean_ece": float(np.mean([value["ece"] for value in heads.values()])) if len(complete) else None,
        "ranking_descriptive": {"top1_win": float(top1.y_win.mean()) if len(top1) else None,
            "top1_top3": float(top1.y_top3.mean()) if len(top1) else None,
            "top3_winner_capture": float(top3.groupby("race_id").y_win.sum().mean()) if len(top3) else None}}


def paired_rows(frame, metric):
    if metric == "winner_nll":
        selected = frame.loc[frame.eligible & frame.y_win.eq(1)].copy()
        selected["loss"] = -np.log(selected.p_win)
    else:
        selected = frame.loc[frame.complete_results].copy()
        p = np.clip(selected.p_win.to_numpy(float), 1e-15, 1-1e-15)
        y = selected.y_win.to_numpy(float)
        selected["loss"] = -(y*np.log(p)+(1-y)*np.log1p(-p))
    keys = ["race_id", "race_date", "horse_id"]
    control = selected.loc[selected.arm.eq("control"), keys+["loss"]]
    candidate = selected.loc[selected.arm.eq("candidate"), keys+["loss"]]
    joined = control.merge(candidate, on=keys, validate="one_to_one", suffixes=("_control", "_candidate"))
    if len(joined) != len(control) or len(joined) != len(candidate):
        raise ValueError("paired_loss_population_changed")
    joined["difference"] = joined.loss_candidate-joined.loss_control
    return joined


def interval_for(frame, metric, bootstrap):
    joined = paired_rows(frame, metric)
    grouped = joined.groupby("race_date").difference.agg(["sum", "count"])
    return paired_interval(grouped["sum"].to_dict(), grouped["count"].to_dict(), bootstrap)


def subgroup_guards(frame, reg):
    cfg = reg["guards"]["subgroup_guard"]
    target_year = dt.date.fromisoformat(reg["window"]["to"]).year
    cases = {}
    for name in cfg["critical_subgroups"]:
        if name in ("canonical", "nk"):
            selected = frame.loc[[name in horse_subgroup_labels(horse, date.year, target_year=target_year)
                for horse, date in zip(frame.horse_id, frame.race_date, strict=True)]]
            metric = "horse_logloss"
            margin = cfg["non_inferior_margin_horse_logloss"]
        elif name == "recent_year_only":
            year_by_race = frame.groupby("race_id").race_date.first()
            has_nk = frame.groupby("race_id").horse_id.apply(lambda values: any(str(value).startswith("nk:") for value in values))
            ids = [rid for rid, date in year_by_race.items()
                if name in race_subgroup_labels(date.year, bool(has_nk[rid]), target_year=target_year)]
            selected = frame.loc[frame.race_id.isin(ids)]
            metric = "winner_nll"
            margin = cfg["non_inferior_margin_winner_nll"]
        else:
            cases[name] = {"status": "MISSING", "reason": "unsupported_registered_subgroup"}
            continue
        ci = interval_for(selected, metric, reg["bootstrap"])
        status = three_way(ci["ci_low"], ci["ci_high"], margin, point=ci["point"])
        cases[name] = {"status": status, "metric": metric, "margin": margin, "interval": ci,
            "target_year": target_year, "n_horse_rows_per_arm": int(len(selected)/2)}
    return {"passed": bool(cases) and all(case["status"] == "PASS" for case in cases.values()), "cases": cases}


def statistics(frame, reg):
    reports = {}
    for regime in ("preweight", "full"):
        chosen = frame.loc[frame.regime.eq(regime)]
        reports[regime] = {arm: arm_metrics(chosen.loc[chosen.arm.eq(arm)]) for arm in ARMS}
    primary = frame.loc[frame.regime.eq("preweight")]
    ci = interval_for(primary, "winner_nll", reg["bootstrap"])
    control, candidate = reports["preweight"]["control"], reports["preweight"]["candidate"]
    quality = {
        "top_noninferior": all(candidate["heads"][head]["logloss"]-control["heads"][head]["logloss"]
            <= reg["guards"]["top_noninferior"][head] for head in ("top2", "top3")),
        "calibration_noninferior": candidate["mean_ece"]-control["mean_ece"] <= reg["guards"]["calibration"]["noninferior_width"],
        "calibration_not_emergency": candidate["mean_ece"] < reg["guards"]["calibration"]["emergency_abs_ece"],
    }
    subgroup = subgroup_guards(primary, reg)
    days = []
    for (regime, arm, date), group in frame.groupby(["regime", "arm", "race_date"]):
        days.append({"regime": regime, "arm": arm, "date": str(date), "metrics": arm_metrics(group)})
    years = {str(year): {arm: arm_metrics(primary.loc[primary.race_date.map(lambda day: day.year).eq(year)&primary.arm.eq(arm)])
        for arm in ARMS} for year in sorted({day.year for day in primary.race_date})}
    primary_pass = ci["ci_high"] is not None and ci["ci_high"] < 0 and ci["point"] < 0
    return {"reports": reports, "primary_paired_interval": ci, "quality_guards": quality,
        "subgroup_guards": subgroup, "yearly_descriptive": years, "day_descriptive": days,
        "confirmation_passed": bool(primary_pass and all(quality.values()) and subgroup["passed"]),
        "single_seed_noise_transfer": False, "secondary_full_is_adoption_evidence": False}


def copy_final(final_path, output_path, registration_sha):
    result = read_json(final_path)
    if result.get("registration_sha256") != registration_sha:
        raise ValueError("final_registration_changed")
    for name, expected in result.get("evidence_sha256", {}).items():
        if sha(Path(name)) != expected:
            raise ValueError("final_evidence_changed")
    if output_path is not None:
        destination = Path(output_path)
        if destination.resolve() != final_path.resolve():
            if destination.exists():
                if read_json(destination) != result:
                    raise FileExistsError("final_output_copy_has_different_contents")
            else:
                publish(destination, result)
    return result


def evaluate(registration_path, records_dir, output_path, database_url=None):
    registration_path = Path(registration_path)
    reg = load_registration(registration_path)
    registration_sha = sha(registration_path)
    if utc_now() < window_end(reg):
        return {"status": "WAITING_FOR_WINDOW", "window": reg["window"], "registration_sha256": registration_sha,
            "result_database_connected": False, "records_read": False, "labels_read": False, "can_adopt": False}
    expected_records = bound_path(reg["records_root"])
    if Path(records_dir).resolve() != expected_records:
        raise ValueError("records_root_changed")
    final_path = bound_path(reg["final_receipt"])
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with final_path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final_path.exists():
            return copy_final(final_path, output_path, registration_sha)
        stops = [registration_path.parent/name for name in ("active-control-stop.json", "dependency-stop.json")
            if (registration_path.parent/name).exists()]
        if stops:
            result = {"kind": "forecast_adoption_fixed_final_v1",
                "status": "STOPPED_ACTIVE_CHANGE" if stops[0].name == "active-control-stop.json" else "STOPPED_FROZEN_DEPENDENCY_CHANGE",
                "registration_sha256": registration_sha, "completed_at": utc_now().isoformat(),
                "can_adopt": False, "active_changed": False, "single_final_look": True,
                "statistics": None, "evidence_sha256": {str(stop): sha(stop) for stop in stops}}
            publish(final_path, result)
            return copy_final(final_path, output_path, registration_sha)
        partial = final_path.parent/"evidence.json"
        attempt = final_path.parent/"final-attempt.json"
        if partial.exists() or attempt.exists():
            raise RuntimeError("unfinished_final_attempt_requires_review_without_new_result_reads")
        selected, capture = load_pairs(reg, expected_records, registration_sha)
        capture_days = len({record["pair"]["day"] for record in selected.values()})
        minimum = int(reg["window"]["min_eval_days"])
        def claim_attempt(metadata):
            publish(attempt, {"registration_sha256": registration_sha,
                "claimed_at": utc_now().isoformat(), "snapshot_opening": metadata.get("opening"),
                "record_sha256": capture["record_sha256"], "result_query_not_yet_started_at_marker_write": True,
                "query_may_have_run_if_incomplete": True, "retry_without_manual_review": False})

        evidence = fetch_evidence(reg, selected, database_url,
            labels_allowed=capture_days >= minimum, before_labels=claim_attempt)
        if evidence.get("window_not_closed_on_database_clock"):
            return {"status": "WAITING_FOR_WINDOW", "labels_read": False, "can_adopt": False}
        planned = evidence["planned_races"]
        coverage = {**capture, "planned_races": len(planned), "planned_days": len({str(row["race_date"]) for row in planned}),
            "selected_capture_days": capture_days, "uncaptured_race_ids": sorted({row["race_id"] for row in planned}-set(selected)),
            "calendar_pending_race_ids": evidence["calendar_pending_race_ids"],
            "captured_race_fraction": evidence["captured_race_fraction"],
            "minimum_race_fraction": reg["coverage"]["minimum_race_fraction"]}
        if evidence["labels_read"]:
            if not attempt.exists():
                raise ValueError("result_values_returned_without_final_attempt_claim")
            # Preserve the exact snapshot BEFORE any model-performance computation.
            publish(partial, {"registration_sha256": registration_sha, "snapshot": evidence,
                "record_sha256": capture["record_sha256"]})
        if capture_days < minimum or coverage["captured_race_fraction"] < coverage["minimum_race_fraction"]:
            result = {"status": "INSUFFICIENT_COVERAGE", "coverage": coverage, "statistics": None,
                "reason": "capture_days_or_race_fraction_below_registered_minimum", "labels_read": False}
        elif evidence["calendar_pending_race_ids"] or evidence.get("pending_record_metadata"):
            return {"status": "WAITING_RESULTS", "coverage": coverage, "statistics": None,
                "pending_record_metadata": evidence.get("pending_record_metadata", []),
                "labels_read": False, "can_adopt": False}
        elif evidence.get("potential_eval_days", capture_days) < minimum:
            result = {"status": "INSUFFICIENT_COVERAGE", "coverage": coverage, "statistics": None,
                "reason": "current_field_exclusions_leave_too_few_possible_evaluation_days", "labels_read": False}
        else:
            frame, states = build_frames(selected, evidence)
            pending = [row for row in states if row["state"] == "PENDING"]
            if pending:
                return {"status": "RESULT_EVIDENCE_INCOMPLETE_REVIEW_REQUIRED", "coverage": coverage,
                    "pending_records": pending, "statistics": None, "can_adopt": False,
                    "requires_attention": True, "new_result_snapshot_requires_manual_review": True}
            eligible_days = len({row["day"] for row in states if row["state"] == "COMPLETE" and row["eligible"]})
            coverage["actual_evaluated_days"] = eligible_days
            if eligible_days < minimum:
                result = {"status": "INSUFFICIENT_COVERAGE", "coverage": coverage, "race_states": states,
                    "statistics": None, "reason": "fewer_than_registered_minimum_actual_evaluation_days"}
            else:
                values = statistics(frame, reg)
                result = {"status": "PROMOTION_REVIEW_REQUIRED" if values["confirmation_passed"] else "CONFIRMATION_NOT_PROVEN",
                    "coverage": coverage, "race_states": states, "statistics": values,
                    "promotion_gates": {"historical_3y_5y_assurance": "NOT_EVALUATED",
                        "actual_serving_lambda_assurance": "NOT_EVALUATED", "normal_promotion": "NOT_EXECUTED",
                        "all_jra_schedule_completeness_attestation": "NOT_PROVIDED"}}
        if not partial.exists():
            # A no-label insufficient-coverage FINAL still retains its metadata evidence.
            publish(partial, {"registration_sha256": registration_sha, "snapshot": evidence,
                "record_sha256": capture["record_sha256"]})
        if load_registration(registration_path) != reg:
            raise ValueError("registration_changed_during_final")
        for name, expected in capture["record_sha256"].items():
            if sha(name) != expected:
                raise ValueError("capture_record_changed_during_final")
        result.update({"kind": "forecast_adoption_fixed_final_v1", "registration_sha256": registration_sha,
            "completed_at": utc_now().isoformat(), "window": reg["window"], "can_adopt": False,
            "active_changed": False, "single_final_look": True, "window_extended": False,
            "evidence_sha256": {str(partial): sha(partial), **capture["record_sha256"]}})
        if attempt.exists():
            result["evidence_sha256"][str(attempt)] = sha(attempt)
        publish(final_path, result)
        return copy_final(final_path, output_path, registration_sha)
