"""Score only the presealed shadow-forward cohort from one independently audited DB asof.
No DB/HTTP/native calls, feature rebuild, fit, income selector or prior retrospective merge.
"""

# ruff: noqa: E402
from __future__ import annotations
import os

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import features as F

ROOT = F.ROOT
CAP = F.CAP
DB = "artifacts/highhit-forward-db-refresh-20261108/coordinator-private/run-third"
DB_AUDIT = (
    "artifacts/highhit-forward-db-refresh-independent-20261108/run-third/audit.json"
)
DB_AUDIT_SHA = "c1a223b06817d06ee5c173ebf4817f078ec9db73f06593e10ee530f1565ce6b3"
NATIVE = "artifacts/highhit-corner-container-replay-20261108/coordinator-private/native-first"
FORWARD = "artifacts/highhit-corner-container-replay-20261108/coordinator-private/quality-forward-registration-first"
OBS = "artifacts/highhit-corner-container-replay-20261108/coordinator-private/post-prediction-observation-first"
FORWARD_AUDIT = (
    "artifacts/highhit-corner-container-independent-20261108/forward-first/audit.json"
)
FORWARD_AUDIT_SHA = "ceb58412d4a7e018dc157272c14b51038b237c85458262830024aa01072757a3"
QUALITY_SOURCE = (
    "scripts/roi_explore/highhit_member_disagreement_20261108/evaluation.py"
)
QUALITY_SOURCE_SHA = "e2bccbc44b78315083131e04da5cf56a859a682ac0a97e0f21f093bd60e6ab74"
OUTPUT = "artifacts/highhit-corner-container-replay-20261108/coordinator-private/quality-forward-first"
IDENTITY = ["race_id", "race_date", "horse_id", "horse_number", "n"]
HEADS = ("win", "top2", "top3")
METRICS = (
    "winner_nll",
    "win_binary_logloss",
    "win_brier",
    "win_ece20",
    "top2_binary_logloss",
    "top2_brier",
    "top3_binary_logloss",
    "top3_brier",
)
PINNED = {
    DB
    + "/summary.json": "fb50be1aca7b4c473f2d2fdabb9c982499cc63735a346a399df744ff8a66ef13",
    DB
    + "/outcomes.parquet": "18175771bce24bbf7a8c007e4a2f22044d0ef844f0c4f1633db29b6f2003b7e0",
    NATIVE
    + "/predictions.json": "fcc9e7fc5a7ec139cee40a4457ace93f2b248b14c63b7c4187ef8f4e8381f2b8",
    NATIVE
    + "/forecast-seal.json": "4c40f065202d9783add1c9c12489a65c5f978b0e6fdea006d027b22c04ac522e",
    FORWARD
    + "/registration-body.json": "07ad31c7796ca2095fe507f493250dd54c371f565f7a0b5e14840fc278b44b5a",
    CAP
    + "/files-sha256.json": "3376a2d9c02b5fac1537b6c225c5d95daf26a8f30aebe3ee0937e6e78ff1404c",
}


def require(value, label):
    if not bool(value):
        raise ValueError(label)


def load(name):
    return json.loads((ROOT / name).read_text())


def clock(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("aware-snapshot-clock-required")
    return parsed.astimezone(timezone.utc)


def field(rows):
    return Counter((r["horse_id"], r["horse_number"], r["entry_status"]) for r in rows)


def latest_status_flags(raw):
    current = raw.get("current_race") or {}
    queried = "race_status" in current
    status = current.get("race_status")
    placeholder = queried and (
        status is None
        or isinstance(status, str)
        and status.strip().lower() in ["", "unknown"]
    )
    return queried, placeholder


def additional_forward_guard(
    rid, raw, registered_entries, registered_posts, ready, registered_at, asof_clocks
):
    """Apply candidate-time guards before using any projected teacher for this race."""
    current = raw.get("current_race")
    if current is None:
        return "pending", "current_race_missing", None
    if (
        current.get("race_id") != rid
        or str(current.get("race_date"))[:10] != "2026-11-08"
    ):
        return "excluded", "current_race_identity_or_date_changed", None
    require("race_status" in current, "latest_race_status_not_queried_is_not_NULL")
    try:
        post = clock(current.get("post_time"))
    except (TypeError, ValueError):
        return "pending", "latest_current_post_missing_or_invalid", None
    if post <= max(ready, registered_at):
        return (
            "excluded",
            "latest_current_post_not_after_forecast_and_registration_completion",
            post,
        )
    boundary = max([post, *registered_posts])
    if min(asof_clocks) <= boundary:
        return (
            "pending",
            "snapshot_not_strictly_after_all_registered_and_current_posts",
            post,
        )
    if not raw.get("post_guard_passed") or not raw.get("results_queried"):
        return "pending", "DB_snapshot_result_query_not_permitted_or_not_issued", post
    status = current["race_status"]
    if status is not None and not isinstance(status, str):
        return "pending", "latest_race_status_invalid_type", post
    if str(status).strip().lower() in {"cancelled", "canceled", "abandoned", "void"}:
        return "excluded", "latest_race_cancelled_or_abandoned", post
    entries = raw["entries"]
    if (
        field(entries) != field(registered_entries)
        or len({r["horse_id"] for r in entries}) != len(entries)
        or len({r["horse_number"] for r in entries}) != len(entries)
    ):
        return "excluded", "latest_full_ID_number_status_field_changed", post
    return None, None, post


def snapshot_clocks(raw, registration_completed):
    require(
        raw["database_writes"] == raw["network_fetches"] == 0,
        "read_only_saved_DB_scope",
    )
    opening, closing = raw["opening"], raw["closing"]
    require(
        opening["snapshot_begin"] == closing["snapshot_begin"],
        "same_saved_snapshot_transaction",
    )
    values = []
    for proof, before, after in [
        (opening, raw["host_before"], raw["host_after"]),
        (closing, raw["close_host_before"], raw["close_host_after"]),
    ]:
        before, after, wall = clock(before), clock(after), clock(proof["db_wall"])
        require(
            proof["read_only"] == "on"
            and proof["isolation"].lower() == "repeatable read"
            and before <= after
            and before.timestamp() - 5 <= wall.timestamp() <= after.timestamp() + 5
            and clock(proof["snapshot_begin"]).timestamp() <= wall.timestamp() + 5,
            "saved_DB_host_clock_consistency",
        )
        values.extend([before, after, wall, clock(proof["snapshot_begin"])])
    require(
        min(values) > registration_completed,
        "new_snapshot_must_follow_durable_forward_registration",
    )
    return values


def quality_function():
    tree = ast.parse((ROOT / QUALITY_SOURCE).read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "quality"
    )
    declared = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "QUALITY_METRICS" for t in n.targets
        )
    )
    require(ast.literal_eval(declared) == METRICS, "same_fixed_eight_quality_metrics")
    namespace = {
        "np": np,
        "QUALITY_METRICS": METRICS,
        "__name__": "same_frozen_quality_AST_only",
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), QUALITY_SOURCE, "exec"),
        namespace,
    )
    return namespace["quality"], hashlib.sha256(
        ast.dump(function, include_attributes=False).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    spec = importlib.util.spec_from_file_location(
        "corner_forward_quality_runtime", ROOT / F.RUNTIME
    )
    runtime = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = runtime
    spec.loader.exec_module(runtime)
    protocol_sha = runtime.sha(args.protocol)
    p = json.loads(args.protocol.read_text())
    bindings = p["inputs_and_source_sha256"]
    require(
        set(p) == {"recipe", "inputs_and_source_sha256", "runtime_path", "output_root"}
        and p["recipe"] == "highhit_corner_registered_forward_quality_v1"
        and p["output_root"] == OUTPUT,
        "fixed_forward_quality_only_protocol",
    )
    require(sys.flags.dont_write_bytecode, "python_minus_B_required")
    required = [
        str(Path(__file__).resolve().relative_to(ROOT)),
        str(Path(F.__file__).resolve().relative_to(ROOT)),
        F.RUNTIME,
        QUALITY_SOURCE,
        DB_AUDIT,
        FORWARD_AUDIT,
        DB + "/raw-outcome-evidence.json",
        DB + "/outcomes.parquet",
        DB + "/summary.json",
        DB + "/files-sha256.json",
        CAP + "/files-sha256.json",
        CAP + "/predictions.json",
        NATIVE + "/predictions.json",
        NATIVE + "/forecast-seal.json",
        FORWARD + "/registration-body.json",
        FORWARD + "/registration-receipt.json",
        FORWARD + "/completion-check.json",
        OBS + "/raw-price-snapshot.json",
    ]
    require(
        all(n in bindings and runtime.sha(ROOT / n) == bindings[n] for n in required),
        "all_forward_quality_inputs_bound",
    )
    require(
        bindings[DB_AUDIT] == DB_AUDIT_SHA
        and bindings[FORWARD_AUDIT] == FORWARD_AUDIT_SHA
        and bindings[QUALITY_SOURCE] == QUALITY_SOURCE_SHA,
        "third_DB_and_registration_independently_audited",
    )
    require(
        all(bindings.get(n) == v for n, v in PINNED.items()),
        "fixed_registered_original_restored_and_third_asof",
    )
    require(
        load(DB_AUDIT)["status"] == "PASS_INDEPENDENT_SAVED_DB_REFRESH_ACCOUNTING"
        and load(DB_AUDIT)["all_bound_inputs_before_after_equal"] is True,
        "third_DB_independent_audit_PASS",
    )
    require(
        load(FORWARD_AUDIT)["usable_shadow_quality_registration"] is True,
        "independent_shadow_registration_PASS",
    )
    manifest = load(DB + "/files-sha256.json")
    require(
        all(
            bindings.get(DB + "/" + name) == digest for name, digest in manifest.items()
        ),
        "third_DB_entire_manifest_bound",
    )
    require(
        load(DB + "/summary.json")["raw_evidence_sha256"]
        == bindings[DB + "/raw-outcome-evidence.json"]
        and load(CAP + "/files-sha256.json")["predictions.json"]
        == bindings[CAP + "/predictions.json"]
        and load(NATIVE + "/forecast-seal.json")["predictions_sha256"]
        == bindings[NATIVE + "/predictions.json"],
        "saved_snapshot_prediction_envelopes",
    )
    before = runtime.verify(p)
    forward = load(FORWARD + "/registration-body.json")
    receipt = load(FORWARD + "/registration-receipt.json")
    completion = load(FORWARD + "/completion-check.json")
    seal = load(NATIVE + "/forecast-seal.json")
    ready = clock(seal["forecast_ready"])
    registered_at = clock(completion["receipt_durable_completed_at"])
    require(
        completion["status"] == "SEALED_BEFORE_ALL_QUALIFIED_POSTS"
        and ready < registered_at
        and completion["registration_receipt_sha256"]
        == bindings[FORWARD + "/registration-receipt.json"]
        and receipt["registration_body_sha256"]
        == bindings[FORWARD + "/registration-body.json"],
        "immutable_completed_forward_registration",
    )
    qualified = {
        r["race_id"]: r
        for r in forward["dispositions"]
        if r["state"] == "QUALIFIED_SHADOW_QUALITY_ONLY"
    }
    paired = forward["paired_heads"]
    keys = {(r["race_id"], r["horse_id"]) for r in paired}
    require(
        len(qualified) == receipt["qualified_races"] == 15
        and len(keys) == len(paired) == receipt["paired_heads"] == 211
        and set(r["race_id"] for r in paired) == set(qualified),
        "fixed_all15_registered_races211_heads",
    )
    raw = load(DB + "/raw-outcome-evidence.json")
    clocks = snapshot_clocks(raw, registered_at)
    records = {r["race_id"]: r for r in raw["records"]}
    require(
        len(records) == len(raw["records"]) == 36 and set(qualified) <= set(records),
        "third_snapshot_contains_all_registered_races",
    )
    # Only the presealed 15 IDs enter the teacher table; the prior quality diagnostic is never loaded or merged.
    columns = IDENTITY + ["result_state", "result_reason", "y_win", "y_top2", "y_top3"]
    labels = pd.read_parquet(
        ROOT / DB / "outcomes.parquet",
        columns=columns,
        filters=[("race_id", "in", sorted(qualified))],
    )
    require(
        len(labels) == 211
        and set(zip(labels.race_id, labels.horse_id, strict=True)) == keys
        and not labels.duplicated(["race_id", "horse_id"]).any()
        and not labels.duplicated(["race_id", "horse_number"]).any()
        and labels.race_date.eq("2026-11-08").all(),
        "all_and_only_registered211_projected_teachers",
    )
    labels = labels.rename(
        columns={
            "result_state": "db_result_state",
            "result_reason": "db_result_reason",
            **{"y_" + h: "db_y_" + h for h in HEADS},
        }
    )
    original = {}
    restored = {}
    for source, result in [
        (CAP + "/predictions.json", original),
        (NATIVE + "/predictions.json", restored),
    ]:
        for packet in load(source)["predictions"]:
            if packet["race_id"] not in qualified:
                continue
            for row in packet["rows"]:
                key = (packet["race_id"], row["horse_id"])
                require(key not in result, "unique_registered_prediction_key")
                result[key] = row
        require(set(result) == keys, "registered_prediction_wholefield_keys")
    for arm, mapping in [("original", original), ("restored", restored)]:
        require(
            all(
                mapping[rid, hid]["horse_number"] == n
                for rid, hid, n in zip(
                    labels.race_id, labels.horse_id, labels.horse_number, strict=True
                )
            ),
            "registered_prediction_number_identity",
        )
        for head, total in zip(HEADS, [1, 2, 3], strict=True):
            col = "p_" + arm + ("" if head == "win" else "_" + head)
            labels[col] = [
                mapping[rid, hid]["p_" + head]
                for rid, hid in zip(labels.race_id, labels.horse_id, strict=True)
            ]
            values = labels[col].to_numpy(float)
            require(
                np.isfinite(values).all()
                and (values >= 0).all()
                and (values <= 1).all()
                and (head != "win" or (values > 0).all())
                and np.allclose(
                    labels.groupby("race_id")[col].sum(), total, rtol=0, atol=1e-8
                ),
                "registered_probability_domain_sum",
            )
        matrix = labels[
            ["p_" + arm, "p_" + arm + "_top2", "p_" + arm + "_top3"]
        ].to_numpy(float)
        require((np.diff(matrix, axis=1) >= -1e-10).all(), "registered_monotone_heads")
    for row in paired:
        key = (row["race_id"], row["horse_id"])
        require(
            row["horse_number"] == original[key]["horse_number"], "paired_body_number"
        )
        for arm, mapping in [("original", original), ("restored", restored)]:
            require(
                all(row[arm + "_p_" + h] == mapping[key]["p_" + h] for h in HEADS),
                "paired_body_frozen_probabilities",
            )
    registration_raw = load(OBS + "/raw-price-snapshot.json")
    all_entries = registration_raw["current_entries"]
    labels["result_state"] = pd.Series(index=labels.index, dtype=object)
    labels["result_reason"] = pd.Series(index=labels.index, dtype=object)
    labels["additional_forward_guard_passed"] = False
    for head in HEADS:
        labels["y_" + head] = np.nan
    ledger = []
    for rid, race in labels.groupby("race_id", sort=True):
        require(
            race.n.nunique() == 1
            and int(race.n.iloc[0]) == len(race)
            and race.db_result_state.nunique() == 1
            and race.db_result_state.isin(["settled", "pending", "excluded"]).all(),
            "wholefield_registered_DB_state",
        )
        saved_entries = [r for r in all_entries if r["race_id"] == rid]
        posts = [clock(v) for v in qualified[rid]["all_saved_current_posts"]]
        require(
            len(posts) == 3 and min(posts) > registered_at,
            "registered_three_posts_after_durable_completion",
        )
        state, reason, current_post = additional_forward_guard(
            rid, records[rid], saved_entries, posts, ready, registered_at, clocks
        )
        guard_passed = state is None
        if guard_passed:
            state = str(race.db_result_state.iloc[0])
            reason = race.db_result_reason.iloc[0]
        index = race.index
        labels.loc[index, "result_state"] = state
        labels.loc[index, "result_reason"] = reason
        labels.loc[index, "additional_forward_guard_passed"] = guard_passed
        for head in HEADS:
            labels.loc[index, "y_" + head] = (
                race["db_y_" + head] if state == "settled" else np.nan
            )
        queried, placeholder = latest_status_flags(records[rid])
        ledger.append(
            {
                "race_id": rid,
                "registered_heads": len(race),
                "db_result_state": str(race.db_result_state.iloc[0]),
                "result_state": state,
                "result_reason": None if pd.isna(reason) else reason,
                "additional_forward_guard_passed": guard_passed,
                "latest_current_post": None
                if current_post is None
                else current_post.isoformat(),
                "forecast_ready": ready.isoformat(),
                "registration_receipt_completed": registered_at.isoformat(),
                "latest_status_queried": queried,
                "latest_status_is_placeholder": placeholder,
            }
        )
    complete = labels[labels.result_state.eq("settled")].copy()
    require(
        labels.loc[~labels.result_state.eq("settled"), ["y_" + h for h in HEADS]]
        .isna()
        .all()
        .all(),
        "all_hold_excluded_unknown_labels_remain_null",
    )
    for head, total in zip(HEADS, [1, 2, 3], strict=True):
        require(
            complete["y_" + head].isin([0, 1]).all()
            and complete.groupby("race_id")["y_" + head].sum().eq(total).all(),
            "complete_registered_binary_wholefield_labels",
        )
    require(
        (
            np.diff(complete[["y_" + h for h in HEADS]].to_numpy(float), axis=1) >= 0
        ).all(),
        "complete_registered_nested_targets",
    )
    quality, ast_sha = quality_function()
    points = {a: quality(complete, a) for a in ["original", "restored"]}
    deltas = {
        m: None
        if points["original"][m] is None
        else points["restored"][m] - points["original"][m]
        for m in METRICS
    }
    out = ROOT / OUTPUT
    out.mkdir(parents=True, exist_ok=False)
    F.fsync_dir(out.parent)
    F.save_frame(out / "registered-all211-label-state-predictions.parquet", labels)
    F.save(out / "race-ledger.json", ledger)
    F.save(
        out / "summary.json",
        {
            "status": "DESCRIPTIVE_REGISTERED_FORWARD_SHADOW_QUALITY_ONE_DAY",
            "source_protocol_sha256": protocol_sha,
            "asof_DB_utc": raw["opening"]["snapshot_begin"],
            "forecast_ready": ready.isoformat(),
            "registration_completed": registered_at.isoformat(),
            "fixed_registered_races": 15,
            "fixed_registered_heads": 211,
            "scored_registered_races": int(complete.race_id.nunique()),
            "scored_registered_heads": len(complete),
            "state_counts": dict(Counter(r["result_state"] for r in ledger)),
            "DB_state_counts_for_registered_only": dict(
                Counter(r["db_result_state"] for r in ledger)
            ),
            "quality": points,
            "restored_minus_original": deltas,
            "quality_source_sha256": QUALITY_SOURCE_SHA,
            "quality_function_AST_sha256": ast_sha,
            "third_DB_independent_audit_sha256": DB_AUDIT_SHA,
            "prior12_retrospective_diagnostic_read_or_merged": False,
            "full_registration_retained_including_pending_excluded": True,
            "no_admission_or_payout_eligibility_filter": True,
            "confidence_intervals": None,
            "ROI_evaluated": False,
            "new_income_EV_selection": False,
            "performance_continuation_supported": False,
            "new_native_predictions": 0,
            "feature_builds": 0,
            "new_fits": 0,
            "new_DB_HTTP_calls": 0,
            "new_registered_saved_result_labels_read": True,
            "scope": "DB-internal presealed shadow-quality cohort; scheduled post/status metadata is not authenticated actual start; latest live context not rebuilt.",
            **F.FLAGS,
        },
    )
    require(runtime.sha(args.protocol) == protocol_sha, "protocol_unchanged")
    F.save(out / "runtime-before.json", before)
    F.save(out / "runtime-after.json", runtime.verify(p))
    F.save(
        out / "files-sha256.json",
        {f.name: runtime.sha(f) for f in sorted(out.iterdir()) if f.is_file()},
    )
    print(
        json.dumps(
            {
                "status": "SCORED_REGISTERED_FORWARD_SHADOW_QUALITY",
                "complete_races": int(complete.race_id.nunique()),
                "complete_heads": len(complete),
                "deltas": deltas,
                "ROI_evaluated": False,
                **F.FLAGS,
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        target = (
            ROOT
            / "artifacts/highhit-corner-container-replay-20261108/forward-quality-failure-first.json"
        )
        if not target.exists():
            F.save(
                target,
                {
                    "status": "STOP_FORWARD_QUALITY_FIRST_FAILURE_NO_AUTOMATIC_RETRY",
                    "error_class": type(error).__name__,
                    "retry_count": 0,
                    "new_fits": 0,
                    **F.FLAGS,
                },
            )
        raise
