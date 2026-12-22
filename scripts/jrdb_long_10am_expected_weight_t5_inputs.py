"""Verify official late-quote evidence and prepare frozen weight replay inputs."""

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from horseracing_eval.source_exclusive180 import MODEL_VERSIONS
from scripts import jrdb_expected_payout_score as replay
from scripts.jrdb_morning184 import common as C


S = replay.S
ART = C.ROOT / "artifacts"
OUT = ART / "sk-weight-surprise-t5-20261127"
SERVICE = ART / "source-exclusive180/service"
AUTO = ART / "jrdb-morning184/runs"
DAYS = ("2026-11-21", "2026-11-22", "2026-11-23")


def records(path, refs):
    d = S.read(path, "receipt_sha", refs=refs)
    marker = S.read(path.with_name("compute-receipt.committed.json"), "commit_sha", refs=refs)
    qref = d["official_win_place_snapshot"]
    qpath = path.with_name("official-win-place-odds.json")
    q = S.read(qpath, "quote_sha", expected=qref["file_sha"], refs=refs)
    for item in (d, marker, q):
        S._contract(item)
    rid, day, head = d["race_id"], d["race_date"], d["prediction_audit"]["head"]
    config_path = Path(d["model_config_snapshot_path"])
    assert config_path == path.with_name("model-config.snapshot.json")
    cfg = S.read(config_path, "activation_sha", expected=d["model_config_file_sha"], refs=refs)
    assert cfg["activation_sha"] == d["activation_sha"]
    assert d["kind"] == "SOURCE_EXCLUSIVE180_COMPUTE_RECEIPT_V1" and d["status"] == "PREPARED"
    assert marker["kind"] == "SOURCE_EXCLUSIVE180_COMMIT_V1" and marker["status"] == "COMMITTED"
    assert d["run_id"] == marker["run_id"] and d["race_id"] == marker["race_id"] == q["race_id"]
    assert marker["receipt_path"] == str(path) and marker["receipt_file_sha"] == S.sha(path)
    assert marker["receipt_sha"] == d["receipt_sha"] and qref["quote_sha"] == q["quote_sha"]
    assert marker["model_version"] == d["model_version"] == MODEL_VERSIONS[head]
    assert d["probabilities_normalized"] is False and d["legacy_model_fallback"] is False
    assert qref["status"] == "CAPTURED" and qref["path"] == str(qpath)
    assert q["kind"] == "win_place_odds" and q["source"] == "jra_official" and q["race_date"] == day
    post, observed, official, available, computed, committed = (
        S.aware(v) for v in (q["scheduled_post_at"], q["observed_at"], q["official_at"], qref["available_at"],
                             d["computed_at"], marker["committed_at"])
    )
    assert post == S.aware(d["projection_audit"]["post_times"][rid])
    assert official <= observed <= available <= computed <= committed < post
    predictions, field = S._field(d["predictions"]), S._field(d["field"])
    quote_field = S._field(q["rows"])
    active = {k: v for k, v in quote_field.items() if v["values"]["entry_status"] == "started"}
    assert set(predictions) == set(field) == set(active) and len(predictions) == marker["written"]
    for key, v in predictions.items():
        assert v["odds"] == active[key]["values"]["win_odds"] == field[key]["odds_used"]
        assert replay._number(v["odds"], 1) and replay._number(v["p_raw"], 0, 1)
    choices, times = [], []
    for body, digest in zip(d["official_receipts"], d["official_receipt_shas"], strict=True):
        S._contract(body)
        assert S.identity_sha(body) == digest and body["source"] == "jra_official"
        assert body["race_id"] == rid and body["race_date"] == day
        assert body["source_policy_sha256"] == d["policy_sha"]
        captured = S.aware(body["observed_at"])
        assert captured <= computed
        times.append(captured)
        if digest == q["win_odds_receipt_sha"]:
            assert body["kind"] == "odds" and captured == observed
        if body["kind"] != "changes":
            continue
        eligible = {
            k: v["values"] for k, v in S._field(body["rows"]).items()
            if v["values"].get("entry_status") == "started" and replay._number(v["values"].get("weight"), 1)
        }
        if eligible:
            assert captured == observed and body["body_sha256"] == q["body_sha256"]
            choices.append((captured, digest, eligible))
    assert q["win_odds_receipt_sha"] in d["official_receipt_shas"]
    offset = q["nominal_offset_minutes"]
    assert offset in (90, 15, 5)
    assert path.parent.name == q["event_key"]
    return {
        "day": day, "rid": rid, "head": head, "offset": offset, "event_key": q["event_key"],
        "post": post, "official": official, "observed": observed, "computed": computed, "committed": committed,
        "predictions": predictions, "weights": choices, "first_http": min(times), "receipt": d,
        "config": cfg, "path": str(path), "quote_path": str(qpath),
    }


def latest_snapshot(cutoff, field, candidates):
    compatible = [c for c in candidates if c[0] <= cutoff and set(c[2]) == set(field)]
    return max(compatible, key=lambda c: c[0]) if compatible else None


def entry_and_history(event, relevant_horses, refs):
    day, cfg = event["day"], event["config"]
    pin = cfg["entry_receipts"][day]
    entries = S.read(Path(pin["path"]), "receipt_sha", expected=pin["file_sha"], refs=refs)
    assert S.identity_sha(entries) == pin["semantic_sha"] == event["receipt"]["entry_receipt_sha"]
    assert S.aware(entries["observed_at"]) <= event["post"] - timedelta(minutes=5)
    entry = S._field([r for r in entries["native_rows"] if r["race_id"] == event["rid"]])
    history = Path(cfg["history_raw_path"])
    digest = S.sha(history)
    assert digest == cfg["history_raw_file_sha"] == refs.setdefault(str(history), digest)
    data = pd.read_parquet(history, columns=["race_date", "race_id", "horse_id", "weight"],
                           filters=[("horse_id", "in", sorted(relevant_horses))])
    data["race_date"] = pd.to_datetime(data.race_date)
    assert data.race_date.max() < pd.Timestamp(day)
    assert not data.duplicated(["race_id", "horse_id"]).any()
    return entry, data.loc[data.weight.gt(0)]


def settle(event, now, refs):
    day, rid = event["day"], event["rid"]
    settlement_paths = sorted((SERVICE / day / "automatic184").glob(
        f"results-{rid}-*/settlement-receipt.committed.json"
    ))
    assert settlement_paths
    expected = None
    field = event["predictions"]
    payout_rows = [
        {**v, "display_selected": v["p_raw"] * v["odds"] > 1.20, "payout_selected": False}
        for v in field.values()
    ]
    for path in settlement_paths:
        result = S._settlement(day, rid, path.parent, path.with_name("settlement-source.json"), path, now, refs)
        assert result["post"] == event["post"] and event["committed"] < result["observed_at"]
        assert result["source"]["entry_receipt_sha"] == event["receipt"]["entry_receipt_sha"]
        active = {
            k for k, v in S._field(result["labels"]).items()
            if v["result_status"] in {"finished", "stopped", "disqualified"}
        }
        assert set(field) == active
        paid, refund = replay._win_payout(result, {"paired": payout_rows})
        assert len(paid) == 1 and not (refund & {n for _, n in active})
        proof = result["label_sha"], paid, refund
        assert expected is None or expected == proof
        expected = proof
    return expected[1]


def value_stats(values):
    scale = np.asarray(values, dtype=float)
    if not len(scale):
        return None
    return {name: float(v) for name, v in zip(("min", "median", "max"), np.quantile(scale, (0, .5, 1)), strict=True)}


def source_timing(events, weights, refs):
    t15 = [e for e in events if e["offset"] == 15]
    measured = []
    for e in t15:
        cutoff = e["post"] - timedelta(minutes=15)
        all_sources = weights[e["day"], e["rid"]]
        saved = latest_snapshot(e["computed"], e["predictions"], all_sources)
        before = latest_snapshot(cutoff, e["predictions"], all_sources)
        start_path = AUTO / e["day"] / "events" / e["event_key"] / "start.json"
        result_path = start_path.with_name("result.json")
        start = S.read(start_path, "start_sha", refs=refs)
        result = S.read(result_path, "event_sha", refs=refs)
        assert result["start_file_sha"] == S.sha(start_path) and result["status"] == "NATIVE_REFRESH_COMMITTED"
        assert S.aware(start["started_at"]) == S.aware(result["started_at"]) >= cutoff
        assert result["receipt_path"] == e["path"]
        assert saved is not None and saved[0] == e["observed"]
        begin = S.aware(start["started_at"])
        measured.append({
            "race_id": e["rid"], "race_date": e["day"], "head": e["head"],
            "weight_at_original_cutoff": before is not None,
            "weight_at_execution": saved is not None,
            "scheduled_cutoff": cutoff.isoformat(), "event_started_at": begin.isoformat(),
            "weight_observed_at": e["observed"].isoformat(), "quote_official_at": e["official"].isoformat(),
            "event_start_after_cutoff_s": (begin - cutoff).total_seconds(),
            "first_http_after_event_start_s": (e["first_http"] - begin).total_seconds(),
            "weight_after_first_http_s": (e["observed"] - e["first_http"]).total_seconds(),
            "weight_after_cutoff_s": (e["observed"] - cutoff).total_seconds(),
            "requests_sent": result["requests_sent"],
        })
    return {
        "records": measured, "count": len(measured),
        "weight_by_planned_cutoff": sum(r["weight_at_original_cutoff"] for r in measured),
        "weight_before_actual_prediction": sum(r["weight_at_execution"] for r in measured),
        "by_day": dict(Counter(r["race_date"] for r in measured)),
        "timing_seconds": {name: value_stats([r[name] for r in measured]) for name in (
            "event_start_after_cutoff_s", "first_http_after_event_start_s", "weight_after_first_http_s", "weight_after_cutoff_s",
        )},
        "requests_sent": dict(Counter(str(r["requests_sent"]) for r in measured)),
        "finding": "The scheduler starts work at or after the nominal offset. The official weight in the archived receipt was collected "
                   "with the final win/place quote, downstream of the header and track pages. The timestamps do not show initial publication.",
    }


def main():
    refs = {}
    paths = sorted(p for d in DAYS for p in (SERVICE / d / "automatic184").glob(
        "prediction-*/compute-receipt.json"
    ) if p.with_name("compute-receipt.committed.json").is_file())
    events = [records(p, refs) for p in paths]
    weights = {}
    for e in events:
        weights.setdefault((e["day"], e["rid"]), []).extend(e["weights"])
    diagnosis = source_timing(events, weights, refs)
    t5 = [e for e in events if e["offset"] == 5]
    target_horses = {h for e in t5 for h, _ in e["predictions"]}
    rows, excluded, summaries = [], [], []
    now = datetime.now(UTC)
    for e in t5:
        day, rid, field = e["day"], e["rid"], e["predictions"]
        cutoff = e["post"] - timedelta(minutes=5)
        weight = latest_snapshot(cutoff, field, weights[day, rid])
        timing = {
            "race_date": day, "race_id": rid, "head": e["head"], "scheduled_post_at": e["post"].isoformat(),
            "nominal_cutoff": cutoff.isoformat(), "quote_official_at": e["official"].isoformat(),
            "quote_observed_at": e["observed"].isoformat(), "prediction_committed_at": e["committed"].isoformat(),
            "quote_lead_minutes": int((e["post"] - e["official"]).total_seconds() // 60),
            "exact_t5_quote": e["official"] == cutoff and e["observed"] <= cutoff,
        }
        if weight is None:
            excluded.append({**timing, "reason": "NO_FULL_OFFICIAL_WEIGHT_SNAPSHOT_AT_NOMINAL_CUTOFF"})
            continue
        try:
            paid = settle(e, now, refs)
        except (AssertionError, S.ScoreRefused) as err:
            excluded.append({**timing, "reason": str(err) or "OFFICIAL_SETTLEMENT_VALIDATION_FAILED"})
            continue
        entry, history = entry_and_history(e, target_horses, refs)
        captured, receipt_sha, actual = weight
        summaries.append({
            **timing, "weight_observed_at": captured.isoformat(), "weight_receipt_sha": receipt_sha,
            "quote_path": e["quote_path"], "compute_receipt": e["path"], "horse_count": len(field),
        })
        for key, prediction in field.items():
            h, number = key
            past = history.loc[history.horse_id.eq(h)].sort_values(["race_date", "race_id"], kind="stable")
            last = past.iloc[-1] if not past.empty else None
            assert key in entry and number == prediction["horse_number"]
            if last is None:
                previous_weight, days = np.nan, np.nan
            else:
                previous_weight = float(last.weight)
                days = (pd.Timestamp(day) - last.race_date).days
                assert days > 0
            rows.append({
                **timing, "year": int(day[:4]), "horse_id": h, "horse_number": number,
                "age": entry[key]["age"], "sex": entry[key]["sex"],
                "weight": actual[key]["weight"], "weight_diff": actual[key].get("weight_diff"),
                "weight_observed_at": captured.isoformat(), "odds": prediction["odds"],
                "current": prediction["p_raw"], "won": number in paid, "actual_return_yen": paid.get(number, 0),
                "previous_weight": previous_weight, "days_since_weight": days,
                "median_last3_weight": float(past.weight.tail(3).median()), "count_weight_starts": len(past),
                "previous_weight_date": last.race_date.date().isoformat() if last is not None else None,
            })

    loaded = pd.DataFrame(rows)
    assert len(loaded) and loaded.groupby(["race_date", "race_id"]).won.sum().eq(1).all()
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "replay-inputs.parquet"
    loaded.to_parquet(output, index=False)
    C.write(OUT / "report.json", C.seal({
        "state": "COMPLETED", "code": {"path": str(Path(__file__)), "sha256": C.file_sha(__file__)},
        "replay_inputs": {"path": str(output), "sha256": C.file_sha(output)},
        "t5_candidates": len(t5), "nominal_weight_and_official_result": len(summaries),
        "exact_t5_quote": sum(r["exact_t5_quote"] for r in summaries),
        "by_head": dict(Counter(r["head"] for r in summaries)), "races": summaries, "excluded": excluded,
        "t15_diagnosis": diagnosis, "physical_references": refs,
        "baseline_verification": "Committed full-field probability and odds revalidated against receipt, market record and JRA settlement."
                                 " No native model rerun is needed for the frozen-probability comparison.",
        "database_writes": 0, "requests_sent": 0, "new_fits": 0,
    }, "report_sha"), immutable=True)
    print(OUT / "report.json", len(summaries), dict(Counter(r["head"] for r in summaries)), flush=True)


if __name__ == "__main__":
    main()
