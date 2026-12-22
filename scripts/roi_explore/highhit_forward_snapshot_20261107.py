"""Preserve still-future place quotes and prior predictions; never read results/payouts."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re

import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/highhit-forward-snapshot-20261107"
BUNDLE = ROOT / "artifacts/model_versions/mix-129-nj6/bundle.json"
DAY = "2026-11-07"
SQL = {
    "begin": "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY",
    "clock": "select transaction_timestamp() as snapshot_begin, current_setting('transaction_read_only') as read_only, current_setting('transaction_isolation') as isolation",
    "races": "select race_id,race_date,post_time,place_odds_observed_at,place_odds_official_at from races where race_date=%(day)s and post_time>%(begin)s+interval '300 seconds' order by post_time,race_id",
    "entries": "select race_id,horse_id,horse_number,entry_status,place_odds_low,place_odds_high,place_popularity,created_at,updated_at from race_horses where race_id=%(race_id)s and entry_status='started' order by horse_number,horse_id",
    "provenance": "select * from race_field_provenance where race_id=%(race_id)s and field_group='place_odds'",
    "runs": "select prediction_run_id,race_id,model_version,logic_version,computed_at,created_at,updated_at from prediction_runs where race_id=%(race_id)s and model_version='mix-129-nj6' and computed_at<=%(observed)s order by computed_at desc,prediction_run_id",
    "predictions": "select prediction_run_id,horse_id,win_prob,top2_prob,top3_prob,created_at,updated_at from race_predictions where prediction_run_id=%(run_id)s order by horse_id",
    "features": "select prediction_run_id,horse_id,feature_version,features,created_at,updated_at from feature_snapshots where prediction_run_id=%(run_id)s order by horse_id",
    "finish_clock": "select clock_timestamp() as snapshot_read_finished_at",
    "rollback": "ROLLBACK",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, default=str, allow_nan=False)
        f.write("\n")


def files():
    bundle = json.loads(BUNDLE.read_text())
    result = [Path(__file__), BUNDLE, ROOT / "scrape/src/horseracing_scrape/upsert.py",
              ROOT / "db/src/horseracing_db/models/provenance.py"]
    for member in bundle["members"]:
        for name, expected in member["files"].items():
            path = BUNDLE.parent / member["artifact_dir"] / name
            if sha(path) != expected:
                raise ValueError(f"Bundle member content mismatch: {path}")
            result.append(path)
    return result


def freeze():
    OUT.mkdir(parents=True, exist_ok=False)
    bundle = json.loads(BUNDLE.read_text())
    metadata = {}
    for m in bundle["members"]:
        path = BUNDLE.parent / m["artifact_dir"] / "metadata.json"
        metadata[m["id"]] = json.loads(path.read_text())
    protocol = {
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "day_jst": DAY, "minimum_seconds_until_post": 300,
        "purpose": "Preserve future material only; not strategy adoption or return scoring",
        "queries": SQL,
        "eligibility": [
            "race_date=2026-11-07; post_time>database snapshot_begin+300s; 12-digit race ID",
            "all current started horse IDs/numbers are unique and place low/high are valid",
            "place provenance observed_at and official_at bind exactly to race quote timestamps",
            "quote official_at<=observed_at<=snapshot_begin<post_time",
            "bundle and member artifacts match manifest SHA; all model/coefficient training before race_date",
            "latest complete mix-129-nj6 run computed<=quote observed_at with same full started field",
            "prediction and feature created_at/updated_at<=quote observed_at; all three heads valid",
            "run logic_version binds current bundle SHA prefix; all-head sums 1/2/3 and monotonicity",
            "raw horse_number feature matches current number when provided; absent field is annotated",
            "snapshot_read_finished_at<post_time, otherwise preserved_after_post and ineligible",
            "binding gaps retained as eligible=false with explicit reasons",
        ],
        "model": {"bundle": bundle, "member_metadata": metadata},
        "inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files()},
        "forbidden_tables": ["race_results", "official_win_payouts", "exotic_odds"],
        "new_fits": 0, "database_writes": 0, "network_fetches": 0,
    }
    dump(OUT / "protocol.json", protocol)
    with (OUT / "source-before.py").open("xb") as f:
        f.write(Path(__file__).read_bytes())
    print(json.dumps({"status": "FROZEN_BEFORE_DATABASE_READ", "protocol_sha256": sha(OUT / "protocol.json")}))


def verify(protocol):
    for name, expected in protocol["inputs_and_source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Snapshot binding changed: {name}")


def run_reason(run, entries, pred, features, observed, bundle_sha):
    ids = {x["horse_id"] for x in entries}
    if len(pred) != len(ids) or {x["horse_id"] for x in pred} != ids:
        return "prediction_field_mismatch"
    if len(features) != len(ids) or {x["horse_id"] for x in features} != ids:
        return "feature_field_mismatch"
    for row in [run, *pred, *features]:
        if row["created_at"] > observed or row["updated_at"] > observed:
            return "prediction_or_feature_not_available_at_quote"
    numbers = {e["horse_id"]: e["horse_number"] for e in entries}
    for row in features:
        values = row.get("features", {})
        if not isinstance(values, dict):
            return "invalid_feature_payload"
        if "horse_number" in values and values["horse_number"] != numbers[row["horse_id"]]:
            return "snapshot_horse_number_mismatch"
    if f"mix=6:{bundle_sha[:12]}" not in run["logic_version"]:
        return "run_bundle_binding_missing"
    sums = [0., 0., 0.]
    for row in pred:
        values = [row[h] for h in ("win_prob", "top2_prob", "top3_prob")]
        if any(v is None or not v.is_finite() or v < 0 or v > 1 for v in values):
            return "invalid_probability"
        if not values[0] <= values[1] <= values[2]:
            return "nonmonotone_probability"
        sums = [x + float(y) for x, y in zip(sums, values)]
    if any(abs(x - k) > 1e-8 for x, k in zip(sums, [1, 2, 3])):
        return "probability_sum_mismatch"
    return None


def snapshot():
    protocol = json.loads((OUT / "protocol.json").read_text())
    verify(protocol)
    results = []
    bundle = protocol["model"]["bundle"]
    bundle_sha = protocol["inputs_and_source_sha256"][str(BUNDLE.relative_to(ROOT))]
    with psycopg.connect("postgresql://aiuma:aiuma@localhost:15432/horseracing", autocommit=True,
                         options="-c statement_timeout=20000", row_factory=dict_row) as c:
        c.execute(SQL["begin"])
        clock = c.execute(SQL["clock"]).fetchone()
        if clock["read_only"] != "on" or clock["isolation"] != "repeatable read":
            raise ValueError("Expected one repeatable-read READ ONLY snapshot")
        begin = clock["snapshot_begin"]
        races = c.execute(SQL["races"], {"day": DAY, "begin": begin}).fetchall()
        for race in races:
            rid = race["race_id"]
            entries = c.execute(SQL["entries"], {"race_id": rid}).fetchall()
            prov = c.execute(SQL["provenance"], {"race_id": rid}).fetchall()
            record = {"race": race, "started": entries, "place_provenance": prov,
                      "eligible": False, "reasons": [], "candidate_runs": [], "selected_run": None}
            reasons = record["reasons"]
            observed, official = race["place_odds_observed_at"], race["place_odds_official_at"]
            if not re.fullmatch(r"[0-9]{12}", rid):
                reasons.append("invalid_race_id")
            if len(entries) < 5 or len({e["horse_id"] for e in entries}) != len(entries):
                reasons.append("invalid_started_field")
            if any(e["horse_number"] is None for e in entries) or len({e["horse_number"] for e in entries}) != len(entries):
                reasons.append("invalid_horse_numbers")
            if any(e["place_odds_low"] is None or e["place_odds_high"] is None
                   or not e["place_odds_low"].is_finite() or not e["place_odds_high"].is_finite()
                   or e["place_odds_low"] <= 0 or e["place_odds_high"] < e["place_odds_low"] for e in entries):
                reasons.append("incomplete_place_prices")
            if observed is None or official is None or not official <= observed <= begin < race["post_time"]:
                reasons.append("quote_timestamp_invalid")
            if (len(prov) != 1 or prov[0]["observed_at"] != observed or prov[0]["official_at"] != official):
                reasons.append("place_provenance_binding_missing")
            cutoffs = [bundle["train_through"], bundle["coefficient_train_through"]]
            for meta in protocol["model"]["member_metadata"].values():
                cutoffs += [meta["train_through"], meta["coefficient_train_through"]]
            if any(dt.date.fromisoformat(value) >= race["race_date"] for value in cutoffs):
                reasons.append("model_not_strictly_prior")
            if not reasons:
                runs = c.execute(SQL["runs"], {"race_id": rid, "observed": observed}).fetchall()
                for run in runs:
                    pred = c.execute(SQL["predictions"], {"run_id": run["prediction_run_id"]}).fetchall()
                    features = c.execute(SQL["features"], {"run_id": run["prediction_run_id"]}).fetchall()
                    reason = run_reason(run, entries, pred, features, observed, bundle_sha)
                    record["candidate_runs"].append({"run": run, "reason": reason})
                    if reason is None:
                        record["selected_run"] = {"run": run, "predictions": pred, "features": features}
                        record["horse_number_feature_check"] = {
                            "present": sum("horse_number" in f["features"] for f in features),
                            "not_provided": [f["horse_id"] for f in features if "horse_number" not in f["features"]],
                            "definition": "Compare raw named horse_number only; no encoded-field inference",
                        }
                        break
                if record["selected_run"] is None:
                    reasons.append("no_eligible_prior_prediction_run")
            record["eligible"] = not reasons
            results.append(record)
        finish = c.execute(SQL["finish_clock"]).fetchone()
        c.execute(SQL["rollback"])
    for record in results:
        if finish["snapshot_read_finished_at"] >= record["race"]["post_time"]:
            record["eligible"] = False
            record["reasons"].append("preserved_after_post")
    verify(protocol)
    document = {"status": "SNAPSHOT_PRESERVED_NO_OUTCOMES_READ", "clock": clock,
                "read_finished": finish, "protocol_sha256": sha(OUT / "protocol.json"),
                "races": results, "new_fits": 0, "database_writes": 0, "network_fetches": 0,
                "results_or_payout_tables_read": False, "can_adopt": False}
    dump(OUT / "snapshot.json", document)
    summary = {"status": document["status"], "snapshot_begin": begin,
               "snapshot_begin_jst": begin.astimezone(dt.timezone(dt.timedelta(hours=9))),
               "candidate_races": len(results), "eligible_races": sum(r["eligible"] for r in results),
               "reasons": {r["race"]["race_id"]: r["reasons"] for r in results},
               "sha256": {name: sha(OUT / name) for name in ["protocol.json", "snapshot.json", "source-before.py"]}}
    dump(OUT / "summary.json", summary)
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "snapshot"])
    args = parser.parse_args()
    freeze() if args.action == "freeze" else snapshot()
