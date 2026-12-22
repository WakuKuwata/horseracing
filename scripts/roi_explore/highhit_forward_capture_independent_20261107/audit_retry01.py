"""Frozen-file independent audit of forward research capture; no DB/HTTP/label queries."""
# ruff: noqa: E402 -- thread limits before numerical libraries.
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import calendar
import datetime as dt
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"artifacts/highhit-forward-capture-independent-20261107"
for _package in ("db", "features", "training", "serving", "eval", "probability"):
    sys.path.insert(0, str(ROOT/_package/"src"))
RACE_STATIC = ("race_date", "post_time", "venue_code", "distance", "track_type", "going", "weather",
               "race_class", "race_number", "prize_money")
ENTRY_STATIC = ("horse_id", "horse_number", "age", "sex", "frame", "jockey_id", "trainer_id", "jockey_weight", "weight", "weight_diff")
HORSE_ATTRS = ("horse_id", "sire_name", "dam_name", "damsire_name", "sire_id", "dam_id", "damsire_id",
               "owner_name", "breeder_name", "sire_line", "damsire_line")
PRESTART = {"scheduled", "pending", "not_started", "pre_race", "upcoming"}
WEIGHT_MASK = ["weight", "weight_diff", "carried_weight_ratio"]


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def clock(value):
    value = dt.datetime.fromisoformat(value) if isinstance(value, str) else value
    assert isinstance(value, dt.datetime) and value.tzinfo is not None
    return value.astimezone(dt.timezone.utc)


def field(entries):
    values = [(r["horse_id"], r["horse_number"]) for r in entries if r["entry_status"] == "started"]
    assert len(values) >= 5 and len(set(h for h, _ in values)) == len(values)
    assert len(set(n for _, n in values)) == len(values)
    assert all(isinstance(h, str) and h and not isinstance(n, bool) and int(n) == n and 1 <= n <= 99 for h, n in values)
    return sorted((h, int(n)) for h, n in values)


def static(first):
    return {"race": {key: first["race"].get(key) for key in RACE_STATIC},
            "entries": [{key: row.get(key) for key in ENTRY_STATIC} for row in sorted(first["entries"], key=lambda r: r["horse_id"]) if row["entry_status"] == "started"],
            "horse_attributes": [{key: row.get(key) for key in HORSE_ATTRS} for row in sorted(first["horse_attributes"], key=lambda r: r["horse_id"])]}


def static_hash(first):
    value = json.dumps(static(first), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode()).hexdigest()


def number(value):
    try:
        value = Decimal(str(value))
    except InvalidOperation:
        return None
    return value if value.is_finite() and value >= 1 else None


def reasons(first, current, ready, decision):
    if current["race"] is None:
        return ["race_missing"]
    race, entries = current["race"], current["entries"]
    result = []
    at = clock(decision)
    assert re.fullmatch(r"[0-9]{12}", race["race_id"])
    status = race.get("race_status")
    if status is not None and str(status).strip().lower() not in {"", "unknown", *PRESTART}:
        result.append("race_not_confirmed_prestart")
    if type(current["result_presence_count"]) is not int or current["result_presence_count"] != 0:
        result.append("target_results_present_or_presence_unknown")
    if clock(ready) > at:
        result.append("forecast_not_ready_at_decision")
    if (clock(race["post_time"])-at).total_seconds() <= 300:
        result.append("post_not_more_than_five_minutes_ahead")
    try:
        if field(first["entries"]) != field(entries):
            result.append("started_field_changed")
    except (AssertionError, ValueError, TypeError, KeyError):
        result.append("invalid_started_field")
    if static(first) != static(current):
        result.append("model_static_inputs_changed")
    for pool in ("win", "place"):
        observed, official = race.get(pool+"_odds_observed_at"), race.get(pool+"_odds_official_at")
        try:
            obs, off = clock(observed), clock(official)
            if off > obs or not 0 <= (at-obs).total_seconds() <= 1800 or not 0 <= (at-off).total_seconds() <= 1800:
                result.append(pool+"_price_not_fresh")
        except (AssertionError, TypeError, ValueError):
            result.append(pool+"_price_clock_missing")
        group = [r for r in current["provenance"] if r["field_group"] == pool+"_odds"]
        if len(group) != 1 or group[0].get("observed_at") != observed or group[0].get("official_at") != official:
            result.append(pool+"_price_provenance_mismatch")
    try:
        gap = abs((clock(race["win_odds_observed_at"])-clock(race["place_odds_observed_at"])).total_seconds())
        if gap > 1800:
            result.append("price_pool_observation_gap_too_large")
    except (AssertionError, ValueError, TypeError, KeyError):
        result.append("price_pool_observation_gap_unknown")
    for entry in entries:
        if entry["entry_status"] != "started":
            continue
        low, high = number(entry["place_odds_low"]), number(entry["place_odds_high"])
        if number(entry["odds"]) is None:
            result.append("win_price_incomplete")
        if low is None or high is None or high < low:
            result.append("place_price_incomplete")
    return sorted(set(result))


def check_clock_proof(snapshot, day):
    proof = snapshot["proof"]
    assert proof["read_only"] == "on" and proof["isolation"] == "repeatable read"
    begin, db = clock(proof["snapshot_begin"]), clock(proof["db_wall_at_open"])
    lo, hi = clock(proof["host_before_clock"]), clock(proof["host_after_clock"])
    assert lo <= hi and lo-dt.timedelta(seconds=5) <= db <= hi+dt.timedelta(seconds=5)
    assert begin <= db+dt.timedelta(seconds=5)
    assert begin.astimezone(dt.timezone(dt.timedelta(hours=9))).date() == day
    finish = snapshot["clock_close"]
    db_close, a, b = clock(finish["db_wall_at_close"]), clock(finish["host_before"]), clock(finish["host_after"])
    assert db_close >= db and a <= b and a-dt.timedelta(seconds=5) <= db_close <= b+dt.timedelta(seconds=5)


def check_sql(snapshot, day, ids):
    count_queries = result_history = 0
    for row in snapshot["sql"]:
        text = " ".join(row["statement"].lower().split())
        parameters = row["parameters"]
        assert ";" not in text
        assert not re.search(r"\b(insert|update|delete|merge|create|drop|alter|truncate|copy|call|do)\b", text)
        assert not re.search(r"\b(official_win_payouts|exotic_odds)\b", text)
        assert text.startswith(("select ", "show ", "set transaction read only"))
        if "race_results" in text:
            if text == "select count(*) from race_results where race_id=%(rid)s":
                assert set(parameters) == {"rid"} and parameters["rid"] in ids
                count_queries += 1
            else:
                assert not re.search(r"\b(or|union|intersect|except|exists)\b", text)
                match = re.search(r"races\.race_date\s*<=\s*%\(([a-z0-9_]+)\)s", text)
                assert match and dt.date.fromisoformat(parameters[match[1]]) < day
                result_history += 1
    return {"count_only_current_race_queries": count_queries, "prior_history_result_queries": result_history}


def heads(p, lambda2=1., lambda3=1.):
    a, b = p**lambda2, p**lambda3
    denominator = a.sum()-a
    top2 = p+a*(np.sum(p/denominator)-p/denominator)
    third_denominator = b.sum()-b[:, None]-b[None, :]
    pairs = (p/denominator)[:, None]*a[None, :]/third_denominator
    np.fill_diagonal(pairs, 0.)
    top3 = top2+b*(pairs.sum()-pairs.sum(axis=0)-pairs.sum(axis=1))
    return np.column_stack((p, top2, top3))


def replay(raw, first, root, manifest, stage):
    """Use frozen pure feature builder, independent encoder math/native call/correction/head math."""
    from horseracing_features.loader import Frames
    from horseracing_features.builder import assemble_feature_matrix
    import lightgbm as lgb
    import scipy
    import sklearn
    runtime = read(root/"protocol.json")["runtime"]
    for key, actual in (("python", sys.version.split()[0]), ("numpy", np.__version__), ("pandas", pd.__version__),
                        ("scipy", scipy.__version__), ("sklearn", sklearn.__version__), ("lightgbm", lgb.__version__)):
        assert runtime[key] == actual, ("runtime", key)
    assert sha(lgb.basic._LIB._name) == runtime["lightgbm_native_sha256"]
    day = dt.date.fromisoformat(read(root/"protocol.json")["day"])
    columns = manifest["feature_profile"]["full_columns"]
    targets = {r["race"]["race_id"]: r for r in first["targets"]}
    rebuilt = assemble_feature_matrix(Frames(**raw), start_date=day, end_date=day,
                                     wanted=frozenset(columns), target_race_ids=frozenset(targets), use_materialized=False)
    rebuilt = rebuilt[["race_id", "horse_id", *columns]].copy()
    rebuilt["race_date"] = day.isoformat()
    rebuilt[WEIGHT_MASK] = np.nan
    saved = pd.read_parquet(root/"features-preweight.parquet")
    pd.testing.assert_frame_equal(saved, rebuilt, check_exact=True)
    history_all = raw["race_horses"].loc[raw["race_horses"].entry_status.eq("started"), ["race_id", "horse_id"]].merge(raw["races"][["race_id", "race_date"]], on="race_id", validate="many_to_one")
    history_all = history_all.loc[pd.to_datetime(history_all.race_date).lt(pd.Timestamp(day)) & pd.to_datetime(history_all.race_date).ge("2007-01-01")]
    model_receipt = read(root/"model-copy-receipt.json")
    bundle_relative = Path(read(root/"protocol.json")["model_bundle"])
    bundle_path = root/"frozen-model-repo"/bundle_relative
    models = []
    for member in manifest["members"]:
        folder = bundle_path.parent/member["artifact_dir"]
        with (folder/"preprocessor.pkl").open("rb") as file:
            prep = pickle.load(file)
        with (folder/"calibrator.pkl").open("rb") as file:
            calibrator = pickle.load(file)
        booster = lgb.Booster(model_file=str(folder/"model.txt"))
        assert booster.num_trees() == 900 and "[num_threads: 1]" in (folder/"model.txt").read_text()
        models.append((member, prep, calibrator, booster))
    maximum_error = 0.
    count = 0
    for rid, target in targets.items():
        rows = saved.loc[saved.race_id.eq(rid)].sort_values("horse_id", kind="stable").reset_index(drop=True)
        ids = rows.horse_id.tolist()
        assert sorted(zip(ids, rows.horse_number.astype(int), strict=True)) == field(target["entries"])
        past = history_all.loc[history_all.horse_id.isin(ids)].sort_values(["horse_id", "race_date", "race_id"], kind="stable").reset_index(drop=True)
        past.race_date = pd.to_datetime(past.race_date)
        stored_history = pd.read_parquet(root/f"history-{rid}.parquet")
        pd.testing.assert_frame_equal(stored_history, past, check_dtype=False, check_exact=True)
        counts = past.groupby("horse_id").size()
        assert np.array_equal(rows.career_starts.to_numpy(float), rows.horse_id.map(counts).fillna(0).to_numpy(float))
        prior_gap = []
        for hid in ids:
            dates = sorted(set(pd.to_datetime(past.loc[past.horse_id.eq(hid), "race_date"])))
            prior_gap.append((dates[-1]-dates[-2]).days if len(dates) >= 2 else np.nan)
        angle = 2*np.pi*((day.timetuple().tm_yday-1)/(366 if calendar.isleap(day.year) else 365))
        female = np.array([np.nan if pd.isna(value) else float(value == "牝") for value in rows.sex])
        common = {"gap_log": np.log1p(rows.days_since_last.to_numpy(float)), "prior_gap_log": np.log1p(prior_gap),
                  "female_sin": female*np.sin(angle), "female_cos": female*np.cos(angle)}
        pred = read(root/f"prediction-{rid}.json")
        corrected = []
        for index, (member, prep, calibrator, booster) in enumerate(models):
            model_cols = prep["feature_cols"]
            data = rows.copy()
            for col in prep["categorical_cols"]:
                data[col] = data[col].astype("category")
            for col in model_cols:
                if col not in prep["categorical_cols"] and col not in prep["encoders"]:
                    data[col] = pd.to_numeric(data[col], errors="coerce")
            encoded = data[model_cols].drop(columns=list(prep["encoders"]))
            for col, encoder in prep["encoders"].items():
                encoded[col] = data[col].astype(object).map(encoder.mapping).fillna(encoder.prior).astype(float)
            encoded = encoded[model_cols]
            actual_encoded = pd.read_parquet(root/f"encoded-{rid}-{member['id']}.parquet")
            pd.testing.assert_frame_equal(actual_encoded, encoded, check_exact=True)
            margin = np.asarray(booster.predict(encoded), dtype=float)
            count += 1
            probability = np.exp(margin-margin.max())
            probability /= probability.sum()
            base = np.clip(np.asarray(calibrator.transform(probability), dtype=float), 1e-6, 1-1e-6)
            base /= base.sum()
            stored = pred["members"][index]
            assert stored["member_id"] == member["id"]
            assert np.allclose(base, [stored["base_win"][hid] for hid in ids], rtol=0, atol=1e-12)
            terms = member["correction"]["terms"]
            matrix = []
            for term in terms:
                matrix.append(np.log(base)-np.log(base).mean() if term == "centered_logp" else common[term])
            values = np.nan_to_num(np.column_stack(matrix), nan=0.)@np.asarray(member["correction"]["coefficients"])
            q = base*np.exp(values-values.max())
            q /= q.sum()
            own_heads = heads(q/q.sum())
            stored_heads = np.array([stored["corrected_research_heads"][hid] for hid in ids])
            assert np.allclose(own_heads, stored_heads, rtol=0, atol=1e-12)
            corrected.append(q)
        win = np.stack(corrected).mean(axis=0)
        displayed = heads(win/win.sum(), stage["lambda2"], stage["lambda3"])
        actual = np.array([[r["p_win"], r["p_top2"], r["p_top3"]] for r in pred["rows"]])
        error = float(np.max(np.abs(actual-displayed)))
        assert error <= 1e-12
        maximum_error = max(maximum_error, error)
        assert [r["horse_id"] for r in pred["rows"]] == ids
        assert np.allclose([r["p_place"] for r in pred["rows"]], displayed[:, 1 if len(ids) <= 7 else 2], rtol=0, atol=1e-12)
    return {"feature_matrix_exact": True, "encoded_matrices_exact": True, "models_loaded": len(models),
            "independent_native_predictions": count, "maximum_head_error": maximum_error,
            "new_fits": 0, "model_mirror_files": len(model_receipt["files"])}


def cutoffs(value):
    keys = {"train_through", "coefficient_train_through", "model_fit_through", "fit_through",
            "oof_pred_through", "te_fit_through", "target_encode_fit_through", "calib_through"}
    dates = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and isinstance(item, str):
                dates.append(dt.date.fromisoformat(item))
            dates += cutoffs(item)
    elif isinstance(value, list):
        for item in value:
            dates += cutoffs(item)
    return dates


def sql_value_equal(original, value):
    if original is None:
        return value is None or bool(pd.isna(value))
    if isinstance(original, (list, dict)):
        return original == value
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return str(original)[:10] == str(value)[:10] if len(str(original)) == 10 else clock(original) == clock(value)
    if isinstance(original, str) and isinstance(value, (float, int, np.number)):
        try:
            return Decimal(original) == Decimal(str(value))
        except InvalidOperation:
            return False
    return original == value


def check_capture(root):
    report = read(root/"report.json")
    protocol = read(root/"protocol.json")
    day = dt.date.fromisoformat(protocol["day"])
    assert report["status"] == "CAPTURED" and report["recipe"] == "highhit_forward_decision_v1"
    assert report["day"] == day.isoformat() and report["old_snapshot_promoted"] is False
    assert report["results_values_read"] is False and report["payout_values_read"] is False
    assert report["result_presence_count_read"] is True
    assert report["database_writes"] == 0 and report["network_fetches"] == 0 and report["can_adopt"] is False
    assert all(report[key] == 0 for key in ("new_model_fits", "new_calibrator_fits", "new_lambda_fits"))
    mirror = read(root/"model-copy-receipt.json")
    for name, item in mirror["files"].items():
        file = Path(item["copy"])
        assert file.resolve() == (root/"frozen-model-repo"/name).resolve()
        assert protocol["inputs_and_source_sha256"][name] == item["sha256"]
        assert sha(file) == item["sha256"]
        assert not file.is_symlink()
        assert file.stat().st_mode & 0o222 == 0
    bundle_relative = Path(protocol["model_bundle"])
    model_bundle = root/"frozen-model-repo"/bundle_relative
    manifest = read(model_bundle)
    assert len(manifest["members"]) == 6 and len(manifest["feature_profile"]["full_columns"]) == 138
    assert max(cutoffs(manifest)) < day
    for member in manifest["members"]:
        folder = model_bundle.parent/member["artifact_dir"]
        for name, expected in member["files"].items():
            assert sha(folder/name) == expected
        assert max(cutoffs(read(folder/"metadata.json"))) < day
    stage_file = root/"frozen-model-repo"/protocol["stage_discount_source"]
    stage = next(row for row in read(stage_file)["regimes"]["preweight"]["annual_stage_fits"] if row["year"] == day.year)
    assert not stage["fallback"] and dt.date.fromisoformat(stage["fit_through"]) < day
    first = read(root/"first-snapshot.json")
    check_clock_proof(first, day)
    targets = {row["race"]["race_id"]: row for row in first["targets"]}
    all_first_ids = set(targets) | {row["race_id"] for row in first["rejected"]}
    sql_proofs = [check_sql(first, day, all_first_ids)]
    assert report["candidate_races"] == len(targets)
    for rid, target in targets.items():
        assert target["race"]["race_date"] == day.isoformat() and target["result_presence_count"] == 0
        assert static_hash(target) == target["static_digest"]
        assert set(row["horse_id"] for row in target["horse_attributes"]) == {hid for hid, _ in field(target["entries"])}
        assert (clock(target["race"]["post_time"])-max(clock(first["proof"]["host_after_clock"]), clock(first["proof"]["db_wall_at_open"]))).total_seconds() > 300
    native = {"models_loaded": 0, "independent_native_predictions": 0, "new_fits": 0}
    if targets:
        raw = {}
        for name, receipt in first["raw_files"].items():
            path = root/f"raw-{name}.parquet"
            assert sha(path) == receipt["sha256"]
            raw[name] = pd.read_parquet(path)
            assert len(raw[name]) == receipt["rows"] and raw[name].columns.tolist() == receipt["columns"]
        assert set(raw) == {"races", "race_horses", "race_results", "horses"}
        dates = pd.to_datetime(raw["races"].race_date)
        assert dates.le(pd.Timestamp(day)).all()
        assert set(raw["races"].loc[dates.eq(pd.Timestamp(day)), "race_id"]) == set(targets)
        prior_ids = set(raw["races"].loc[dates.lt(pd.Timestamp(day)), "race_id"])
        assert set(raw["race_results"].race_id).issubset(prior_ids)
        assert not set(raw["race_results"].race_id).intersection(targets)
        assert set(raw["race_horses"].race_id).issubset(prior_ids | set(targets))
        original_sql = read(root/"raw-target-sql-before-coercion.json")
        assert original_sql["targets"] == first["targets"]
        assert original_sql["static_and_price_comparisons_use_original_sql_dicts"] is True
        for rid, target in targets.items():
            actual_race = raw["races"].loc[raw["races"].race_id.eq(rid)].iloc[0]
            for key, value in target["race"].items():
                assert sql_value_equal(value, actual_race[key]), (rid, key, value, actual_race[key])
            entries = raw["race_horses"].loc[raw["race_horses"].race_id.eq(rid)].set_index("horse_id")
            for entry in target["entries"]:
                actual = entries.loc[entry["horse_id"]]
                for key, value in entry.items():
                    if key != "horse_id":
                        assert sql_value_equal(value, actual[key]), (rid, key, value, actual[key])
        native = replay(raw, first, root, manifest, stage)
        ready_file = read(root/"ready.json")
        ready = clock(ready_file["forecast_ready"])
        assert ready_file["raw_input_snapshot"] == sha(root/"first-snapshot.json")
        assert ready_file["prediction_file"]["sha256"] == sha(root/"predictions.json")
        assert clock(ready_file["prediction_file"]["completed_at"]) <= ready
        assert report["forecast_ready"] == ready_file["forecast_ready"]
        second = read(root/"second-snapshot.json")
        check_clock_proof(second, day)
        assert clock(second["proof"]["db_wall_at_open"]) >= ready
        sql_proofs.append(check_sql(second, day, set(targets)))
        current = {row["race_id"]: row for row in second["records"]}
        assert set(current) == set(targets)
        expected_eligible = 0
        for rid, target in targets.items():
            decision = read(root/f"decision-{rid}.json")
            status = read(root/f"decision-status-{rid}.json")
            admission = read(root/f"admission-completion-{rid}.json")
            record = current[rid]
            assert decision["quote_snapshot_sha256"] == sha(root/"second-snapshot.json")
            assert decision["prediction_sha256"] == sha(root/f"prediction-{rid}.json")
            assert decision["forecast_ready"] == ready_file["forecast_ready"]
            own = reasons(target, record, ready, decision["decision_at"])
            assert decision["reasons"] == own and decision["pre_durable_eligible"] == (not own)
            assert clock(second["read_finished_at"]) <= clock(decision["decision_at"])
            assert status["decision_durable_receipt"]["sha256"] == sha(root/f"decision-{rid}.json")
            t1 = clock(status["decision_durable_receipt"]["completed_at"])
            assert t1 >= clock(decision["decision_at"])
            if record["race"] is not None and t1 >= clock(record["race"]["post_time"]):
                own.append("preserved_after_post")
            assert status["reasons"] == own
            assert status["candidate_eligible_before_status_durable_check"] == (not own)
            assert admission["status_durable_receipt"]["sha256"] == sha(root/f"decision-status-{rid}.json")
            t2 = clock(admission["status_durable_receipt"]["completed_at"])
            assert t2 >= t1 and clock(admission["status_completed_at"]) == t2
            if record["race"] is None or t2 >= clock(record["race"]["post_time"]):
                own.append("status_preserved_after_post")
            assert admission["reasons"] == sorted(set(own)) and admission["eligible"] == (not own)
            assert admission["completion_receipt_required"] is True
            expected_eligible += admission["eligible"]
            aggregate = next(row for row in report["decisions"] if row["race_id"] == rid)
            assert aggregate["eligible"] == admission["eligible"] and aggregate["reasons"] == admission["reasons"]
            assert aggregate["completion_receipt"]["sha256"] == sha(root/f"admission-completion-{rid}.json")
            assert clock(aggregate["completion_receipt"]["completed_at"]) >= t2
        assert report["eligible_races"] == expected_eligible
        prediction_payload = read(root/"predictions.json")
        assert prediction_payload["native_prediction_calls"] == len(targets)*12
    else:
        assert report["eligible_races"] == 0 and not report["decisions"] and report["forecast_ready"] is None
    log = read(root/"clock.json")["actual_host_clocks"]
    for previous, later in zip(log, log[1:]):
        delta = (clock(later["at"])-clock(previous["at"])).total_seconds()
        monotonic = (later["monotonic_ns"]-previous["monotonic_ns"])/1e9
        assert delta >= 0 and monotonic >= 0 and abs(delta-monotonic) <= 5
    assert log and clock(log[0]["at"]).astimezone(dt.timezone(dt.timedelta(hours=9))).date() == day
    for name, expected in read(root/"files-sha256.json").items():
        assert sha(root/name) == expected
    return {"status": "PASS", "candidate_races": len(targets), "eligible_races": report["eligible_races"],
            "capture_root": str(root.relative_to(ROOT)), "capture_protocol_sha256": sha(root/"protocol.json"),
            "capture_report_sha256": sha(root/"report.json"), "capture_files_manifest_sha256": sha(root/"files-sha256.json"),
            "admitted_race_ids": [row["race_id"] for row in report["decisions"] if row["eligible"]],
            "SQL": sql_proofs, "native_replay": native, "original_capture_native_calls": len(targets)*12,
            "current_results_read": "presence COUNT only", "target_result_values_read": False,
            "payout_values_read": False, "DB_calls": 0, "HTTP_calls": 0, "old_snapshot_promoted": False,
            "new_fits": 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "audit"])
    parser.add_argument("--primary-out", type=Path, required=True)
    parser.add_argument("--primary-protocol", type=Path, required=True)
    args = parser.parse_args()
    root = args.primary_out.resolve()
    protocol_path = args.primary_protocol.resolve()
    primary = read(protocol_path)
    paths = [Path(__file__), protocol_path, *[p for p in root.rglob("*") if p.is_file()]]
    paths.append(Path(primary["runtime"]["lightgbm_native_library"]))
    paths += [Path(__file__).with_name("audit.py"), OUT/"protocol.json", OUT/"first-execution.log", OUT/"first-execution.json", OUT/"static-diagnosis.json", OUT/"retry01-plan.md", OUT/"retry01-source-proof.json", OUT/"retry01-source-diff.patch"]
    for name, expected in primary["inputs_and_source_sha256"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(path) == expected, ("primary_binding", name)
        paths.append(path)
    old = ROOT/"artifacts/highhit-forward-snapshot-20261107"
    paths += [old/"summary.json", old/"snapshot.json"]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "freeze":
        write(OUT/"protocol-retry01.json", {"inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
                                    "DB_calls": 0, "HTTP_calls": 0, "new_fits": 0})
        return
    own = read(OUT/"protocol-retry01.json")
    for name, expected in own["inputs_and_source_sha256"].items():
        assert sha(ROOT/name) == expected, ("before", name)
    result = check_capture(root)
    assert read(old/"summary.json")["eligible_races"] == 0
    assert sha(old/"snapshot.json") == read(old/"summary.json")["sha256"]["snapshot.json"]
    for name, expected in own["inputs_and_source_sha256"].items():
        assert sha(ROOT/name) == expected, ("after", name)
    result.update({"protocol_path": str((OUT/"protocol-retry01.json").relative_to(ROOT)), "initial_audit_stopped_before_native": True, "limited_retry": "remove draft-only race_status static-hash key; separate status/COUNT guards unchanged",
                   "source_sha256": sha(Path(__file__)), "protocol_sha256": sha(OUT/"protocol-retry01.json"),
                   "bindings": len(own["inputs_and_source_sha256"]), "pre_post_bindings_equal": True})
    write(OUT/"audit.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
