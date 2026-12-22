"""Supplemental audit: proven prefix + codec proof + unfinished native/decision checks.
No DB/HTTP/new fitting, no new outcome/payout values.
"""
# ruff: noqa: E402,F403,F405
import importlib.util
import json
from pathlib import Path
import argparse
import sys

SOURCE = Path(__file__).with_name("audit_retry01.py")
spec = importlib.util.spec_from_file_location("prefix_audit", SOURCE)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
for name, value in vars(a).items():
    if not name.startswith("_") and name not in {"main", "check_capture", "replay"}:
        globals()[name] = value
CODEC = []

def assert_encoded_codec_exact(actual, expected, rid, member):
    assert actual.columns.tolist() == expected.columns.tolist()
    assert actual.index.equals(expected.index)
    patched = actual.copy()
    for col in actual.columns:
        try:
            pd.testing.assert_series_equal(actual[col], expected[col], check_exact=True)
        except AssertionError:
            assert col in {"going", "weather"}, col
            x, y = actual[col], expected[col]
            assert isinstance(x.dtype, pd.CategoricalDtype) and isinstance(y.dtype, pd.CategoricalDtype)
            assert len(x.cat.categories) == len(y.cat.categories) == 0
            assert x.cat.ordered == y.cat.ordered
            assert x.isna().all() and y.isna().all()
            assert (x.cat.codes == -1).all() and (y.cat.codes == -1).all()
            np.testing.assert_array_equal(x.cat.codes.to_numpy(), y.cat.codes.to_numpy(), strict=True)
            CODEC.append({"race_id": rid, "member_id": member, "column": col,
                          "rows": len(x), "saved_categories_dtype": str(x.cat.categories.dtype),
                          "expected_categories_dtype": str(y.cat.categories.dtype),
                          "empty_categories_both": True, "all_missing_both": True,
                          "all_codes_minus_one_both": True, "ordered_equal": True})
            patched[col] = x.cat.set_categories(y.cat.categories)
    pd.testing.assert_frame_equal(patched, expected, check_exact=True)

def replay_remaining(raw, first, root, manifest, stage):
    """Use frozen pure feature builder, independent encoder math/native call/correction/head math."""
    import lightgbm as lgb
    import scipy
    import sklearn
    runtime = read(root/"protocol.json")["runtime"]
    for key, actual in (("python", sys.version.split()[0]), ("numpy", np.__version__), ("pandas", pd.__version__),
                        ("scipy", scipy.__version__), ("sklearn", sklearn.__version__), ("lightgbm", lgb.__version__)):
        assert runtime[key] == actual, ("runtime", key)
    assert sha(lgb.basic._LIB._name) == runtime["lightgbm_native_sha256"]
    day = dt.date.fromisoformat(read(root/"protocol.json")["day"])
    targets = {r["race"]["race_id"]: r for r in first["targets"]}
    saved = pd.read_parquet(root/"features-preweight.parquet")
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
            assert_encoded_codec_exact(actual_encoded, encoded, rid, member["id"])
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

def finish_remaining(root, native, first):
    report = read(root/"report.json")
    day = dt.date.fromisoformat(read(root/"protocol.json")["day"])
    targets = {row["race"]["race_id"]: row for row in first["targets"]}
    # First-snapshot checks are inherited from proven prefix, not a new capture.
    sql_proofs = [read(OUT/"prefix-evidence.json")["first_sql"]]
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
    args = parser.parse_args()
    root = ROOT/"artifacts/highhit-forward-capture-20261107/run02"
    previous = read(OUT/"protocol-retry01.json")
    paths = [ROOT/name for name in previous["inputs_and_source_sha256"]]
    for name, expected in previous["inputs_and_source_sha256"].items():
        assert sha(ROOT/name) == expected, ("original_retry_binding", name)
    paths += [Path(__file__), OUT/"protocol-retry01.json", OUT/"retry01-execution.json", OUT/"retry01-execution.log",
              OUT/"codec-diagnosis.json", OUT/"codec-diagnosis-execution.log", OUT/"prefix-evidence.json",
              OUT/"supplement-source-proof.json", OUT/"supplement-plan.md", Path(__file__).with_name("codec_diagnosis.py"),
              Path(__file__).with_name("make_supplement.py"), Path(__file__).with_name("test_supplement.py"),
              OUT/"supplement-tests.json"]
    own_path = OUT/"protocol-supplement01.json"
    if args.action == "freeze":
        write(own_path, {"inputs_and_source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
                         "method": "successful_prefix_plus_strict_codec_and_remaining_checks", "native_predictions_planned": 30,
                         "DB_calls": 0, "HTTP_calls": 0, "new_fits": 0})
        return
    own = read(own_path)
    for name, expected in own["inputs_and_source_sha256"].items():
        assert sha(ROOT/name) == expected, ("before", name)
    prefix = read(OUT/"prefix-evidence.json")
    assert prefix["full_features_exact_proven_by_control_flow"] and prefix["native_calls_before_failure"] == 0
    assert read(OUT/"codec-diagnosis.json")["matrices_checked"] == 30
    first = read(root/"first-snapshot.json")
    assert all(t["race"].get(key) is None for t in first["targets"] for key in ("going", "weather"))
    protocol = read(root/"protocol.json")
    bundle_path = root/"frozen-model-repo"/protocol["model_bundle"]
    manifest = read(bundle_path)
    stage = next(row for row in read(root/"frozen-model-repo"/protocol["stage_discount_source"])["regimes"]["preweight"]["annual_stage_fits"] if row["year"] == dt.date.fromisoformat(protocol["day"]).year)
    raw = {name: pd.read_parquet(root/f"raw-{name}.parquet") for name in first["raw_files"]}
    native = replay_remaining(raw, first, root, manifest, stage)
    result = finish_remaining(root, native, first)
    old = ROOT/"artifacts/highhit-forward-snapshot-20261107"
    assert read(old/"summary.json")["eligible_races"] == 0
    assert sha(old/"snapshot.json") == read(old/"summary.json")["sha256"]["snapshot.json"]
    for name, expected in own["inputs_and_source_sha256"].items():
        assert sha(ROOT/name) == expected, ("after", name)
    assert native["independent_native_predictions"] == 30 and len(CODEC) == 60
    result.update({"protocol_path": str(own_path.relative_to(ROOT)), "protocol_sha256": sha(own_path),
                   "source_sha256": sha(Path(__file__)), "bindings": len(own["inputs_and_source_sha256"]),
                   "pre_post_bindings_equal": True, "audit_method": "composed_prefix_and_supplement_not_initial_full_pass",
                   "prefix_evidence_path": str((OUT/"prefix-evidence.json").relative_to(ROOT)), "prefix_evidence_sha256": sha(OUT/"prefix-evidence.json"),
                   "original_failed_audits": [{"source": "audit.py", "protocol": "protocol.json", "execution": "first-execution.json", "log": "first-execution.log"},
                                              {"source": "audit_retry01.py", "protocol": "protocol-retry01.json", "execution": "retry01-execution.json", "log": "retry01-execution.log"}],
                   "codec_compatibility": {"differences": CODEC, "nonempty_categories_and_other_values_strict_exact": True,
                                           "source_target_going_weather_all_null": True, "missing_values_filled": False},
                   "initial_audits_stopped_before_native": True})
    write(OUT/"audit.json", result)
    print(json.dumps({k: v for k,v in result.items() if k != "codec_compatibility"}))

if __name__ == "__main__":
    main()
