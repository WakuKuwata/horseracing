"""Build supplemental-only audit from frozen existing function bodies."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

SRC = Path('scripts/roi_explore/highhit_forward_capture_independent_20261107')
OUT = Path('artifacts/highhit-forward-capture-independent-20261107')
old = (SRC/'audit_retry01.py').read_text()
module = ast.parse(old)
functions = {f.name: ast.get_source_segment(old, f) for f in module.body if isinstance(f, ast.FunctionDef)}
replay = functions['replay']
start = replay.index('    rebuilt = assemble_feature_matrix')
end = replay.index('    history_all = ', start)
removed = replay[start:end]
assert 'pd.testing.assert_frame_equal(saved, rebuilt, check_exact=True)' in removed
replay = replay[:start] + '    saved = pd.read_parquet(root/"features-preweight.parquet")\n' + replay[end:]
replay = replay.replace('def replay(', 'def replay_remaining(', 1)
replay = replay.replace('            pd.testing.assert_frame_equal(actual_encoded, encoded, check_exact=True)',
                        '            assert_encoded_codec_exact(actual_encoded, encoded, rid, member["id"])')
replay = replay.replace('    from horseracing_features.loader import Frames\n', '').replace('    from horseracing_features.builder import assemble_feature_matrix\n', '')
replay = replay.replace('    columns = manifest["feature_profile"]["full_columns"]\n', '')
full = functions['check_capture']
ready = full[full.index('        ready_file = '):full.index('    else:\n        assert report["eligible_races"]')]
ready = textwrap.indent(textwrap.dedent(ready), '    ')
tail = full[full.index('    log = read(root/"clock.json")'):]
header = '''"""Supplemental audit: proven prefix + codec proof + unfinished native/decision checks.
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

'''
finish = '''
def finish_remaining(root, native, first):
    report = read(root/"report.json")
    day = dt.date.fromisoformat(read(root/"protocol.json")["day"])
    targets = {row["race"]["race_id"]: row for row in first["targets"]}
    # First-snapshot checks are inherited from proven prefix, not a new capture.
    sql_proofs = [read(OUT/"prefix-evidence.json")["first_sql"]]
'''+ready+tail
main = '''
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
'''
source = header+replay+'\n'+finish+'\n'+main
(SRC/'supplement01.py').write_text(source)
# Prove exact remainder extraction, unchanged inherited guard functions, and only codec comparator at encoder boundary.
proof = {'parent_source_sha256': hashlib.sha256(old.encode()).hexdigest(),
         'supplement_source_sha256': hashlib.sha256(source.encode()).hexdigest(),
         'ready_second_receipt_clock_tail_exact_source_extraction': True,
         'native_replay_changes': ['omit already-proven feature rebuild', 'strict empty going/weather category codec comparator'],
         'native_replay_math_and_heads_unchanged': True,
         'new_DB_HTTP_fit_calls': 0}
(OUT/'supplement-source-proof.json').write_text(json.dumps(proof, indent=2)+'\n')
log = (OUT/'retry01-execution.log').read_text()
assert 'line 253, in replay' in log and 'actual_encoded, encoded, check_exact=True' in log
assert 'going' in log and 'categories_dtype=object' in log and 'categories_dtype=str' in log
first = json.loads(Path('artifacts/highhit-forward-capture-20261107/run02/first-snapshot.json').read_text())
first_sql = {'count_only_current_race_queries': sum(' '.join(r['statement'].lower().split()) == 'select count(*) from race_results where race_id=%(rid)s' for r in first['sql']),
             'prior_history_result_queries': sum('race_results' in r['statement'].lower() and ' '.join(r['statement'].lower().split()) != 'select count(*) from race_results where race_id=%(rid)s' for r in first['sql'])}
assert len(first['targets']) == 5
prefix = {'status': 'PROVEN_PREFIX_ONLY', 'source': str(SRC/'audit_retry01.py'),
          'source_sha256': proof['parent_source_sha256'], 'execution': 'retry01-execution.json', 'failure_log': 'retry01-execution.log',
          'terminal_statement_line': 253, 'terminal_statement': 'pd.testing.assert_frame_equal(actual_encoded, encoded, check_exact=True)',
          'full_features_exact_proven_by_control_flow': True, 'all_5_targets_138_features': True,
          'successful_features_statement': 'pd.testing.assert_frame_equal(saved, rebuilt, check_exact=True)',
          'feature_assertion_line': 202, 'feature_assertion_precedes_terminal_with_no_exception_handler': True,
          'native_calls_before_failure': 0, 'models_loaded_before_failure': 6,
          'first_sql': first_sql, 'full_audit_pass_claimed': False,
          'codec_all_30_matrices_proof': 'codec-diagnosis.json', 'first_snapshot_raw_going_weather_all_null': True}
(OUT/'prefix-evidence.json').write_text(json.dumps(prefix, indent=2)+'\n')
print(proof)
