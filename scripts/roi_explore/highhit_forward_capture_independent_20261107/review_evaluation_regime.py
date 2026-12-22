"""Independent metadata/AST review of evaluation schema-only repair; no DB/outcomes."""
import ast
import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT/'scripts/roi_explore/highhit_forward_evaluation_20261107'
CAP = ROOT/'artifacts/highhit-forward-capture-20261107/run02'
OUT = ROOT/'artifacts/highhit-forward-capture-independent-20261107/evaluation-regime-review.json'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
old = ast.parse((SRC/'run.py').read_text())
new = ast.parse((SRC/'retry01.py').read_text())
helper = [n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == 'valid_preweight_regime']
assert len(helper) == 1
new.body.remove(helper[0])
class Reverse(ast.NodeTransformer):
    changes = 0
    def visit_UnaryOp(self, node):
        if (isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Call)
                and isinstance(node.operand.func, ast.Name) and node.operand.func.id == 'valid_preweight_regime'):
            assert ast.dump(node.operand.args[0]) == ast.dump(ast.Name(id='prediction', ctx=ast.Load()))
            self.changes += 1
            return ast.parse('prediction["regime"] != "preweight"', mode='eval').body
        return self.generic_visit(node)
r = Reverse(); new = r.visit(new)
assert r.changes == 1
assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
# Compile the pure helper alone; importing the evaluator is unnecessary.
scope = {}
exec(compile(ast.Module(body=helper, type_ignores=[]), '<regime-helper>', 'exec'), scope)
valid = scope['valid_preweight_regime']
first = json.loads((CAP/'first-snapshot.json').read_text())
second = json.loads((CAP/'second-snapshot.json').read_text())
records = {r['race_id']:r for r in second['records']}
agg = {r['race_id']:r for r in json.loads((CAP/'predictions.json').read_text())['predictions']}
ready = dt.datetime.fromisoformat(json.loads((CAP/'ready.json').read_text())['forecast_ready'])
checks = []
for t in first['targets']:
    rid = t['race']['race_id']; pth = CAP/f'prediction-{rid}.json'
    p = json.loads(pth.read_text()); regime = p['regime']; audit = p['audit']
    assert set(regime) == {'regime','n_started','n_weighed_before','weight_normalised','diagnostic_only'}
    assert regime == {key:audit[key] for key in regime}
    assert regime['regime'] == 'preweight' and type(regime['n_started']) is int and regime['n_started'] == len(p['rows']) >= 5
    assert type(regime['n_weighed_before']) is int and regime['n_weighed_before'] == 0
    assert regime['weight_normalised'] is False and regime['diagnostic_only'] is False
    before = {'aggregate_equal': p == agg[rid], 'race_id_equal': p['race_id'] == rid,
              'old_regime_string_equal': regime == 'preweight', 'new_fits_zero': p['new_fits'] == 0,
              'computed_ready_post_order': dt.datetime.fromisoformat(p['computed_at']) <= ready < dt.datetime.fromisoformat(records[rid]['race']['post_time'])}
    assert all(v for k,v in before.items() if k != 'old_regime_string_equal') and before['old_regime_string_equal'] is False
    assert valid(p) is True
    checks.append({'race_id':rid,'prediction_sha256':sha(pth),'regime':regime,'old_guard_predicates':before,'new_helper_accepts':True})
assert len(checks) == 5
log = ROOT/'artifacts/highhit-forward-evaluation-20261107/score01-execution.log'
assert 'forecast_not_durable_before_saved_post' in log.read_text()
result = {'status':'PASS_SCHEMA_ONLY_REPAIR_REVIEW','original_source_sha256':sha(SRC/'run.py'),
          'retry_source_sha256':sha(SRC/'retry01.py'),'original_failure_log_sha256':sha(log),
          'whole_module_AST_identical_after_helper_removal_and_one_predicate_reversal':True,
          'policy18_and_all_science_clock_receipt_expressions_unchanged':True,
          'actual_prediction_schema_checks':checks,'root_cause':'captured regime is a five-key prepare_race_inputs mapping; evaluator compared it to a string',
          'first_failure_before_DB_connection':True,'new_DB_HTTP_outcome_payout_reads':0,
          'original_capture_unchanged':True,'scope':'source review and frozen prediction metadata only; no actual evaluation'}
with OUT.open('x') as f: json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
print(json.dumps({k:v for k,v in result.items() if k != 'actual_prediction_schema_checks'}))
