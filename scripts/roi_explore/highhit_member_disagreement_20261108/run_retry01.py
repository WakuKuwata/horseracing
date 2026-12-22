"""One fixed six-calibrator exploratory study; execute only after review/freeze.

CLI: training/.venv/bin/python -B run.py --protocol ROOT_RELATIVE_OR_ABSOLUTE_JSON
Exact protocol keys: recipe, inputs_and_source_sha256, runtime_path, bootstrap,
limits, output_root. All contained paths ROOT-relative. No database or model API.
"""
# ruff: noqa: E402 -- numerical thread settings must precede third-party imports.
from __future__ import annotations

import os

for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow as pa

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import data as D
import evaluation as E
import runtime

RECIPE = 'highhit_member_disagreement_v1'
OUTPUT = 'artifacts/highhit-member-disagreement-20261108/coordinator-private/run-retry01'
LIMITS = {'study_workers': 1, 'maximum_global_heavy_workers': 2, 'threads_per_worker': 1,
          'new_calibrator_fits': 6, 'new_booster_fits': 0, 'new_stage_fits': 0}
PLAN = 'docs/plan/highhit-member-disagreement-20261108.md'
INVENTORY = 'artifacts/highhit-member-disagreement-inventory-20261108/independent/inventory-first.json'
REVIEW = 'artifacts/highhit-member-disagreement-inventory-20261108/independent/plan-review-final.json'
ROOT_AA = 'artifacts/highhit-member-disagreement-inventory-20261108/root-component-AA-first.json'
COMPONENT_PROTOCOL = 'artifacts/first3f-mixture-increment-20261103/protocol.json'
COMPONENT_RECEIPT = 'artifacts/first3f-mixture-increment-20261103/mixture-complete.json'
PREPARED_MANIFEST = 'artifacts/highhit-place-subset-20261107/score/files-sha256.json'
PREPARED_AUDIT = 'artifacts/highhit-place-subset-independent-20261107/audit.json'
PINNED = {PLAN: 'adf979f1272ee1da9d4fe023c3966ea19c877f91f9d6d1f059e8b98c0b1c1bf4',
          INVENTORY: 'b8d8aeda163d5815a5a40ccf224b5e0ff444b72455c785061e7d30f9f68121d8',
          REVIEW: '0126c54b13d6d24eb316852a0fbc0ca260162f5f8f8035651de4b324da2be459',
          D.COMPONENT_SOURCE: '77ae62043e6d8cb6427a0e5f975f2ac3914f391e40c0242ef0df0af3ac3fa947'}


def root_path(name):
    path = Path(name)
    D.require(not path.is_absolute() and '..' not in path.parts, 'path_not_root_relative')
    path = (ROOT / path).resolve()
    D.require(path.is_relative_to(ROOT), 'path_leaves_root')
    return path


def load_json(name):
    return json.loads(root_path(name).read_text())


FIRST_FAILURE = 'artifacts/highhit-member-disagreement-20261108/first-failure.json'
DIAGNOSIS = 'artifacts/highhit-member-disagreement-20261108/component-scope-diagnosis-first/diagnosis.json'


def scoped_components(raw, components):
    """Keep exact predictor race IDs before unchanged component guards."""
    return components.loc[components.race_id.isin(raw.race_id)].copy()


def verify_protocol(protocol):
    D.require(set(protocol) == {'recipe', 'inputs_and_source_sha256', 'runtime_path',
                               'bootstrap', 'limits', 'output_root'}, 'protocol_keys')
    D.require(protocol['recipe'] == RECIPE and protocol['bootstrap'] == E.BOOTSTRAP and
              protocol['limits'] == LIMITS and protocol['output_root'] == OUTPUT, 'fixed_recipe')
    mapping = protocol['inputs_and_source_sha256']
    required = [D.PREPARED, D.COMPONENT_SOURCE, D.STAGE_SOURCE, PLAN, INVENTORY, REVIEW,
                ROOT_AA, COMPONENT_PROTOCOL, COMPONENT_RECEIPT, PREPARED_MANIFEST, PREPARED_AUDIT,
                str(D.OLD_PATH.relative_to(ROOT)), str(D.old.BASE_METRICS.relative_to(ROOT)),
                protocol['runtime_path']]
    required += [str(p.relative_to(ROOT)) for p in HERE.glob('*.py')]
    required += [FIRST_FAILURE, DIAGNOSIS]
    required += [f'eval/src/horseracing_eval/{n}.py' for n in ('__init__', 'predictor', 'baselines', 'stage_discount')]
    for path in required:
        D.require(path in mapping, 'required_binding_missing')
    for path, expected in mapping.items():
        D.require(D.sha(root_path(path)) == expected, 'frozen_input_or_source_changed')
    for path, expected in PINNED.items():
        D.require(mapping.get(path) == expected, 'pinned_evidence_changed')
    failure, diagnosis = load_json(FIRST_FAILURE), load_json(DIAGNOSIS)
    D.require(mapping[FIRST_FAILURE] == '3e12ebde564f22ffe85a20e13aca8d1ae5466a1c641767a8990bdf3aec90e05b' and
              mapping[DIAGNOSIS] == '64570466469b53be36e5e58f324a96e59e2b02c5fcc73757564304c0d5006492' and
              failure['new_real_fits'] == 0 and failure['retry_count'] == 0 and
              diagnosis['status'] == 'CONFIRMED_OUT_OF_SCOPE_HORSE_NUMBER_DUPLICATE_GUARD_BEFORE_RELEVANCE_FILTER' and
              diagnosis['study_retry_executed'] is False, 'finite_single_retry_diagnosis_required')
    inventory, review = load_json(INVENTORY), load_json(REVIEW)
    D.require(inventory['status'] == 'PASS_SAVED_30CACHE_AND_COMPONENT_LINEAGE_READINESS_NOT_MODEL_VALIDATION' and
              inventory['cache_count'] == 30 and review['status'] == 'PASS_FOR_FINITE_SOURCE_AUTHORING_NOT_EXECUTION_OR_ADOPTION' and
              not review['blocking_findings'], 'readiness_or_review_missing')
    for path, expected in inventory['inputs_sha256'].items():
        D.require(mapping.get(path) == expected, 'readiness_closure_not_bound')
    for path, expected in review['inputs_sha256'].items():
        D.require(mapping.get(path) == expected, 'review_closure_not_bound')
    component_protocol, component_receipt = load_json(COMPONENT_PROTOCOL), load_json(COMPONENT_RECEIPT)
    D.require(component_receipt['status'] == 'PASS' and
              component_receipt['protocol_sha256'] == mapping[COMPONENT_PROTOCOL] and
              component_receipt['hashes']['mixture-preweight.parquet'] == mapping[D.COMPONENT_SOURCE] and
              component_protocol['config']['mixture']['members'] ==
              ['joint-42', 'joint-43', 'joint-44', 'anchor-42', 'anchor-43', 'anchor-44'], 'component_lineage')
    manifest, audit = load_json(PREPARED_MANIFEST), load_json(PREPARED_AUDIT)
    D.require(manifest['prepared.parquet'] == mapping[D.PREPARED] and audit['status'] == 'PASS', 'prepared_lineage')
    aa = load_json(ROOT_AA)
    D.require(aa['status'] == 'PASS_EXISTING_CORRECTED_COMPONENTS_TO_HIGHHIT_RAW_HEAD_AA' and
              aa['inputs_sha256'][D.COMPONENT_SOURCE] == mapping[D.COMPONENT_SOURCE], 'saved_head_AA_missing')
    D.require(D.old.L2 == .01 and D.old.BOUNDS == (-5., 5.) and
              D.old.OPTIONS == {'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8}, 'old_math_contract')


def annual_predictions(predictors, out):
    predictions, records = [], []
    for year in D.YEARS:
        years = list(range(D.TRAIN_START, year))
        train = predictors.loc[predictors.year.isin(years), D.MODEL_COLUMNS].reset_index(drop=True)
        test = predictors.loc[predictors.year.eq(year)].reset_index(drop=True).copy()
        D.model_frame(train, years, year, True)
        D.model_frame(test[D.MODEL_COLUMNS], [year], year, False)
        shared = D.statistics(train, years, year)
        # This dated projection reads only earlier training win teachers; current
        # application settlement projections are deferred until all six outputs seal.
        target = D.read_training_target(train, years, year)
        fitted = {}
        directory = out / 'models' / f'year-{year}'
        directory.mkdir(parents=True, exist_ok=False)
        D.write_json(directory / 'shared-statistics.json', shared)
        for arm in D.FEATURES:
            D.write_json(directory / f'{arm}-fit-attempt.json', {'model': arm, 'year': year,
                'train_years': years, 'optimizer_about_to_start': True, 'new_booster_fits': 0})
            record = D.fit_calibrator(train, target, arm, shared, years, year)
            record.update({'apply_from': str(test.race_date.min()), 'apply_through': str(test.race_date.max()),
                           'apply_rows': len(test), 'apply_races': int(test.race_id.nunique())})
            test[f'p_{arm}'] = D.apply_calibrator(test[D.MODEL_COLUMNS], record)
            D.write_json(directory / f'{arm}.json', record)
            fitted[arm] = record
            records.append(record)
        for key in ('mean', 'std', 'zero_std'):
            D.require(fitted['control'][key] == fitted['disagreement'][key][:2], 'shared_control_statistics')
        predictions.append(test)
    D.require(len(records) == 6, 'fit_budget_mismatch')
    return pd.concat(predictions, ignore_index=True), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    protocol_sha = D.sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    D.require(D.sha(args.protocol) == protocol_sha, 'protocol_changed')
    verify_protocol(protocol)
    before = runtime.verify(protocol)
    out = root_path(protocol['output_root'])
    D.require(not out.exists(), 'output_already_exists')
    out.mkdir(parents=True, exist_ok=False)
    D.write_json(out / 'runtime-before.json', before)
    D.write_json(out / 'fit-plan.json', {'planned_calibrator_fits': 6, 'new_booster_fits': 0,
        'new_stage_fits': 0, 'jobs': [{'year': y, 'model': a} for y in D.YEARS for a in D.FEATURES], **D.FLAGS})
    raw = pd.read_parquet(ROOT / D.PREPARED, columns=D.PREDICTORS,
                          filters=[('year', '>=', D.TRAIN_START), ('year', '<=', 2026)])
    components = pd.read_parquet(ROOT / D.COMPONENT_SOURCE, columns=D.COMPONENT_PROJECTION)
    components = scoped_components(raw, components)
    predictors, held = D.prepare_predictors(raw, components)
    del raw, components
    D.save_frame(out / 'predictor-inputs.parquet', predictors)
    D.save_frame(out / 'whole-field-disposition.parquet', held)
    runtime.verify(protocol)
    forecasts, models = annual_predictions(predictors, out)
    parameters = D.stage_parameters(load_json(D.STAGE_SOURCE))
    for arm in D.FEATURES:
        forecasts[f'p_{arm}_top2'], forecasts[f'p_{arm}_top3'] = D.display_heads(forecasts, f'p_{arm}', parameters)
    selections = E.select_bets(forecasts)
    forecast_receipt = D.save_frame(out / 'forecasts.parquet', forecasts)
    selection_receipt = D.save_frame(out / 'selection-keys.parquet', selections)
    seal = {'sealed_at_utc': datetime.now(timezone.utc).isoformat(),
            'all_prediction_and_selection_files_readback_exact': True,
            'application_settlement_projection_not_yet_read': True,
            'prior_training_y_win_for_later_years_already_read': True,
            'not_an_unseen_holdout': True,
            'files': {'forecasts': forecast_receipt, 'selections': selection_receipt}}
    seal_path = out / 'seal-before-settlement.json'
    D.write_json(seal_path, seal)
    forecasts = pd.read_parquet(out / 'forecasts.parquet')
    selections = pd.read_parquet(out / 'selection-keys.parquet')
    pd.testing.assert_frame_equal(selections, E.select_bets(forecasts), check_exact=True)
    settled = D.read_settlement(forecasts, seal_path)
    summary, decision, bets, daily, annual, quality_daily = E.evaluate(settled, selections, **E.BOOTSTRAP)
    summary.update({'retry_count': 1, 'first_failure_sha256': protocol['inputs_and_source_sha256'][FIRST_FAILURE],
                    'source_protocol_sha256': protocol_sha, 'plan_sha256': protocol['inputs_and_source_sha256'][PLAN],
                    'new_calibrator_fits': len(models), 'new_booster_fits': 0, 'new_stage_fits': 0,
                    'whole_field_disposition_counts': {str(k): int(v) for k, v in held.reason.value_counts().items()},
                    'forecast_and_selection_seal_sha256': D.sha(seal_path)})
    D.save_frame(out / 'scored-forecasts.parquet', settled)
    for name, frame in [('policy-bets.parquet', bets), ('policy-days.parquet', daily), ('quality-days.parquet', quality_daily)]:
        D.save_frame(out / name, frame)
    for name, value in [('summary.json', summary), ('decision.json', decision), ('annual.json', annual),
                        ('fit-ledger.json', {'completed_calibrator_fits': len(models), 'new_booster_fits': 0,
                                             'new_stage_fits': 0, 'records': models, **D.FLAGS})]:
        D.write_json(out / name, value)
    D.require(D.sha(args.protocol) == protocol_sha, 'protocol_changed')
    verify_protocol(protocol)
    D.write_json(out / 'runtime-after.json', runtime.verify(protocol))
    D.require(D.sha(args.protocol) == protocol_sha, 'protocol_changed')
    D.write_json(out / 'files-sha256.json', {str(p.relative_to(out)): D.sha(p)
                  for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps({'status': 'PASS_FINITE_DISAGREEMENT_EXPLORATORY_SCREEN', 'calibrator_fits': len(models),
                      'new_booster_fits': 0, 'joint_exploratory_candidate': decision['joint_exploratory_candidate'], **D.FLAGS}))


if __name__ == '__main__':
    main()
