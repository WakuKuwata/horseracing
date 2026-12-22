"""Prospective capture guards and durable pair admission without a live database."""
from __future__ import annotations

import copy
import datetime as dt
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


B = module('forecast_adoption_capture_test_subject', HERE / 'capture.py')
C, H = B._dependencies()
DAY = dt.date(2026, 11, 8)
POST = dt.datetime(2026, 11, 8, 1, tzinfo=dt.timezone.utc)
AT = POST - dt.timedelta(minutes=10)
RID = '202605050101'
ENTRIES = [{'race_id': RID, 'horse_id': f'h{i}', 'horse_number': i + 1, 'entry_status': 'started'} for i in range(5)]
RACE = {'race_id': RID, 'race_date': DAY, 'post_time': POST, 'race_status': 'scheduled'}
ATTRS = [{'horse_id': f'h{i}'} for i in range(5)]
REG = {'capture': {'margin_seconds': 300, 'max_clock_skew_seconds': 5},
       'window': {'from': '2026-11-08', 'to': '2027-02-07'},
       'arms': {'control': {'model_version': 'F6'}, 'candidate': {'model_version': 'U12'}},
       'source_and_artifact_sha256': {'source.py': 'a' * 64}}


def target():
    return copy.deepcopy({'race': RACE, 'entries': ENTRIES, 'horse_attributes': ATTRS, 'result_presence_count': 0})


def test_capture_has_no_production_clock_or_day_injection_parameter():
    assert list(inspect.signature(B.capture).parameters) == ['registration_path', 'output_dir']


def test_window_and_publication_boundaries_are_inclusive_days_but_strict_margin():
    assert B.within_window(REG, DAY)
    assert B.within_window(REG, dt.date(2027, 2, 7))
    assert not B.within_window(REG, DAY - dt.timedelta(days=1))
    assert not B.within_window(REG, dt.date(2027, 2, 8))
    deadline = POST - dt.timedelta(seconds=300)
    assert B.before_deadline(deadline - dt.timedelta(microseconds=1), POST, 300)
    assert not B.before_deadline(deadline, POST, 300)
    assert not B.before_deadline(AT, POST.replace(tzinfo=None), 300)


@pytest.mark.parametrize('kind,reason', [
    ('count', 'target_results_present_or_presence_unknown'),
    ('unknown_count', 'target_results_present_or_presence_unknown'),
    ('status', 'race_not_confirmed_prestart'),
    ('clock', 'post_not_more_than_margin_ahead'),
    ('duplicate', 'invalid_started_field'),
])
def test_prestart_guards_cannot_admit_started_or_ambiguous_races(kind, reason):
    race, entries, count, at = copy.deepcopy(RACE), copy.deepcopy(ENTRIES), 0, AT
    if kind == 'count':
        count = 1
    elif kind == 'unknown_count':
        count = None
    elif kind == 'status':
        race['race_status'] = 'running'
    elif kind == 'clock':
        at = POST - dt.timedelta(seconds=300)
    else:
        entries.append(entries[0])
    assert reason in B.first_reasons(H.C, race, entries, day=DAY, at=at, result_count=count, margin_seconds=300)


def test_second_snapshot_rejects_cancellation_and_attribute_changes_without_partial_repair():
    first, fresh = target(), target()
    for record in (first, fresh):
        record['entries'].append({'race_id': RID, 'horse_id': 'h5', 'horse_number': 6, 'entry_status': 'started'})
        record['horse_attributes'].append({'horse_id': 'h5'})
    fresh['entries'][0]['entry_status'] = 'scratched'
    assert 'started_field_changed' in B.recheck_reasons(H.C, first, fresh, day=DAY, at=AT, ready=AT, margin_seconds=300)
    fresh = target()
    fresh['horse_attributes'][0]['owner_name'] = 'changed'
    assert 'model_static_inputs_changed' in B.recheck_reasons(H.C, first, fresh, day=DAY, at=AT, ready=AT, margin_seconds=300)


@pytest.mark.parametrize('active', [[], ['U12'], ['F6', 'another']])
def test_active_control_change_or_ambiguity_stops_the_study(active):
    with pytest.raises(ValueError, match='active_control_changed'):
        B._assert_active(active, 'F6')


def test_unreadable_active_status_is_not_treated_as_matching_control(monkeypatch):
    def unreadable(session):
        raise RuntimeError('connection-details-must-not-escape')
    monkeypatch.setattr(B, '_active_versions', unreadable)
    with pytest.raises(ValueError, match='^active_control_changed$'):
        B._confirm_active(None, 'F6')


def test_target_sql_contains_no_prices_and_result_values_are_forbidden():
    assert 'odds' not in B.RACE_SQL + B.ENTRY_SQL
    assert B.RESULT_COUNT_SQL == 'select count(*) from race_results where race_id=:rid'
    H.C.guard_sql('select count(*) from race_results where race_id=%(rid)s', {'rid': RID}, DAY)
    with pytest.raises(ValueError, match='result_select_without_prior_date_bound'):
        H.C.guard_sql('select finish_order from race_results', {}, DAY)


def sealing_contract(times):
    clock = iter(times)

    def publish(path, value):
        receipt = C.publish(path, value)
        return {**receipt, 'completed_at': next(clock).isoformat()}

    return SimpleNamespace(publish=publish, sha=C.sha)


@pytest.mark.parametrize('late', [False, True])
def test_seal_witnesses_actual_completion_publication_and_refuses_a_late_final_write(tmp_path, late):
    C.publish(tmp_path / 'first-snapshot.json', {})
    C.publish(tmp_path / 'fresh-snapshot.json', {})
    deadline = POST - dt.timedelta(seconds=300)
    done = deadline if late else AT + dt.timedelta(seconds=3)
    contract = sealing_contract([AT, AT + dt.timedelta(seconds=1), done, done + dt.timedelta(seconds=1)])
    helper = SimpleNamespace(C=H.C, now=lambda: AT)
    result = {'race_id': RID, 'forecast_ready_at': AT, 'regimes': {}}
    sealed = B._seal(contract, helper, REG, 'b' * 64, DAY, tmp_path, target(), result, target())
    seal, seal_receipt = sealed['record'], sealed['receipt']
    assert seal['eligible'] is not late
    assert seal['completion_sha256'] == C.sha(tmp_path / seal['completion_file'])
    completion = C.read_json(tmp_path / seal['completion_file'])
    status = C.read_json(tmp_path / completion['status_file'])
    assert completion['status_sha256'] == C.sha(tmp_path / completion['status_file'])
    assert status['pair_sha256'] == C.sha(tmp_path / status['pair_file'])
    assert seal_receipt['sha256'] == C.sha(tmp_path / seal_receipt['file'])
    assert seal['completion_durable_at'] == seal['completed_at']
    assert H.C.aware(seal_receipt['completed_at']) > H.C.aware(seal['completion_durable_at'])
    assert 'completion_preserved_after_deadline' in seal['reasons'] if late else not seal['reasons']


def test_late_seal_publication_cannot_admit_an_earlier_completed_prediction(tmp_path):
    C.publish(tmp_path / 'first-snapshot.json', {})
    C.publish(tmp_path / 'fresh-snapshot.json', {})
    deadline = POST - dt.timedelta(seconds=300)
    contract = sealing_contract([AT, AT + dt.timedelta(seconds=1), deadline - dt.timedelta(microseconds=1), deadline])
    sealed = B._seal(contract, SimpleNamespace(C=H.C, now=lambda: AT), REG, 'b' * 64, DAY,
                     tmp_path, target(), {'race_id': RID, 'forecast_ready_at': AT, 'regimes': {}}, target())
    assert sealed['record']['eligible']  # Completion itself was durable just before the boundary.
    assert not B.durable_pair_eligible(sealed, 300)  # The later witness missed that same boundary.


def test_outside_window_does_not_require_database_or_infer_and_stays_create_only(tmp_path, monkeypatch):
    reg = {**REG, 'records_root': str(tmp_path / 'records')}
    source = tmp_path / 'registration.json'
    C.publish(source, reg)
    contract = SimpleNamespace(load_registration=lambda _: reg, resolve=lambda value: Path(value),
                               sha=C.sha, publish=C.publish)
    helper = SimpleNamespace(C=H.C, now=lambda: AT - dt.timedelta(days=1))
    monkeypatch.setattr(B, '_dependencies', lambda: (contract, helper))
    monkeypatch.delenv('DATABASE_URL', raising=False)
    out = tmp_path / 'records' / 'run-1'
    result = B.capture(source, out)
    assert result['status'] == 'OUTSIDE_WINDOW' and not result['database_connected']
    assert not (out / 'first-snapshot.json').exists()
    with pytest.raises(FileExistsError):
        B.capture(source, out)


def test_persistent_active_stop_blocks_later_capture_without_database(tmp_path, monkeypatch):
    reg = {**REG, 'records_root': str(tmp_path / 'records')}
    source = tmp_path / 'registration.json'
    C.publish(source, reg)
    C.publish(tmp_path / 'active-control-stop.json', {'reason': 'active_control_changed'})
    contract = SimpleNamespace(load_registration=lambda _: reg, resolve=lambda value: Path(value),
                               sha=C.sha, publish=C.publish)
    monkeypatch.setattr(B, '_dependencies', lambda: (contract, SimpleNamespace(C=H.C, now=lambda: AT)))
    monkeypatch.delenv('DATABASE_URL', raising=False)
    assert B.capture(source, tmp_path / 'records' / 'run-2')['status'] == 'STOPPED_ACTIVE_CHANGE'


def test_inference_assembles_once_and_feeds_identical_normalized_inputs_and_lambdas_to_both_arms(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from horseracing_eval.stage_discount import StageDiscount
    from horseracing_features import builder
    from horseracing_serving import mixture_model, mixture_serving
    from horseracing_training.predictor import assemble_predictions
    columns = mixture_model.feature_profile()['full_columns']
    matrix = pd.DataFrame([{**dict.fromkeys(columns, 0.), 'race_id': RID, 'horse_id': row['horse_id'],
                            'horse_number': row['horse_number'], 'sex': '牡', 'weight': 450.,
                            'weight_diff': 0., 'career_starts': 0.} for row in ENTRIES])
    assembled, calls = [], []

    def assemble(*args, **kwargs):
        assembled.append(kwargs)
        return matrix.copy()

    monkeypatch.setattr(builder, 'assemble_feature_matrix', assemble)

    def predict(model, rid, rows, history, *, stage_discount):
        calls.append((model.model_version, rows.copy(), stage_discount))
        ids = rows.horse_id.tolist()
        return assemble_predictions(ids, np.array([.4, .25, .15, .12, .08]), eps=0., stage_discount=stage_discount), {}, {}, {}

    monkeypatch.setattr(mixture_serving, 'predict_mixture_race', predict)
    stages = {'preweight': StageDiscount(.9, .8, 100, 100, False), 'full': StageDiscount(.8, .7, 100, 100, False)}
    contract = SimpleNamespace(sha=C.sha, publish_frame=C.publish_frame, stages=lambda reg: stages)
    frames = {
        'races': pd.DataFrame([{'race_id': RID, 'race_date': DAY}]),
        'race_horses': pd.DataFrame(ENTRIES),
        'race_results': pd.DataFrame(columns=['race_id', 'horse_id']),
        'horses': pd.DataFrame(ATTRS),
    }
    raw_files = {name: C.publish_frame(tmp_path / f'raw-{name}.parquet', frame) for name, frame in frames.items()}
    models = {arm: SimpleNamespace(model_version=arm, feature_cols=columns,
              bundle=SimpleNamespace(sha256=arm, members=tuple(SimpleNamespace(model=SimpleNamespace(
                  booster=SimpleNamespace(params={'num_threads': 1}))) for _ in range(n))))
              for arm, n in [('control', 6), ('candidate', 12)]}
    result = B._infer(contract, SimpleNamespace(C=H.C, now=lambda: AT), REG, DAY, tmp_path,
                      {'raw_files': raw_files, 'targets': [target()]}, models)
    assert len(assembled) == 1 and len(calls) == 4
    pd.testing.assert_frame_equal(calls[0][1], calls[1][1])
    pd.testing.assert_frame_equal(calls[2][1], calls[3][1])
    assert calls[0][2] is calls[1][2] is stages['preweight']
    assert calls[2][2] is calls[3][2] is stages['full']
    assert calls[0][1].weight.isna().all() and calls[2][1].weight.eq(450.).all()
    assert result[RID]['native_prediction_calls'] == 36
    for regime in ('preweight', 'full'):
        saved = result[RID]['regimes'][regime]
        assert saved['native_prediction_calls'] == 18
        assert saved['arms']['control']['input_sha256'] == saved['arms']['candidate']['input_sha256']
