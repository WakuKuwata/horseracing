# ruff: noqa: E402 -- set numerical thread limits before importing native dependencies.
"""New fixed F6/U12 prospective pairs; file-only, actual JST today, no target labels/prices.

This registration replaces the new forecast-adoption trial only. Study 133 and ACTIVE are
never modified. Historical source loading remains bounded at D-1; the two arms share one
captured raw frame and one feature assembly. Model outputs are not repaired after a scratch.
"""
from __future__ import annotations

import os
for _thread in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_thread] = '1'

import argparse
import copy
import dataclasses
import datetime as dt
import importlib.util
from pathlib import Path
import re
import shutil

UTC = dt.timezone.utc
JST = dt.timezone(dt.timedelta(hours=9))
RECIPE = 'forecast_adoption_pair_v1'
RACE_COLUMNS = ('race_id', 'race_date', 'venue_code', 'distance', 'track_type', 'going',
                'weather', 'race_class', 'race_number', 'prize_money', 'post_time', 'race_status')
ENTRY_COLUMNS = ('race_id', 'horse_id', 'age', 'sex', 'frame', 'horse_number', 'jockey_id',
                 'trainer_id', 'weight', 'weight_diff', 'jockey_weight', 'entry_status', 'running_style')
RACE_SQL = 'select ' + ','.join(RACE_COLUMNS) + ' from races where race_date=:day order by post_time,race_id'
ENTRY_SQL = 'select ' + ','.join(ENTRY_COLUMNS) + ' from race_horses where race_id=:rid order by horse_number,horse_id'
RESULT_COUNT_SQL = 'select count(*) from race_results where race_id=:rid'
ACTIVE_SQL = "select model_version from model_versions where adoption_status='active' order by model_version"


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dependencies():
    here = Path(__file__).resolve().parent
    contract = _module(here / 'contract.py', 'forecast_adoption_capture_contract')
    helper = _module(here.parent / 'highhit_forward_capture_20261107/retry01.py',
                     'forecast_adoption_readonly_snapshot_helpers')
    return contract, helper


def within_window(reg, day):
    return dt.date.fromisoformat(reg['window']['from']) <= day <= dt.date.fromisoformat(reg['window']['to'])


def before_deadline(completed, post_time, margin_seconds):
    if not isinstance(completed, dt.datetime) or completed.tzinfo is None:
        return False
    try:
        post = dt.datetime.fromisoformat(post_time) if isinstance(post_time, str) else post_time
        return post is not None and post.tzinfo is not None and completed < post - dt.timedelta(seconds=margin_seconds)
    except (TypeError, ValueError):
        return False


def durable_pair_eligible(sealed, margin_seconds):
    try:
        completed = dt.datetime.fromisoformat(sealed['receipt']['completed_at'])
        return sealed['record']['eligible'] is True and before_deadline(
            completed, sealed['record']['post_time'], margin_seconds)
    except (KeyError, TypeError, ValueError):
        return False


def first_reasons(guards, race, entries, *, day, at, result_count, margin_seconds):
    reasons = []
    rid = race.get('race_id')
    if not isinstance(rid, str) or len(rid) != 12 or not rid.isdigit():
        reasons.append('invalid_race_id')
    date = race.get('race_date')
    if str(date)[:10] != day.isoformat():
        reasons.append('wrong_race_day')
    if not before_deadline(at, race.get('post_time'), margin_seconds):
        reasons.append('post_not_more_than_margin_ahead')
    status = guards.status_reason(race)
    if status:
        reasons.append(status)
    if type(result_count) is not int or result_count != 0:
        reasons.append('target_results_present_or_presence_unknown')
    try:
        guards.field(entries)
    except (KeyError, TypeError, ValueError):
        reasons.append('invalid_started_field')
    return sorted(set(reasons))


def recheck_reasons(guards, first, fresh, *, day, at, ready, margin_seconds):
    if fresh.get('race') is None:
        return ['race_missing']
    reasons = first_reasons(guards, fresh['race'], fresh['entries'], day=day, at=at,
                            result_count=fresh['result_presence_count'], margin_seconds=margin_seconds)
    if ready > at:
        reasons.append('forecast_not_ready_at_recheck')
    try:
        if guards.field(first['entries']) != guards.field(fresh['entries']):
            reasons.append('started_field_changed')
        if guards.static_digest(first['race'], first['entries'], first['horse_attributes']) != guards.static_digest(
            fresh['race'], fresh['entries'], fresh['horse_attributes']
        ):
            reasons.append('model_static_inputs_changed')
    except (KeyError, TypeError, ValueError):
        reasons.append('invalid_static_inputs')
    return sorted(set(reasons))


def _write(contract, helper, path, value):
    receipt = contract.publish(path, helper.C.encode(value))
    return {**receipt, 'file': Path(path).name}


def _active_versions(session):
    from sqlalchemy import text
    return list(session.execute(text(ACTIVE_SQL)).scalars())


def _assert_active(versions, control):
    if versions != [control]:
        raise ValueError('active_control_changed')


def _confirm_active(session, control):
    try:
        versions = _active_versions(session)
    except Exception:
        # Unknown is not permission to carry on under a claim that F6 remains current.
        raise ValueError('active_control_changed') from None
    _assert_active(versions, control)
    return versions


def _first_snapshot(contract, helper, reg, day, out):
    """retry01's bounded raw-frame capture, with a whole-day roster and no target price SELECT."""
    import pandas as pd
    from sqlalchemy import text
    from horseracing_features.loader import Frames, load_frames
    ledger = []
    engine = helper._engine(day, ledger)
    conn, transaction, session, proof = helper._snapshot(engine)
    try:
        helper.C.day_is_today(day, proof['snapshot_begin'])
        active = _confirm_active(session, reg['arms']['control']['model_version'])
        races = [dict(row) for row in session.execute(text(RACE_SQL), {'day': day}).mappings()]
        targets, coverage = [], []
        observed = max(proof['host_after_clock'], proof['db_wall_at_open'])
        for race in races:
            rid = race['race_id']
            entries = [dict(row) for row in session.execute(text(ENTRY_SQL), {'rid': rid}).mappings()]
            count = session.execute(text(RESULT_COUNT_SQL), {'rid': rid}).scalar_one()
            reasons = first_reasons(helper.C, race, entries, day=day, at=observed, result_count=count,
                                    margin_seconds=reg['capture']['margin_seconds'])
            coverage.append({'race_id': rid, 'post_time': race['post_time'], 'target': not reasons,
                             'reasons': reasons, 'result_presence_count': count})
            if not reasons:
                targets.append({'race': race, 'entries': entries, 'result_presence_count': count})
        raw_files = {}
        if targets:
            frames = load_frames(session, end_date=day - dt.timedelta(days=1))
            if not pd.to_datetime(frames.races.race_date).lt(pd.Timestamp(day)).all():
                raise ValueError('history_frame_contains_today_or_future')
            if not set(frames.race_results.race_id) <= set(frames.races.race_id):
                raise ValueError('history_results_outside_prior_races')
            accepted = []
            for target in targets:
                ids = {horse for horse, _ in helper.C.field(target['entries'])}
                attrs = frames.horses.loc[frames.horses.horse_id.isin(ids), list(helper.C.HORSE_ATTRIBUTES)]
                if set(attrs.horse_id) != ids or attrs.horse_id.duplicated().any():
                    record = next(row for row in coverage if row['race_id'] == target['race']['race_id'])
                    record.update(target=False, reasons=['target_horse_attributes_missing'])
                    continue
                target['horse_attributes'] = attrs.sort_values('horse_id').to_dict('records')
                target['static_digest'] = helper.C.static_digest(target['race'], target['entries'], target['horse_attributes'])
                accepted.append(target)
            targets = accepted
            if targets:
                _write(contract, helper, out / 'raw-target-sql-before-coercion.json', {'targets': targets,
                       'numeric_conversion': 'DataFrame.from_records(coerce_float=True), matching load_frames/read_sql'})
                target_races = pd.DataFrame.from_records([t['race'] for t in targets], coerce_float=True)
                target_races['race_date'] = pd.to_datetime(target_races.race_date)
                target_entries = pd.DataFrame.from_records([e for t in targets for e in t['entries']], coerce_float=True)
                combined = Frames(pd.concat([frames.races, target_races], ignore_index=True),
                                  pd.concat([frames.race_horses, target_entries], ignore_index=True),
                                  frames.race_results, frames.horses)
                for name in ('races', 'race_horses', 'race_results', 'horses'):
                    raw_files[name] = contract.publish_frame(out / f'raw-{name}.parquet', getattr(combined, name))
        close_clock = helper._finish_snapshot_clock(session, proof)
        first = {'proof': proof, 'clock_close': close_clock, 'active_versions': active,
                 'targets': targets, 'raw_files': raw_files, 'sql': ledger,
                 'historical_results_read_through': (day - dt.timedelta(days=1)).isoformat(),
                 'target_result_values_read': False, 'target_price_values_read': False}
        _write(contract, helper, out / 'first-snapshot.json', first)
        _write(contract, helper, out / 'coverage.json', {
            'kind': 'forecast_adoption_coverage_v1', 'registration_sha256': contract.sha(out / 'registration.json'),
            'day': day, 'snapshot_at': proof['snapshot_begin'], 'races': coverage,
            'target_race_ids': [t['race']['race_id'] for t in targets],
        })
        return first
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        conn.close()
        engine.dispose()


def _mirror_models(contract, helper, reg, out):
    mirrored = copy.deepcopy(reg)
    files = {}
    for arm, details in reg['arms'].items():
        source = contract.resolve(details['package_dir'])
        manifest = contract.read_json(source / 'bundle.json')
        paths = ['metadata.json', 'bundle.json'] + [
            f"{member['artifact_dir']}/{name}" for member in manifest['members'] for name in member['files']
        ]
        target = out / 'frozen-model-repo' / arm
        for relative in paths:
            src, dest = source / relative, target / relative
            if src.is_symlink() or not src.resolve().is_relative_to(source):
                raise ValueError('model_path_escape_or_symlink')
            expected = contract.sha(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with src.open('rb') as incoming, dest.open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            helper._sync_dir(dest.parent)
            if contract.sha(dest) != expected:
                raise ValueError('model_copy_changed')
            dest.chmod(0o444)
            files[str(dest.relative_to(out))] = expected
        mirrored['arms'][arm]['package_dir'] = str(target)
    _write(contract, helper, out / 'model-copy-receipt.json', {'files': files, 'new_fits': 0})
    return mirrored, files


def _check_models_prior(helper, models, reg, day, contract):
    for model in models.values():
        if model.coefficient_year != 2026 or model.coefficient_grace_years != 1 or day.year not in (2026, 2027):
            raise ValueError('fixed_2026_coefficient_carry_contract_changed')
        for metadata in [model.bundle.manifest, *(member.model.metadata for member in model.bundle.members)]:
            for value in helper.C.metadata_cutoffs(metadata).values():
                if dt.date.fromisoformat(value[:10]) >= day:
                    raise ValueError('model_cutoff_not_prior')
    source = contract.read_json(contract.resolve(reg['stage']['path']))
    cutoffs = helper.C.metadata_cutoffs(source)
    if not cutoffs or any(dt.date.fromisoformat(value[:10]) >= day for value in cutoffs.values()):
        raise ValueError('fixed_stage_cutoff_missing_or_not_prior')


def _infer(contract, helper, reg, day, out, first, models):
    import pandas as pd
    from horseracing_features.builder import assemble_feature_matrix
    from horseracing_features.loader import Frames
    from horseracing_serving.mixture_model import prepare_race_inputs
    from horseracing_serving.mixture_serving import history_for, assert_history_matches_features, predict_mixture_race
    values = {}
    for name, receipt in first['raw_files'].items():
        path = out / f'raw-{name}.parquet'
        if contract.sha(path) != receipt['sha256']:
            raise ValueError('raw_snapshot_changed')
        values[name] = pd.read_parquet(path)
    frames = Frames(**values)
    columns = models['control'].feature_cols
    if columns != models['candidate'].feature_cols or len(columns) != 138:
        raise ValueError('arms_do_not_share_registered_138_input')
    targets = first['targets']
    matrix = assemble_feature_matrix(frames, start_date=day, end_date=day, wanted=frozenset(columns),
                                     target_race_ids=frozenset(t['race']['race_id'] for t in targets), use_materialized=False)
    matrix = matrix[['race_id', 'horse_id', *columns]].copy()
    matrix['race_date'] = day.isoformat()
    raw_history = frames.race_horses[['race_id', 'horse_id', 'entry_status']].merge(
        frames.races[['race_id', 'race_date']], on='race_id', validate='many_to_one')
    stages = contract.stages(reg)
    results, all_rows = {}, []
    for target in targets:
        rid = target['race']['race_id']
        field = helper.C.field(target['entries'])
        regimes = {}
        for regime in ('preweight', 'full'):
            inputs, regime_audit = prepare_race_inputs(matrix, rid, 'preweight' if regime == 'preweight' else 'serving')
            if sorted(zip(inputs.horse_id, inputs.horse_number.astype(int))) != field:
                raise ValueError('feature_started_field_mismatch')
            history = history_for(inputs, raw_history)
            assert_history_matches_features(inputs, history)
            input_path = out / f'features-{rid}-{regime}.parquet'
            input_receipt = contract.publish_frame(input_path, inputs)
            history_path = out / f'history-{rid}-{regime}.parquet'
            history_receipt = contract.publish_frame(history_path, history)
            arms = {}
            for arm in ('control', 'candidate'):
                model = models[arm]
                if any(member.model.booster.params.get('num_threads') != 1 for member in model.bundle.members):
                    raise ValueError('native_threads_not_one')
                predicted, _, _, audit = predict_mixture_race(model, rid, inputs.copy(), raw_history,
                                                              stage_discount=stages[regime])
                if set(predicted) != {horse for horse, _ in field}:
                    raise ValueError('prediction_started_field_mismatch')
                rows = [{'horse_id': horse, 'horse_number': number, 'p_win': float(predicted[horse].win),
                         'p_top2': float(predicted[horse].top2), 'p_top3': float(predicted[horse].top3),
                         'p_place': float(predicted[horse].top2 if len(field) <= 7 else predicted[horse].top3)}
                        for horse, number in field]
                helper.C.validate_heads(rows)
                arms[arm] = {'model_version': model.model_version, 'bundle_sha256': model.bundle.sha256,
                             'input_sha256': input_receipt['sha256'], 'rows': rows, 'audit': audit,
                             'native_prediction_calls': len(model.bundle.members)}
                all_rows.extend({'race_id': rid, 'regime': regime, 'arm': arm, **row} for row in rows)
            regimes[regime] = {'input_file': input_path.name, 'input_sha256': input_receipt['sha256'],
                              'history_file': history_path.name, 'history_sha256': history_receipt['sha256'],
                              'regime_audit': regime_audit, 'arms': arms, 'native_prediction_calls': 18}
        results[rid] = {'race_id': rid, 'regimes': regimes,
                        'started_field': [{'horse_id': h, 'horse_number': n} for h, n in field],
                        'stage_discount': {k: dataclasses.asdict(v) for k, v in stages.items()},
                        'forecast_ready_at': helper.now(), 'native_prediction_calls': 36}
    if all_rows:
        contract.publish_frame(out / 'predictions.parquet', pd.DataFrame.from_records(all_rows))
    return results


def _fresh_snapshot(contract, helper, reg, day, out, first):
    from sqlalchemy import text
    ledger = []
    engine = helper._engine(day, ledger)
    conn, transaction, session, proof = helper._snapshot(engine)
    try:
        helper.C.day_is_today(day, proof['snapshot_begin'])
        active = _confirm_active(session, reg['arms']['control']['model_version'])
        records = {}
        for target in first['targets']:
            rid = target['race']['race_id']
            race = session.execute(text('select ' + ','.join(RACE_COLUMNS) + ' from races where race_id=:rid'),
                                   {'rid': rid}).mappings().one_or_none()
            entries = [dict(row) for row in session.execute(text(ENTRY_SQL), {'rid': rid}).mappings()]
            count = session.execute(text(RESULT_COUNT_SQL), {'rid': rid}).scalar_one()
            ids = [horse for horse, _ in helper.C.field(target['entries'])]
            attrs = [dict(row) for row in session.execute(text(helper.HORSE_ATTRIBUTES_SQL), {'horse_ids': ids}).mappings()]
            records[rid] = {'race': None if race is None else dict(race), 'entries': entries,
                            'result_presence_count': count, 'horse_attributes': attrs}
        close = helper._finish_snapshot_clock(session, proof)
        _write(contract, helper, out / 'fresh-snapshot.json', {'proof': proof, 'clock_close': close,
               'records': records, 'active_versions': active, 'sql': ledger})
        return records
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        conn.close()
        engine.dispose()


def _seal(contract, helper, reg, registration_sha, day, out, target, result, fresh):
    rid = result['race_id']
    margin = reg['capture']['margin_seconds']
    ready = helper.now()  # Taken after both arms' persisted common inputs and predictions.
    reasons = recheck_reasons(helper.C, target, fresh, day=day, at=ready, ready=result['forecast_ready_at'],
                              margin_seconds=margin)
    post = fresh['race'].get('post_time') if fresh['race'] is not None else None
    common = {'recipe': RECIPE, 'day': day, 'race_id': rid, 'registration_sha256': registration_sha}
    pair_file = f'pair-{rid}.json'
    pair = {**common, **result, 'forecast_ready_at': ready,
            'first_snapshot_sha256': contract.sha(out / 'first-snapshot.json'),
            'fresh_snapshot_sha256': contract.sha(out / 'fresh-snapshot.json'),
            'source_binding_sha256': helper.C.digest(reg['source_and_artifact_sha256']),
            'new_fits': 0, 'target_result_values_read': False, 'target_price_values_read': False,
            'race_status_unknown': fresh['race'] is None or fresh['race'].get('race_status') in (None, '', 'unknown'),
            'result_presence_count': fresh.get('result_presence_count')}
    pair_receipt = _write(contract, helper, out / pair_file, pair)
    pair_done = helper.C.aware(pair_receipt['completed_at'])
    if not before_deadline(pair_done, post, margin):
        reasons.append('pair_preserved_after_deadline')
    status_file = f'pair-status-{rid}.json'
    status_receipt = _write(contract, helper, out / status_file, {
        **common, 'pair_file': pair_file, 'pair_sha256': pair_receipt['sha256'],
        'pair_completed_at': pair_done, 'ready_at': ready, 'post_time': post,
        'eligible_before_completion': not reasons, 'reasons': sorted(set(reasons)),
    })
    status_done = helper.C.aware(status_receipt['completed_at'])
    if not before_deadline(status_done, post, margin):
        reasons.append('status_preserved_after_deadline')
    completion_file = f'completion-{rid}.json'
    completion_receipt = _write(contract, helper, out / completion_file, {
        **common, 'pair_file': pair_file, 'pair_sha256': pair_receipt['sha256'],
        'status_file': status_file, 'status_sha256': status_receipt['sha256'],
        'completed_at': status_done, 'post_time': post, 'eligible': not reasons,
        'reasons': sorted(set(reasons)), 'durable_completion_requires_seal_receipt': True,
    })
    completion_done = helper.C.aware(completion_receipt['completed_at'])
    if not before_deadline(completion_done, post, margin):
        reasons.append('completion_preserved_after_deadline')
    seal = {**common, 'completion_file': completion_file, 'completion_sha256': completion_receipt['sha256'],
            'completed_at': completion_done, 'completion_durable_at': completion_done,
            'post_time': post, 'eligible': not reasons,
            'reasons': sorted(set(reasons))}
    seal_receipt = _write(contract, helper, out / f'seal-{rid}.json', seal)
    return {'record': helper.C.encode(seal), 'receipt': seal_receipt}


def capture(registration_path, output_dir):
    contract, helper = _dependencies()
    registration_path, out = Path(registration_path).resolve(), Path(output_dir).resolve()
    reg = contract.load_registration(registration_path)
    records_root = contract.resolve(reg['records_root'])
    if not out.is_relative_to(records_root) or out == records_root:
        raise ValueError('capture_output_must_be_inside_records_root')
    out.mkdir(parents=True, exist_ok=False)
    registration_sha = contract.sha(registration_path)
    _write(contract, helper, out / 'registration.json', reg)
    day = helper.now().astimezone(JST).date()
    base = {'recipe': RECIPE, 'day': day, 'registration_sha256': registration_sha,
            'new_fits': 0, 'database_writes': 0, 'target_result_values_read': False,
            'target_price_values_read': False, 'roi_values_read': False, 'study_133_changed': False,
            'active_changed_by_capture': False}
    stop_path = registration_path.parent / 'active-control-stop.json'
    if stop_path.exists() or not within_window(reg, day):
        report = {**base, 'status': 'STOPPED_ACTIVE_CHANGE' if stop_path.exists() else 'OUTSIDE_WINDOW',
                  'database_connected': False, 'eligible_pairs': 0}
        _write(contract, helper, out / 'report.json', report)
        return helper.C.encode(report)
    database_url = os.environ.get('DATABASE_URL')
    if not database_url:
        raise ValueError('DATABASE_URL_required')
    helper.DATABASE = database_url
    helper.C.MAX_CLOCK_SKEW_SECONDS = reg['capture']['max_clock_skew_seconds']
    try:
        mirrored, model_files = _mirror_models(contract, helper, reg, out)
        models = contract.load_models(mirrored)
        _check_models_prior(helper, models, reg, day, contract)
        first = _first_snapshot(contract, helper, reg, day, out)
        results = _infer(contract, helper, reg, day, out, first, models) if first['targets'] else {}
        fresh = _fresh_snapshot(contract, helper, reg, day, out, first) if results else {}
        sealed = [_seal(contract, helper, reg, registration_sha, day, out, target,
                       results[target['race']['race_id']], fresh[target['race']['race_id']])
                 for target in first['targets']]
        seals = [item['record'] for item in sealed]
        seal_receipts = {item['record']['race_id']: item['receipt'] for item in sealed}
        if any(contract.sha(out / name) != expected for name, expected in model_files.items()):
            raise ValueError('immutable_model_mirror_changed')
        contract.load_registration(registration_path)
        report = {**base, 'status': 'CAPTURED', 'database_connected': True,
                  'target_races': len(first['targets']),
                  'eligible_pairs': sum(durable_pair_eligible(item, reg['capture']['margin_seconds']) for item in sealed),
                  'native_prediction_calls': sum(r['native_prediction_calls'] for r in results.values()),
                  'historical_results_read_through': (day - dt.timedelta(days=1)).isoformat(),
                  'seals': seals, 'seal_receipts': seal_receipts,
                  'seal_receipts_witness_each_seal_durable_publication': True,
                  'report_does_not_claim_to_be_published_at_the_seal_times': True,
                  'finished_at': helper.now()}
        _write(contract, helper, out / 'clock.json', {'actual_host_clocks': helper.CLOCKS})
        _write(contract, helper, out / 'report.json', report)
        return helper.C.encode(report)
    except Exception as exc:
        active_changed = isinstance(exc, ValueError) and str(exc) == 'active_control_changed'
        if active_changed and not stop_path.exists():
            _write(contract, helper, stop_path, {**base, 'reason': 'active_control_changed', 'at': helper.now()})
        # Do not serialize raw database exception messages: they may contain connection details.
        safe_reason = str(exc) if isinstance(exc, ValueError) and re.fullmatch('[a-z][a-z0-9_]*', str(exc)) else type(exc).__name__
        _write(contract, helper, out / 'failure.json', {**base, 'status': 'STOPPED_ACTIVE_CHANGE' if active_changed else 'FAIL',
               'reason': safe_reason, 'at': helper.now()})
        if active_changed:
            return helper.C.encode({**base, 'status': 'STOPPED_ACTIVE_CHANGE', 'eligible_pairs': 0})
        raise RuntimeError('forecast_capture_failed_see_failure_receipt') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    capture(args.registration, args.output)


if __name__ == '__main__':
    main()
