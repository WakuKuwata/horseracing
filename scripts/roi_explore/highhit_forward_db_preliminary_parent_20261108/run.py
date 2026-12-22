"""Bounded parent: reviewed read-only credentials stay in memory/child ENV only."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = 'scripts/roi_explore/highhit_forward_db_preliminary_parent_20261108/run.py'
PROVIDER = 'scripts/roi_explore/highhit_pdf_official_provenance_readonly_20261108/launch.py'
PRODUCER = 'scripts/roi_explore/highhit_inventory_20261107.py'
CHILD = 'scripts/roi_explore/highhit_forward_evaluation_20261108/run.py'
REGISTRATION = 'artifacts/highhit-forward-evaluation-20261108/registration-first.json'
CAPTURE = 'artifacts/highhit-forward-capture-20261108/coordinator-private/run-first'
CHILD_OUTPUT = 'artifacts/highhit-forward-db-preliminary-20261108/coordinator-private/score-first'
PARENT_OUTPUT = 'artifacts/highhit-forward-db-preliminary-20261108/coordinator-private/parent-first'
REVIEW = 'artifacts/highhit-pdf-payout-fullfield-join-design-20261108/raw-producer-source-review.json'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def repository_path(name):
    value = Path(name)
    assert type(name) is str and not value.is_absolute() and '..' not in value.parts
    result = (ROOT / value).resolve()
    assert result.is_relative_to(ROOT)
    return result


def verify(mapping):
    for name, expected in mapping.items():
        assert sha(repository_path(name)) == expected


def verify_runtime(runtime):
    assert set(runtime) == {'python_executable', 'files_sha256', 'expected_version_recipe'}
    assert str(Path(sys.executable).resolve()) == runtime['python_executable']
    assert Path(sys.prefix).resolve() == (ROOT / 'training/.venv').resolve()
    for name, expected in runtime['files_sha256'].items():
        assert Path(name).is_absolute() and sha(name) == expected


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def run(protocol_path, output):
    protocol_sha = sha(protocol_path)
    protocol = json.loads(protocol_path.read_bytes())
    assert protocol['parent_recipe'] == 'highhit_forward_db_preliminary_parent_v1'
    assert output.resolve() == repository_path(PARENT_OUTPUT) and not output.exists()
    bindings = protocol['inputs_and_source_sha256']
    for name in [SOURCE, PROVIDER, PRODUCER, CHILD, REGISTRATION, CAPTURE + '/files-sha256.json', REVIEW, protocol['runtime_path']]:
        assert name in bindings
    verify(bindings)
    runtime = json.loads(repository_path(protocol['runtime_path']).read_bytes())
    verify_runtime(runtime)
    output.mkdir(parents=True, mode=0o700)
    phase = 'reviewed_provider_import'
    try:
        spec = importlib.util.spec_from_file_location('reviewed_readonly_secret_provider', repository_path(PROVIDER))
        provider = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = provider
        spec.loader.exec_module(provider)
        from psycopg.conninfo import conninfo_to_dict
        review = json.loads(repository_path(REVIEW).read_bytes())
        assert review['source_path'] == PRODUCER and bindings[PRODUCER] == review['source_sha256']
        phase = 'memory_only_provider'
        producer_bytes = repository_path(PRODUCER).read_bytes()
        secret = provider.select_literal(producer_bytes, bindings[PRODUCER])
        child_url = provider.encoded_child_url(secret, conninfo_to_dict)
        environment = provider.child_environment(os.environ, child_url)
        environment['PYTHONDONTWRITEBYTECODE'] = '1'
        for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
            environment[variable] = '1'
        del producer_bytes, secret, child_url
        argv = [str(ROOT / 'training/.venv/bin/python'), '-B', str(repository_path(CHILD)),
                '--registration', str(repository_path(REGISTRATION)), '--capture', str(repository_path(CAPTURE)),
                '--protocol', str(protocol_path.resolve()), '--out', str(repository_path(CHILD_OUTPUT))]
        phase = 'bounded_child_execution'
        code, stdout, stderr = provider.capture_child(argv, environment)
        del environment
        # Never persist or display unstructured pipes or any exception message.
        observed = None
        safe_child_failure = None
        for line in stdout.splitlines():
            try:
                candidate = json.loads(line)
            except Exception:
                continue
            keys = {'status', 'planned_races', 'admitted_decisions', 'result_states',
                    'can_adopt', 'eligible_for_formal_verdict', 'goal_achieved', 'new_fits'}
            if type(candidate) is dict and set(candidate) == keys:
                observed = candidate
            failure_keys = {'status', 'error_class', 'fixed_phase', 'traceback_frames_only',
                            'raw_exception_or_driver_message_saved', 'new_fits',
                            'new_native_predictions', 'can_adopt', 'goal_achieved'}
            if type(candidate) is dict and set(candidate) == failure_keys:
                frames = candidate['traceback_frames_only']
                if (candidate['status'] == 'STOP_FIRST_FAILURE_NO_AUTOMATIC_RETRY'
                        and candidate['raw_exception_or_driver_message_saved'] is False
                        and type(frames) is list and len(frames) <= 64
                        and all(type(item) is dict and set(item) == {'file', 'line', 'function'}
                                for item in frames)):
                    safe_child_failure = candidate
        raw_pipe_counts = {'stdout_bytes': len(stdout), 'stderr_bytes': len(stderr)}
        del stdout, stderr
        phase = 'post_execution_freeze'
        if safe_child_failure is not None:
            save(output / 'safe-child-failure-first.json', safe_child_failure)
        verify(bindings)
        verify_runtime(runtime)
        assert sha(protocol_path) == protocol_sha
        assert code == 0 and observed is not None
        assert observed['status'] == 'DB_PRELIMINARY' and observed['planned_races'] == 36
        assert observed['admitted_decisions'] == 29 and observed['can_adopt'] is False and observed['new_fits'] == 0
        assert observed['eligible_for_formal_verdict'] is False and observed['goal_achieved'] is False
        assert (type(observed['result_states']) is dict
                and set(observed['result_states']).issubset({'pending', 'settled', 'excluded'})
                and all(type(value) is int and value >= 0 for value in observed['result_states'].values())
                and sum(observed['result_states'].values()) == 36)
        result = {'status': 'PASS_BOUNDED_DB_PRELIMINARY_CHILD', 'child_aggregate': observed,
                  'protocol_sha256': protocol_sha, 'raw_pipes_not_persisted_or_displayed': True,
                  'raw_pipe_byte_counts': raw_pipe_counts, 'all_input_runtime_SHA_prepost_equal': True,
                  'parent_DB_calls': 0, 'credential_source_imported_or_executed': False,
                  'credentials_persisted_or_argv_exposed': False, 'child_output': CHILD_OUTPUT,
                  'evidence_tier': 'db_internal_consistency_only_not_authenticated_public_settlement',
                  'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}
        save(output / 'summary.json', result)
        print(json.dumps({'status': result['status'], 'child_aggregate': observed, 'can_adopt': False}))
        return 0
    except Exception as error:
        result = {'status': 'STOP_PARENT_OR_CHILD_NO_AUTOMATIC_RETRY', 'fixed_phase': phase,
                  'error_class': type(error).__name__, 'protocol_sha256': protocol_sha,
                  'raw_error_messages_or_pipes_persisted': False, 'parent_DB_calls': 0,
                  'can_adopt': False, 'goal_achieved': False}
        save(output / 'failure-first.json', result)
        print(json.dumps(result))
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args.protocol, args.out)
    except Exception as error:
        print(json.dumps({'status': 'STOP_BEFORE_PROVIDER_OR_QUERY', 'error_class': type(error).__name__,
                          'raw_exception_message_displayed': False, 'can_adopt': False}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
