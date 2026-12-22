"""One later as-of snapshot through unchanged reviewed read-only collector."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = 'scripts/roi_explore/highhit_forward_db_refresh_20261108/run.py'
BASE_SHA = '1394818a1408860ea843eb7d6cc39ad484e369e8d21c3ef30cd626d840acaa63'
OUTPUT = 'artifacts/highhit-forward-db-refresh-20261108/coordinator-private/run-fourth'
NOT_BEFORE = datetime(2026, 11, 8, 5, 50, tzinfo=timezone.utc)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    protocol_sha = sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    own = str(Path(__file__).resolve().relative_to(ROOT))
    bindings = protocol['inputs_and_source_sha256']
    if protocol['output_root'] != OUTPUT or sha(ROOT/BASE) != bindings.get(BASE) or bindings.get(BASE) != BASE_SHA:
        raise ValueError('fixed_old_source_and_new_output_required')
    if bindings.get(own) != sha(Path(__file__)) or sha(args.protocol) != protocol_sha:
        raise ValueError('fixed_caller_and_protocol_required')
    for name, expected in bindings.items():
        path = Path(name)
        resolved = (ROOT/path).resolve()
        if path.is_absolute() or '..' in path.parts or not resolved.is_relative_to(ROOT) or sha(resolved) != expected:
            raise ValueError('fixed_relative_input_required')
    entered = datetime.now(timezone.utc)
    if entered < NOT_BEFORE:
        print(json.dumps({'status': 'STOP_BEFORE_FIXED_TIME_NO_DB', 'DB_calls': 0}))
        return 1
    spec = importlib.util.spec_from_file_location('fourth_unchanged_db_refresh', ROOT/BASE)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    base.OUTPUT = OUTPUT  # Sole collector configuration change.
    result = base.main()
    if result:
        return result
    if sha(args.protocol) != protocol_sha:
        raise ValueError('protocol_changed')
    summary = json.loads((ROOT/OUTPUT/'summary.json').read_text())
    if not 0 < summary['SQL_attempted_all_commands'] <= 169:
        raise ValueError('SQL_count_outside_fixed_bound')
    receipt = {
            'status': 'ONE_LATER_ASOF_COMPLETED_WITH_UNCHANGED_COLLECTOR',
            'entered_at_utc': entered.isoformat(), 'not_before_utc': NOT_BEFORE.isoformat(),
            'source_protocol_sha256': protocol_sha, 'base_source_sha256': BASE_SHA,
            'output_root': OUTPUT, 'collector_configuration_changes': ['OUTPUT'],
            'collector_main_calls': 1, 'SQL_count': summary['SQL_attempted_all_commands'],
            'new_fits': 0, 'native_predictions': 0, 'DB_writes': 0, 'HTTP_requests': 0,
            'can_adopt': False, 'eligible_for_formal_verdict': False, 'goal_achieved': False}
    with (ROOT/'artifacts/highhit-forward-db-refresh-20261108/caller-fourth-receipt.json').open('x') as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_FOURTH_SNAPSHOT_NO_AUTOMATIC_RETRY',
                          'error_class': type(error).__name__, 'raw_error_or_credentials_displayed': False,
                          'new_fits': 0, 'can_adopt': False, 'goal_achieved': False}))
        raise SystemExit(1)
