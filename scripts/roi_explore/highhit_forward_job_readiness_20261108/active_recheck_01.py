"""One separate active-only scoped observation through the unchanged reviewed collector."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = 'scripts/roi_explore/highhit_forward_job_readiness_20261108/run.py'
BASE_SHA = 'e3c78fd32c9d89fd1abec177d41b6275e5ea35810ee9712efe7d843c313e8ae2'
PLAN = 'docs/plan/highhit-forward-active-job-readiness-20261108.md'
OUTPUT = 'artifacts/highhit-forward-job-readiness-20261108/run-active-recheck-01'
RECIPE = 'highhit_forward_scoped_active_job_metadata_v1'
SQL = """SELECT ingestion_job_id,source,job_type,scope,scope_value,status,
created_at,started_at,completed_at,processed_rows,skipped_rows,error_count,
COUNT(*) OVER() AS scoped_total FROM ingestion_jobs
WHERE ((scope='race' AND scope_value=ANY(%(rids)s))
OR (scope IN ('day','date') AND scope_value=%(day)s))
AND status IN ('queued','running')
ORDER BY created_at DESC,ingestion_job_id DESC LIMIT %(cap)s"""


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    raw = args.protocol.read_bytes()
    protocol_sha = hashlib.sha256(raw).hexdigest()
    p = json.loads(raw)
    bindings = p['inputs_and_source_sha256']
    own = str(Path(__file__).resolve().relative_to(ROOT))
    if (bindings.get(BASE) != BASE_SHA or sha(ROOT / BASE) != BASE_SHA
            or bindings.get(own) != sha(Path(__file__)) or PLAN not in bindings
            or p['output_root'] != OUTPUT or p['recipe'] != RECIPE):
        raise ValueError('fixed_active_caller_and_collector_required')
    for name, expected in bindings.items():
        relative = Path(name)
        path = (ROOT / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(ROOT) or sha(path) != expected:
            raise ValueError('fixed_closed_active_inputs_required')
    if sha(args.protocol) != protocol_sha:
        raise ValueError('active_protocol_changed')
    spec = importlib.util.spec_from_file_location('active_unchanged_job_collector', ROOT / BASE)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    base.OUTPUT = OUTPUT
    base.RECIPE = RECIPE
    base.JOB_SQL = SQL
    return base.main()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_ACTIVE_JOB_METADATA_GUARD_NO_AUTOMATIC_RETRY',
                          'error_class': type(error).__name__, 'raw_exception_or_secret_saved': False}))
        raise SystemExit(1)
