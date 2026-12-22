"""One separately armed measurement using the unchanged five-SELECT collector."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = 'scripts/roi_explore/highhit_forward_price_observation_20261108/run.py'
ARM = 'artifacts/highhit-forward-price-observation-20261108/near-post-arming-first.json'
ARM_SHA = '3fb1f6ef10ed38f6482e12df7a1b438c1669b495cc5ce16b71e0bc9f76d14542'
OUTPUT = 'artifacts/highhit-forward-price-observation-20261108/coordinator-private/near-post-first'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('armed_unchanged_price_observer', ROOT/BASE)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    protocol_sha = base.sha(args.protocol)
    p, arm = json.loads(args.protocol.read_text()), base.read(ARM)
    bindings = p['inputs_and_source_sha256']
    own = str(Path(__file__).resolve().relative_to(ROOT))
    base.require(bindings.get(ARM) == ARM_SHA == base.sha(ROOT/ARM), 'fixed_arming_required')
    base.require(bindings.get(BASE) == base.sha(ROOT/BASE) == '73c63480607ebccdb1d8dd8eee9a73be76d763cf03e459f3824b44da1e2ce904'
                 and bindings.get(own) == base.sha(Path(__file__)), 'fixed_sources_required')
    base.require(arm['target_race_id'] == '202603030205' and arm['new_output_root'] == p['output_root'] == OUTPUT,
                 'fixed_target_and_output_required')
    for name, digest in arm['input_sha256'].items():
        base.require(bindings.get(name) == digest == base.sha(ROOT/name), 'armed_capture_changed')
    begin, end, entered = base.clock(arm['window_begin_utc']), base.clock(arm['window_end_exclusive_utc']), base.now()
    output = ROOT/OUTPUT
    if not begin <= entered < end:
        output.mkdir(parents=True, exist_ok=False)
        base.save(output/'armed-window-receipt.json', {'status': 'MISS_NO_DB_NO_TARGET_SUBSTITUTION',
            'checked_at': entered, 'arming_sha256': ARM_SHA, 'source_protocol_sha256': protocol_sha,
            'DB_queries': 0, 'new_fits': 0, **base.FLAGS})
        print(json.dumps({'status': 'MISS_NO_DB_NO_TARGET_SUBSTITUTION', 'DB_queries': 0, **base.FLAGS}))
        return 0
    base.OUTPUT = OUTPUT  # Sole collector setting change: a distinct immutable output.
    code = base.main()
    if code:
        return code
    raw = json.loads((output/'raw-price-snapshot.json').read_text())
    observation = json.loads((output/'observation.json').read_text())
    opened = min(base.clock(raw['opening']['db_wall']), base.clock(raw['SQL'][0]['host_before']))
    closed = max(base.clock(raw['closing']['db_wall']), base.clock(raw['SQL'][-1]['host_after']))
    target = next(r for r in observation['observations'] if r['race_id'] == arm['target_race_id'])
    inside = begin <= opened <= closed < end
    before = target['timing']['phase'] == 'BEFORE_BOTH_POSTS'
    base.require(base.sha(args.protocol) == protocol_sha and base.sha(ROOT/ARM) == ARM_SHA, 'protocol_or_arm_changed')
    status = 'PASS_WITHIN_ARMED_NEAR_POST_WINDOW' if inside and before else 'OBSERVED_BUT_ARMED_WINDOW_NOT_MET'
    base.save(output/'armed-window-receipt.json', {'status': status, 'arming_sha256': ARM_SHA,
        'source_protocol_sha256': protocol_sha, 'target_race_id': arm['target_race_id'],
        'entered_at': entered, 'observed_begin': opened, 'observed_end': closed,
        'whole_observation_inside_armed_window': inside, 'target_BEFORE_BOTH_POSTS': before,
        'raw_snapshot_sha256': base.sha(output/'raw-price-snapshot.json'),
        'no_target_substitution_or_repeated_collection': True, 'new_fits': 0, **base.FLAGS})
    print(json.dumps({'status': status, 'whole_window_inside': inside, 'target_before_both_posts': before, **base.FLAGS}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'STOP_ARMED_PRICE_MEASUREMENT_NO_RETRY', 'error_class': type(error).__name__,
                          'raw_error_displayed': False, 'can_adopt': False}))
        raise SystemExit(1)
