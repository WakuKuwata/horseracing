"""Only newly introduced metadata/time eligibility; no model, network, or results."""
import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('forward_qualification', Path(__file__).with_name('observe_and_register.py'))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def fixture():
    old = {'race_id': '202605050208', 'post_time': '2026-11-08T04:50:00+00:00'}
    current = {**old, 'race_date': '2026-11-08', 'race_status': None}
    observation = {'whole_scope_rows_complete': True,
        'field': {'same_ID_number_status_multiset': True, 'same_started_ID_number_status_multiset': True,
                  'current_duplicate_horse_ID': False, 'current_duplicate_number': False},
        'timing': {'conservative_window_begin': '2026-11-08T04:25:00+00:00',
                   'conservative_window_end': '2026-11-08T04:25:01+00:00',
                   'saved_post_time': old['post_time']}}
    return old, current, observation, M.clock('2026-11-08T04:20:00+00:00'), M.clock('2026-11-08T04:26:00+00:00')


def test_queried_NULL_is_flagged_but_unqueried_status_rejected():
    old, current, obs, ready, reg = fixture()
    assert M.classify(old, current, obs, ready, reg)[:3] == ('QUALIFIED_SHADOW_QUALITY_ONLY', None, True)
    del current['race_status']
    with pytest.raises(ValueError, match='race-status-not-queried'):
        M.classify(old, current, obs, ready, reg)


def test_missing_current_post_field_change_and_nonprestart_are_held():
    old, current, obs, ready, reg = fixture()
    no_post = dict(current)
    del no_post['post_time']
    assert M.classify(old, no_post, obs, ready, reg)[1] == 'post_clock_missing_or_invalid'
    changed = copy.deepcopy(obs)
    changed['field']['same_ID_number_status_multiset'] = False
    assert M.classify(old, current, changed, ready, reg)[1] == 'current_whole_field_changed'
    for status in ['running', 'unrecognized']:
        assert M.classify(old, {**current, 'race_status': status}, obs, ready, reg)[1] == 'race_status_not_prestart'


def test_observation_after_ready_and30second_write_buffer():
    old, current, obs, ready, reg = fixture()
    assert M.classify(old, current, obs, M.clock(obs['timing']['conservative_window_begin']), reg)[1] == 'observation_not_strictly_after_new_forecast'
    assert M.classify(old, current, obs, ready, M.clock('2026-11-08T04:49:31+00:00'))[1] == 'less_than_fixed30second_registration_buffer'
    assert M.classify(old, current, obs, ready, M.clock('2026-11-08T04:49:30+00:00'))[0] == 'QUALIFIED_SHADOW_QUALITY_ONLY'
