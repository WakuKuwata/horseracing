"""Release preparation invariants, using only synthetic files and no model fitting."""
from __future__ import annotations
import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest

FILE = Path(__file__).resolve().parents[1] / 'jrdb_production183/release.py'
spec = importlib.util.spec_from_file_location('scripts.jrdb_production183.release', FILE)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(',', ':')) + '\n')
    return path


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path / 'workspace'
    stage = root / 'artifacts/source-adoption183/staging'
    source = root / 'training/source.py'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'original runtime\n')
    staged_source = stage / source.relative_to(root)
    staged_source.parent.mkdir(parents=True)
    staged_source.write_bytes(b'new staged runtime\n')
    for rel in ('scripts/jrdb_production183/model.py', 'scripts/jrdb_production183/morning.py',
                'scripts/jrdb_production183/release.py', 'eval/src/horseracing_eval/jrdb_production183.py'):
        p = stage / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('# synthetic release source\n')
    monkeypatch.setattr(R, 'STAGE', stage)
    quality = {'status': 'PASS', 'registration_sha': 'base-registration',
               'heads': {'win77': 'PASS', 'win100': 'PASS', 'top2': 'FAIL', 'top3': 'PASS'},
               'comparisons': {'immutable_prior_evidence': {'ci_high': .001}},
               'statistical_superiority_claimed': False}
    qpath = put(root / 'old/quality.json', quality)
    review = put(root / 'old/review.json', {'status': 'PASS', 'quality_file_sha': R.sha(qpath)})
    config = {'status': 'ACTIVE', 'registration_sha': 'base-registration',
              'legacy_model_fallback_allowed': False,
              'quality_path': str(qpath), 'quality_file_sha': R.sha(qpath),
              'quality_review_path': str(review), 'quality_review_file_sha': R.sha(review),
              'serving_from': '2026-11-09', 'serving_through': '2026-12-31',
              'code_hashes': {str(source): R.sha(source)}, 'workout_inputs': {'old': 'unchanged'},
              'morning_inputs': {'future': {'path': 'original'}}}
    config = R.seal(config, 'activation_sha')
    cpath = put(root / 'config/model.json', config)
    ppath = put(root / 'config/policy.json', {'allowed_sources': ['jrdb', 'jra_official'],
                                             'netkeiba_enabled': False})
    parent = types.ModuleType('scripts.jrdb_production183')
    def validate(descriptor):
        assert R.sha(descriptor['promotion_path']) == descriptor['promotion_file_sha']
        value = R.check_seal(R.read(descriptor['promotion_path']), 'promotion_sha')
        assert value['automatic_adoption'] is False
    parent.model = types.SimpleNamespace(validate_promotion=validate)
    parent.morning = types.SimpleNamespace(SCHEMA_SHA='frozen-T1-schema')
    monkeypatch.setitem(sys.modules, 'scripts.jrdb_production183', parent)
    promotion = R.seal({'status': 'PROMOTED', 'baseline_registration_sha': 'base-registration',
                        'terminal_path': str(review), 'terminal_file_sha': R.sha(review),
                        'automatic_adoption': False, 'research_improvement_supported': False,
                        'user_authorization': R.AUTHORIZATION}, 'promotion_sha')
    monkeypatch.setattr(R, 'promotion_document', lambda *a, **k: copy.deepcopy(promotion))
    return root, cpath, ppath, config, quality, source, promotion


def test_prepare_keeps_old_runtime_and_research_evidence(fixture):
    root, cpath, ppath, config, quality, source, _ = fixture
    old_bytes = {p: p.read_bytes() for p in [cpath, ppath, source, Path(config['quality_path']), Path(config['quality_review_path'])]}
    out = root / 'artifacts/source-adoption183/release-one'
    result = R.prepare(cpath, ppath, out, clock=lambda: dt.datetime(2026, 11, 16, 10, tzinfo=dt.UTC))
    assert all(p.read_bytes() == b for p, b in old_bytes.items())
    assert result['runtime_activated'] is False and result['new_fits'] == result['HTTP'] == result['database_connections'] == 0
    new = R.check_seal(R.read(out / 'staged-config.json'), 'activation_sha')
    q = R.read(new['quality_path'])
    assert q['heads'] == quality['heads']
    assert q['comparisons'] == quality['comparisons']
    assert q['adopted_heads'] == {'win112': 'PASS'}
    assert q['adoption_decision']['research_improvement_supported'] is False
    assert new['morning_inputs'] == config['morning_inputs']
    assert new['workout_inputs'] == {} and new['workout_schema_sha'] == 'frozen-T1-schema'
    composed = R.read(new['quality_review_path'])
    assert composed['independent_release_review_performed'] is False
    assert composed['status'] == 'COMPOSED_EVIDENCE_REQUIRES_RELEASE_REVIEW'


def test_rollback_archive_restores_exact_original_bytes(fixture):
    root, cpath, ppath, config, _, source, _ = fixture
    out = root / 'artifacts/source-adoption183/release-one'
    R.prepare(cpath, ppath, out, clock=lambda: dt.datetime(2026, 11, 16, tzinfo=dt.UTC))
    index = R.check_seal(R.read(out / 'backup/index.json'), 'backup_sha')
    assert (out / 'backup/config.json').read_bytes() == cpath.read_bytes()
    assert (out / 'backup/policy.json').read_bytes() == ppath.read_bytes()
    assert len(index['code']) == len(config['code_hashes'])
    assert Path(index['code'][0]['backup_path']).read_bytes() == source.read_bytes()
    assert index['prediction_database_restore_implied'] is False


def test_stage_pins_and_install_mapping_are_distinct_from_original(fixture):
    root, _, _, config, _, source, _ = fixture
    pins, mapping = R.code_pins(config, root)
    staged = R.STAGE / source.relative_to(root)
    assert pins[str(staged)] == R.sha(staged) != R.sha(source)
    assert mapping[str(staged)] == str(source)
    assert str(source) not in pins


def test_existing_release_is_never_overwritten(fixture):
    root, cpath, ppath, *_ = fixture
    out = root / 'artifacts/source-adoption183/existing'
    out.mkdir()
    (out / 'keep').write_text('important prior evidence')
    with pytest.raises(R.ReleaseRefused, match='NEW_RELEASE_DIRECTORY_REQUIRED'):
        R.prepare(cpath, ppath, out)
    assert (out / 'keep').read_text() == 'important prior evidence'


def test_changed_runtime_is_rejected_before_output(fixture):
    root, cpath, ppath, _, _, source, _ = fixture
    source.write_text('changed during another task')
    out = root / 'artifacts/source-adoption183/refused'
    with pytest.raises(R.ReleaseRefused, match='OLD_RUNTIME_SOURCE_CHANGED'):
        R.prepare(cpath, ppath, out)
    assert not out.exists()


def test_adoption_cannot_attach_to_different_baseline(fixture, monkeypatch):
    root, cpath, ppath, *_, promotion = fixture
    wrong = {**promotion, 'baseline_registration_sha': 'different-registration'}
    monkeypatch.setattr(R, 'promotion_document', lambda *a, **k: wrong)
    out = root / 'artifacts/source-adoption183/refused'
    with pytest.raises(R.ReleaseRefused, match='PROMOTION_BASELINE_REGISTRATION_DIFFERS'):
        R.prepare(cpath, ppath, out, clock=lambda: dt.datetime(2026, 11, 16, tzinfo=dt.UTC))
    assert not out.exists()


def test_quality_addition_does_not_mutate_base_evidence(fixture):
    _, _, _, config, original, _, promotion = fixture
    before = copy.deepcopy(original)
    q = R.quality_document(original, {'promotion_path': 'test', 'promotion_file_sha': 'x'},
                           base_quality_path=config['quality_path'], base_review_path=config['quality_review_path'], promotion=promotion)
    assert original == before
    assert q['heads'] == before['heads'] and q['jrdb112_promotion_sha'] == promotion['promotion_sha']
    assert q['adoption_decision']['statistical_superiority_claimed'] is False
