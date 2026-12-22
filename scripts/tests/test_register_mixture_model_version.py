"""File-only packaging must not contact the DB or inherit another profile's efficacy claims."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import register_mixture_model_version as package  # noqa: E402


def fake_bundle(profile):
    members = [
        {**spec, 'correction': {'valid_year': 2026, 'terms': ['gap_log']}}
        for spec in package.mixture_model.profile_members(profile)
    ]
    return SimpleNamespace(
        sha256='a' * 64,
        manifest={
            'profile': profile, 'bundle_id': 'test-bundle', 'mode': 'shadow',
            'members': members, 'coefficient_train_through': '2025-12-31',
            'train_through': '2026-08-23', 'sources': {},
        },
        members=tuple(SimpleNamespace(model=SimpleNamespace(metadata={
            'population': {'n_train_rows': 1000, 'n_train_races': 100},
        })) for _ in members),
    )


@pytest.mark.parametrize('profile', [package.mixture_model.PROFILE,
                                     package.mixture_model.CANDIDATE_PROFILE])
def test_metadata_uses_actual_profile_columns_weights_and_training_population(tmp_path, profile):
    bundle = fake_bundle(profile)
    evidence = {'evidence.json': 'b' * 64}
    meta = package.write_metadata(tmp_path, bundle, model_version='candidate', evidence=evidence,
                                  display_name='予測候補', purpose='並行比較')
    assert meta['profile'] == profile and meta['bundle_sha256'] == bundle.sha256
    assert meta['training_population']['n_train_rows'] == 1000
    assert meta['evidence'] == evidence and meta['display_name'] == '予測候補'
    assert not meta['can_adopt'] and not meta['eligible_for_verdict']
    for member in meta['members']:
        assert member['n_columns'] == (138 if member['branch'] == 'anchor' else 125)
    if profile == package.mixture_model.PROFILE:
        assert meta['postprocess'] == 'six_member_corrected_mean_win;harville_stage_discount_display'
        assert [member['weight'] for member in meta['members']] == [1 / 6] * 6
    else:
        assert meta['postprocess'] == 'weighted_corrected_mean_win;harville_stage_discount_display'
        assert [member['weight'] for member in meta['members']] == [1 / 8] * 6 + [1 / 24] * 6
    assert json.loads((tmp_path / 'metadata.json').read_text()) == meta


def test_candidate_summary_never_inherits_129_scores(tmp_path):
    evidence = {'historical-report.json': 'b' * 64}
    bundle = fake_bundle(package.mixture_model.CANDIDATE_PROFILE)
    meta = package.write_metadata(tmp_path, bundle, model_version='candidate', evidence=evidence)
    summary = package.registration_summary(bundle, meta, evidence)
    assert summary['training']['members'] == 12
    assert summary['eval']['evidence'] == evidence
    assert summary['eval']['native_load_verified']
    assert not summary['eval']['prospective_confirmation']
    assert not summary['eval']['can_adopt']
    assert 'winner_nll_diff_full_information_2020_2026' not in summary['eval']
    assert 'n_races' not in summary['eval']
    assert 'annual-fold' in summary['eval']['note']


def test_legacy_summary_retains_its_existing_evidence(tmp_path):
    bundle = fake_bundle(package.mixture_model.PROFILE)
    bundle.sha256 = package.SHIPPED_129_BUNDLE_SHA
    meta = package.write_metadata(tmp_path, bundle, model_version='legacy', evidence={})
    summary = package.registration_summary(bundle, meta, {})
    assert summary['training']['members'] == 6
    assert summary['eval']['winner_nll_diff_preweight_2020_2026'] == -0.008969092
    assert summary['eval']['n_races'] == 22990


def test_another_six_member_bundle_cannot_inherit_the_shipped_129_scores(tmp_path):
    bundle = fake_bundle(package.mixture_model.PROFILE)
    assert bundle.sha256 != package.SHIPPED_129_BUNDLE_SHA
    meta = package.write_metadata(tmp_path, bundle, model_version='other-six', evidence={})
    summary = package.registration_summary(bundle, meta, {})
    assert summary['training']['members'] == 6
    assert summary['eval']['contract'] == 'packaged_candidate_native_load_only'
    assert 'winner_nll_diff_preweight_2020_2026' not in summary['eval']
    assert 'n_races' not in summary['eval']
    assert meta['postprocess'] == 'six_member_corrected_mean_win;harville_stage_discount_display'


def test_apply_registers_only_candidate_with_profile_specific_summary(tmp_path, monkeypatch):
    bundle = fake_bundle(package.mixture_model.CANDIDATE_PROFILE)
    monkeypatch.setattr(package, 'ROOT', tmp_path)
    monkeypatch.setattr(package, 'create_db_engine', lambda _: object())

    def copy(_source, dest):
        dest.mkdir(parents=True)
        (dest / 'bundle.json').write_text('{}')
        return bundle

    monkeypatch.setattr(package, 'copy_bundle', copy)
    monkeypatch.setattr(package, 'load_serving_model',
                        lambda session, version: SimpleNamespace(
                            bundle=bundle, feature_cols=['x'] * 138, coefficient_year=2026))
    monkeypatch.setattr(package.mixture_serving, 'is_mixture', lambda model: model.bundle is bundle)
    rows = []

    class FakeSession:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, cls, key):
            return None

        def add(self, row):
            rows.append(row)

        def commit(self):
            pass

    monkeypatch.setattr(package, 'Session', FakeSession)
    assert package.main(['--model-version', 'candidate', '--display-name', '候補',
                         '--purpose', '比較', '--apply']) == 0
    assert len(rows) == 1
    assert rows[0].adoption_status == 'candidate'
    assert rows[0].metrics_summary['training']['members'] == 12
    assert 'n_races' not in rows[0].metrics_summary['eval']


@pytest.mark.parametrize('name', ['../outside', '/tmp/outside', '.', '..', 'sub/name'])
def test_model_identifier_cannot_escape_the_package_root(tmp_path, monkeypatch, name):
    monkeypatch.setattr(package, 'ROOT', tmp_path)
    with pytest.raises(SystemExit):
        package.main(['--model-version', name, '--display-name', '候補', '--purpose', '比較'])
    assert not (tmp_path / 'artifacts').exists()


def test_copy_checks_hashes_and_cleans_a_failed_partial_package(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'bundle.json').write_text('{}')
    (source / 'members' / 'test').mkdir(parents=True)
    (source / 'members' / 'test' / 'model.txt').write_text('model')
    bundle = SimpleNamespace(sha256=package.sha256(source / 'bundle.json'), manifest={
        'members': [{'artifact_dir': 'members/test', 'files': {'model.txt': '0' * 64}}],
    })
    monkeypatch.setattr(package.mixture_model, 'load_mixture_bundle', lambda *args, **kwargs: bundle)
    dest = tmp_path / 'package'
    with pytest.raises(ValueError, match='hash differs'):
        package.copy_bundle(source / 'bundle.json', dest)
    assert not dest.exists() and not (tmp_path / 'package.partial').exists()
    assert (source / 'members/test/model.txt').read_text() == 'model'


@pytest.mark.parametrize('profile_path,n_members', [
    ('artifacts/129-candidate-mixture-serving/bundle.json', 6),
    ('artifacts/136-candidate-bundle/bundle.json', 12),
])
def test_real_package_native_loader_is_file_only_and_create_only(
    tmp_path, monkeypatch, profile_path, n_members,
):
    source = ROOT / profile_path
    if not source.is_file():
        pytest.skip('local distributed member artifacts unavailable')
    original_sha = package.sha256(source)
    monkeypatch.setattr(package, 'ROOT', tmp_path)
    monkeypatch.delenv('DATABASE_URL', raising=False)

    def no_database(*args, **kwargs):
        pytest.fail('file-only packaging contacted the database')

    monkeypatch.setattr(package, 'create_db_engine', no_database)
    monkeypatch.setattr(package, 'Session', no_database)
    evidence = tmp_path / 'evidence.json'
    evidence.write_text('{"purpose":"native load only"}')
    args = ['--model-version', f'candidate-{n_members}', '--bundle', str(source),
            '--display-name', '候補', '--purpose', '並行比較', '--evidence', str(evidence)]
    assert package.main(args) == 0
    dest = tmp_path / f'artifacts/model_versions/candidate-{n_members}'
    meta = json.loads((dest / 'metadata.json').read_text())
    assert len(meta['members']) == n_members
    assert package.sha256(dest / 'bundle.json') == original_sha
    assert package.sha256(source) == original_sha
    assert meta['evidence'][str(evidence.resolve())] == package.sha256(evidence)
    probe = SimpleNamespace(model_version=f'candidate-{n_members}',
                            weights_uri=str(dest / 'bundle.json'), calibrator_uri=str(dest / 'bundle.json'))
    model = package.load_serving_model(SimpleNamespace(get=lambda cls, key: probe), probe.model_version)
    assert len(model.bundle.members) == n_members
    assert model.bundle.sha256 == original_sha
    with pytest.raises(FileExistsError):
        package.main(args)
