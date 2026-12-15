"""Prepare a staged 183 adoption release; never install, fit, send or mutate business data."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import stat
from pathlib import Path

AUTHORIZATION = 'ADOPT_SMALL_POINT_IMPROVEMENT_WITH_NONINFERIORITY'
MODEL_VERSION = 'mev-ens15-native183-t2m1t1-v1'
REGISTRATION_SHA = '02bb71021b60d10669dd5bafd4d89fb4d5ff61451fc2546535fd4911d5feeaa9'
STAGE = Path(__file__).resolve().parents[2]


class ReleaseRefused(ValueError):
    pass


def require(value, reason):
    if not value:
        raise ReleaseRefused(reason)


def regular(value):
    p = Path(value).absolute()
    require(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 'REGULAR_RELEASE_INPUT_REQUIRED')
    return p


def sha(path):
    with regular(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'DUPLICATE_JSON_KEY')
            result[key] = value
        return result
    result = json.loads(regular(path).read_bytes(), object_pairs_hook=unique,
                        parse_constant=lambda _: require(False, 'NONFINITE_JSON'))
    require(isinstance(result, dict), 'JSON_OBJECT_REQUIRED')
    return result


def seal(value, key):
    result = {**value, key: digest(value)}
    return result


def check_seal(value, key):
    require(value.get(key) == digest({k: v for k, v in value.items() if k != key}), 'EVIDENCE_SEMANTIC_SHA_CHANGED')
    return value


def write_bytes(path, raw):
    path = Path(path)
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'RELEASE_OUTPUT_SYMLINK')
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return path


def write(path, value):
    return write_bytes(path, json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      separators=(',', ':'), allow_nan=False).encode() + b'\n')


def evidence(root):
    """Read immutable research evidence without altering any research registration."""
    from scripts.jrdb_feature_probe182 import runner
    regpath = root / 'artifacts/jrdb-feature-probe182/training/registration.json'
    reg = runner.validate_registration(regpath)
    require(reg['registration_sha'] == REGISTRATION_SHA, 'EXACT_182_REGISTRATION_REQUIRED')
    paths = {name: root / f'artifacts/jrdb-feature-probe182/{relative}' for name, relative in {
        'terminal': 'reviews/terminal.json',
        'historical_report': 'training/evaluation/historical/report.json',
        'final_report': 'training/evaluation/final/report.json',
    }.items()}
    terminal = check_seal(read(paths['terminal']), 'review_sha')
    historical = check_seal(read(paths['historical_report']), 'report_sha')
    final = check_seal(read(paths['final_report']), 'report_sha')
    conclusion = final['overall_conclusion']
    require(terminal['status'] == 'PASS' and terminal['registration_sha'] == reg['registration_sha']
            and terminal['overall_conclusion'] == conclusion
            and conclusion['noninferiority_pass'] is True
            and conclusion['improvement_supported'] is False
            and conclusion['all_2021_2026_year_raw_quality_pass'] is True,
            'UNCHANGED_NONSUPERIOR_NONINFERIOR_RESEARCH_REQUIRED')
    for value in (historical, final):
        require(value['registration_sha'] == reg['registration_sha'], 'RESEARCH_REPORT_REGISTRATION_CHANGED')
    return regpath, reg, paths


def promotion_document(root, *, effective_from):
    """Create a separate authorization; the original research manifests stay research-only."""
    from scripts.jrdb_feature_probe182 import runner
    regpath, reg, paths = evidence(root)
    _, numeric, categorical = runner.input_schema(reg, 'C112')
    receipts, manifests, models = {}, [], []
    training = Path(reg['artifact_root'])
    for seed in range(1, 16):
        job = {'arm': 'C112', 'year': 2026, 'seed': seed}
        done = runner.completed_job(reg, job, replay=False)
        require(done is not None, 'EXACT_C112_SEED_REQUIRED')
        directory = training / done['output']
        manifest = read(directory / 'manifest.json')
        require(manifest.get('production_activation_allowed') is False, 'ORIGINAL_RESEARCH_FLAG_REQUIRED')
        receipts[str(seed)] = sha(training / f'completed/C112/year=2026/seed={seed}.json')
        manifests.append(manifest['manifest_sha'])
        models.append(manifest['model_sha'])
    value = {
        'schema_version': 'jrdb112-promotion183-v1', 'status': 'PROMOTED',
        'model_version': MODEL_VERSION, 'registration_path': str(regpath),
        'registration_file_sha': sha(regpath), 'registration_sha': reg['registration_sha'],
        **{key: val for name, path in paths.items()
           for key, val in ((name + '_path', str(path)), (name + '_file_sha', sha(path)))},
        'user_authorization': AUTHORIZATION, 'receipt_file_shas': receipts,
        'model_manifest_shas': manifests, 'model_shas': models,
        'feature_numeric': numeric, 'feature_categorical': categorical,
        'source_contract_version': reg['source_contract_version'],
        'source_contract_sha': reg['source_contract_sha'],
        'baseline_registration_sha': reg['baseline']['registration_sha'],
        'noninferiority_pass': True,
        'effective_from': effective_from.isoformat(),
        'automatic_adoption': False, 'research_improvement_supported': False,
        'historical_point_in_time_proven': False, 'prospective_improvement_proven': False,
        'research_artifacts_modified': False,
    }
    return seal(value, 'promotion_sha')


def quality_document(base, descriptor, *, base_quality_path, base_review_path, promotion):
    quality = copy.deepcopy(base)
    require(set(quality['heads']) == {'win77', 'win100', 'top2', 'top3'} and quality['status'] == 'PASS',
            'OLD_FOUR_HEAD_QUALITY_REQUIRED')
    quality.update(adopted_heads={'win112': 'PASS'}, jrdb112_adoption=copy.deepcopy(descriptor),
                   jrdb112_promotion_sha=promotion['promotion_sha'],
                   adoption_decision={
                       'authorization': AUTHORIZATION, 'basis': 'EXPLICIT_USER_ADOPTION_WITH_99PCT_NONINFERIORITY',
                       'research_improvement_supported': False, 'noninferiority_pass': True,
                       'statistical_superiority_claimed': False, 'automatic_adoption': False,
                       'historical_point_in_time_proven': False, 'prospective_roi_proven': False,
                       'promotion_sha': promotion['promotion_sha'],
                   },
                   base_quality_path=str(base_quality_path), base_quality_file_sha=sha(base_quality_path),
                   base_independent_review_path=str(base_review_path),
                   base_independent_review_file_sha=sha(base_review_path))
    return quality


def backup_old_release(config_path, policy_path, config, out):
    code = []
    config_bytes, policy_bytes = regular(config_path).read_bytes(), regular(policy_path).read_bytes()
    write_bytes(out / 'backup/config.json', config_bytes)
    write_bytes(out / 'backup/policy.json', policy_bytes)
    for index, (path, expected) in enumerate(sorted(config['code_hashes'].items()), 1):
        raw = regular(path).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, 'OLD_RUNTIME_SOURCE_CHANGED')
        destination = write_bytes(out / f'backup/code/{index:03d}.bin', raw)
        code.append({'original_path': path, 'backup_path': str(destination), 'file_sha': expected,
                     'mode': stat.S_IMODE(regular(path).stat().st_mode)})
    value = seal({'kind': 'BYTE_EXACT_OLD_RELEASE_BACKUP183', 'config_path': str(config_path),
                  'config_file_sha': hashlib.sha256(config_bytes).hexdigest(),
                  'config_mode': stat.S_IMODE(regular(config_path).stat().st_mode),
                  'policy_path': str(policy_path), 'policy_file_sha': hashlib.sha256(policy_bytes).hexdigest(),
                  'policy_mode': stat.S_IMODE(regular(policy_path).stat().st_mode),
                  'code': code, 'old_activation_sha': config['activation_sha'],
                  'restore_requires_old_runtime_restart': True,
                  'prediction_database_restore_implied': False}, 'backup_sha')
    path = write(out / 'backup/index.json', value)
    return path


def code_pins(config, root):
    """Stage copies are pinned now; installation must reissue their real-path pins."""
    pins, targets = {}, {}
    for original in config['code_hashes']:
        source = Path(original)
        require(source.is_relative_to(root), 'OLD_CODE_OUTSIDE_WORKSPACE')
        staged = STAGE / source.relative_to(root)
        selected = staged if staged.is_file() else source
        pins[str(selected)] = sha(selected)
        targets[str(selected)] = str(source)
    for relative in ('scripts/jrdb_production183/model.py', 'scripts/jrdb_production183/morning.py',
                     'scripts/jrdb_production183/release.py', 'eval/src/horseracing_eval/jrdb_production183.py'):
        path = regular(STAGE / relative)
        pins[str(path)] = sha(path)
        targets[str(path)] = str(root / relative)
    return pins, targets


def prepare(base_config, baseline_policy, outputroot, *, clock=lambda: dt.datetime.now(dt.UTC)):
    """Write a concrete staged config and rollback bytes; perform no activation."""
    from . import model, morning
    config_path, policy_path = regular(base_config), regular(baseline_policy)
    root = config_path.parent.parent
    out = Path(outputroot).absolute()
    require('..' not in out.parts and out.is_relative_to(root / 'artifacts/source-adoption183') and not out.exists(), 'NEW_RELEASE_DIRECTORY_REQUIRED')
    config = check_seal(read(config_path), 'activation_sha')
    policy = read(policy_path)
    require(config['status'] == 'ACTIVE' and config['legacy_model_fallback_allowed'] is False
            and policy['allowed_sources'] == ['jrdb', 'jra_official'] and policy['netkeiba_enabled'] is False,
            'SOURCE_EXCLUSIVE_ACTIVE_RELEASE_REQUIRED')
    original_config_sha, original_policy_sha = sha(config_path), sha(policy_path)
    require(all(sha(p) == h for p, h in config['code_hashes'].items()), 'OLD_RUNTIME_SOURCE_CHANGED')
    quality_path, review_path = regular(config['quality_path']), regular(config['quality_review_path'])
    require(sha(quality_path) == config['quality_file_sha'] and sha(review_path) == config['quality_review_file_sha'], 'OLD_QUALITY_EVIDENCE_CHANGED')
    base_quality = read(quality_path)
    require(base_quality['registration_sha'] == config['registration_sha'], 'OLD_QUALITY_REGISTRATION_CHANGED')
    now = clock()
    require(isinstance(now, dt.datetime) and now.tzinfo is not None, 'AWARE_RELEASE_CLOCK_REQUIRED')
    day = now.astimezone(dt.timezone(dt.timedelta(hours=9))).date()
    require(dt.date.fromisoformat(config['serving_from']) <= day <= dt.date.fromisoformat(config['serving_through']), 'RELEASE_OUTSIDE_MODEL_SERVING_WINDOW')
    promotion = promotion_document(root, effective_from=day)
    require(promotion['baseline_registration_sha'] == config['registration_sha'], 'PROMOTION_BASELINE_REGISTRATION_DIFFERS')
    promotion_path = out / 'promotion.json'
    descriptor = {'promotion_path': str(promotion_path)}
    # Descriptor hashes the exact physical JSON bytes, including the trailing newline.
    promotion_bytes = json.dumps(promotion, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    descriptor['promotion_file_sha'] = hashlib.sha256(promotion_bytes).hexdigest()
    # Complete the source inventory before writing any release artifact.
    pins, targets = code_pins(config, root)
    backup_path = backup_old_release(config_path, policy_path, config, out)
    write_bytes(promotion_path, promotion_bytes)
    model.validate_promotion(descriptor)
    quality = quality_document(base_quality, descriptor, base_quality_path=quality_path,
                               base_review_path=review_path, promotion=promotion)
    new_quality_path = write(out / 'quality.json', quality)
    evidence_review = seal({
        'kind': 'COMPOSED_ADOPTION_EVIDENCE183', 'status': 'COMPOSED_EVIDENCE_REQUIRES_RELEASE_REVIEW',
        'quality_file_sha': sha(new_quality_path), 'base_independent_review_path': str(review_path),
        'base_independent_review_file_sha': sha(review_path),
        'terminal_independent_review_path': promotion['terminal_path'],
        'terminal_independent_review_file_sha': promotion['terminal_file_sha'],
        'promotion_file_sha': descriptor['promotion_file_sha'], 'independent_release_review_performed': False,
        'research_improvement_supported': False,
    }, 'evidence_sha')
    review_output = write(out / 'composed-evidence.json', evidence_review)
    value = copy.deepcopy(config)
    value.pop('activation_sha')
    value.update(quality_path=str(new_quality_path), quality_file_sha=sha(new_quality_path),
                 quality_review_path=str(review_output), quality_review_file_sha=sha(review_output),
                 jrdb112_adoption=descriptor, workout_schema_sha=morning.SCHEMA_SHA, workout_inputs={},
                 code_hashes=pins, deployment_release='source-adoption183',
                 authorization_basis=AUTHORIZATION, adopted_at=now.isoformat())
    value = seal(value, 'activation_sha')
    config_output = write(out / 'staged-config.json', value)
    require(sha(config_path) == original_config_sha and sha(policy_path) == original_policy_sha
            and all(sha(p) == h for p, h in config['code_hashes'].items()), 'OLD_RELEASE_CHANGED_DURING_PREPARE')
    result = seal({'status': 'STAGED_REQUIRES_INSTALL_AND_INDEPENDENT_REVIEW',
                   'config_path': str(config_output), 'config_file_sha': sha(config_output),
                   'promotion': descriptor, 'quality_path': str(new_quality_path),
                   'composed_evidence_path': str(review_output), 'backup_path': str(backup_path),
                   'base_config_file_sha': original_config_sha, 'base_policy_file_sha': original_policy_sha,
                   'stage_to_install_paths': targets, 'code_pins_require_install_reissue': True,
                   'runtime_activated': False, 'services_changed': False,
                   'new_fits': 0, 'HTTP': 0, 'database_connections': 0, 'business_rows_written': 0}, 'release_sha')
    write(out / 'release.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, required=True)
    parser.add_argument('--baseline-policy', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.base_config, args.baseline_policy, args.output_root)
    print(json.dumps({k: result[k] for k in ('status', 'config_path', 'config_file_sha', 'runtime_activated')}))


if __name__ == '__main__':
    main()
