"""Screen JRDB stable and training indices on the registered v9 dirt probabilities."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v9_dirt_progression as replay
from .stable_v7_residual_morning_parity import _morning_raw

probe, common, publisher = replay.probe, replay.common, replay.publisher
KEYS, HEADS, METRICS = replay.KEYS, replay.HEADS, replay.METRICS
LONG = probe.ROOT / 'long-2007-20261108-v1/manifest.json'
KYI = ('kyusha_index', 'chokyo_index')
EXTRA = ('joken_code', 'idm', 'previous_days_ago', 'form_surface_starts', 'form_last_same_surface',
         'form_time_gap_km_mean3', 'form_finish_frac_mean3', 'last5_finish_trend',
         'workout_relative_finish', 'workout_fresh_index', 'workout_rest_strength')
FAMILIES = ('stable', 'training', 'stable_training', 'rank_and_magnitude', 'ability_disagreement',
            'cha_cyb_confirmation', 'thin_form', 'return_from_break', 'surface_switch',
            'maturity_and_weight', 'race_class', 'pace_preparation', 'combined')
SCOPES = ('all_dirt', 'short', 'middle', 'long', 'novice', 'experienced', 'thin_form', 'well_observed')
PENALTIES, SHARES = (.025, .1, .35), (.25, .5, .75)
HOLDOUT = ('2025', '2026', 'morning')


def _indexed_cards(pins):
    manifest = publisher.rank._manifest(LONG, 'jrdb-long-dataset-v1')
    pins[str(LONG)] = common.file_sha(LONG)
    common.require(set(KYI) <= set(manifest['comparison_only']), 'DIRT_KYI_ARCHIVE_SCHEMA')
    table = {}
    for year in probe.SPLITS[:-1]:
        source = manifest['years'][year]['files']['comparison']
        path = LONG.parent / source['path']
        pins[str(path)] = common.file_sha(path)
        common.require(pins[str(path)] == source['sha256'], 'DIRT_KYI_ARCHIVE_BYTES')
        table[year] = pd.read_parquet(path, columns=[*KEYS, *KYI])
        common.require(table[year].race_date.str.startswith(year).all(), 'DIRT_KYI_ARCHIVE_YEAR')
    return table


def _saved_kyi(panel, pins):
    path = probe.forecast.c.MORNING
    manifest = publisher.rank._manifest(path, 'jrdb-morning-dataset-v1')
    expected = path.with_name('features.parquet')
    pins[str(expected)] = common.file_sha(expected)
    common.require(pins[str(expected)] == manifest['files'][expected.name]['sha256'], 'DIRT_KYI_SAVED_BYTES')
    table = pd.read_parquet(expected, columns=[*KEYS, *KYI])
    saved = panel.rows[KEYS].merge(table, on=KEYS, how='left', validate='one_to_one')
    stamps = sorted(set(panel.days))
    members = _morning_raw(manifest, stamps)
    parts, details = [], {}
    for stamp in stamps:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest['days'][stamp]['cutoff'])
        rows = publisher.morning.build_features(day, members[stamp], cutoff)
        parts.append(rows.loc[rows.track_code.eq(2) & rows.entry_status.eq('started'), [*KEYS, *KYI]])
        details[stamp] = {'cutoff': cutoff.isoformat(), 'kyi': publisher.morning.reference(members[stamp]['KYI'])}
    direct = panel.rows[KEYS].merge(pd.concat(parts, ignore_index=True).assign(found=True), on=KEYS,
                                  how='left', validate='one_to_one')
    common.require(direct.found.notna().all(), 'DIRT_KYI_SAVED_KEYS')
    np.testing.assert_array_equal(direct[KEYS].to_numpy(object), panel.rows[KEYS].to_numpy(object))
    np.testing.assert_array_equal(direct[list(KYI)].to_numpy(float, na_value=np.nan),
                                  saved[list(KYI)].to_numpy(float, na_value=np.nan))
    return direct.drop(columns='found'), details


def _matrix(panel, rows):
    def columns(*labels):
        return rows[list(labels)].to_numpy(float, na_value=np.nan)

    def normalized(x):
        return replay.transfer._standardize(pd.DataFrame(x), panel)

    numbers = columns(*KYI)
    available = np.isfinite(numbers)
    common.require((np.abs(numbers[available]) < 100).all(), 'DIRT_KYI_OUT_OF_RANGE')
    scaled = normalized(numbers)
    stable, training = scaled.T
    quantiles = pd.DataFrame(numbers).groupby(panel.races, sort=False).rank(pct=True).to_numpy() - .5
    agreement = stable * training
    main = np.column_stack([stable, training, stable - training, agreement])
    maturity = columns('age', 'carried_weight')
    relative_weight = normalized(maturity[:, 1:])[:, 0]
    young = np.isfinite(maturity[:, 0]) & (maturity[:, 0] <= 3)
    work = normalized(columns('workout_relative_index', 'workout_relative_finish',
                              'workout_fresh_index', 'workout_rest_strength'))
    ability = normalized(columns('idm', 'form_time_gap_km_mean3', 'form_finish_frac_mean3', 'last5_finish_trend'))
    baseline = normalized(np.log(np.maximum(panel.p[:, :1], 1e-12)))[:, 0]
    rest, surface, last_same = columns('previous_days_ago', 'form_surface_starts', 'form_last_same_surface').T
    known_experience = np.nan_to_num(surface, nan=0)
    thin = (known_experience < 3).astype(float)
    break_days = np.clip((np.nan_to_num(rest, nan=45) - 40.) / 100., -.4, 2.)
    switched = np.isfinite(last_same) & (last_same == 0)
    early, late = normalized(columns('form_early_pos_frac_mean3', 'form_finish_gain_frac_mean3')).T
    condition = rows.joken_code.str.strip().str.upper()
    novice = condition.isin(['A1', 'A2', 'A3']).to_numpy(bool)
    experienced = condition.isin(['04', '05', '08', '09', '10', '15', '16', 'OP']).to_numpy(bool)
    lead = columns('form_early_pos_frac_mean3')[:, 0]
    leader_rate = np.add.reduceat(lead <= .25, panel.starts) / np.maximum(np.add.reduceat(np.isfinite(lead), panel.starts), 1)
    pressure = (leader_rate - .25)[panel.races]
    terms = (
        (stable,), (training,), (scaled,),
        (np.clip(numbers / 12., -3., 3.), quantiles, stable - training, agreement),
        (scaled, stable * baseline, training * baseline, stable * ability[:, 0], training * ability[:, 2]),
        (scaled, training * work[:, 0], training * work[:, 1], training - work[:, 0], stable * work[:, 3]),
        (scaled, stable * thin, training * thin, training * np.log1p(known_experience), available),
        (scaled, stable * break_days, training * break_days, training * work[:, 2] * break_days),
        (scaled, training * switched, stable * switched, training * thin * switched),
        (scaled, stable * young, training * young, training * relative_weight, stable * relative_weight),
        (scaled, training * novice, stable * novice, training * experienced * baseline),
        (scaled, training * early, training * late, stable * early * pressure, training * late * pressure),
        (main, training * (work[:, 0] - ability[:, 0]), stable * baseline, training * thin,
         stable * novice, training * break_days, stable * relative_weight, training * late * pressure),
    )
    design = dict(zip(FAMILIES, (normalized(np.column_stack(parts)) for parts in terms), strict=True))
    distance = rows.distance.to_numpy(float)[panel.starts]
    known = np.add.reduceat(available.all(axis=1), panel.starts)
    adequate = known >= .6 * panel.sizes
    scopes = dict(zip(SCOPES, (
        np.ones(len(distance), bool), distance <= 1400, (distance > 1400) & (distance <= 1800), distance > 1800,
        novice[panel.starts], experienced[panel.starts], np.add.reduceat(thin, panel.starts) >= .45 * panel.sizes,
        known == panel.sizes,
    ), strict=True))
    return design, {k: adequate & v for k, v in scopes.items()}, int(available.all(axis=1).sum())


def _positive(result, scope):
    return all(result['results'][scope][m]['delta'] is not None
               and result['results'][scope][m]['delta'] < 0 for m in METRICS)


def _combine_days(paired):
    pooled = {}
    for metric in METRICS:
        days = [item for year in HOLDOUT[:2] for item in paired[year][metric].values()]
        loss = [row['loss_delta_sum'] for row in days]
        den = [row['denominator'] for row in days]
        pooled[metric] = {'delta': sum(loss) / sum(den),
                          'paired_day95': probe.roi._resample(np.asarray(loss), np.asarray(den))}
    return pooled


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    active, coefficients, cards, _, _, vectors, proof, pins = replay.sources()
    kyi = _indexed_cards(pins)
    pins[str(Path(__file__))] = common.file_sha(Path(__file__))
    panels = {split: panel for (track, split), panel in probe._prepared() if track == 'dirt'}
    alloc = ((split, probe.forecast.dirt.t.HISTORY if split != 'morning' else
              probe.forecast.c.REPLAY.with_name('morning-features.parquet')) for split in ('historical', 'morning'))
    context = {split: pd.read_parquet(path, columns=[*KEYS, *EXTRA]) for split, path in alloc}
    kyi['morning'], morning_sources = _saved_kyi(panels['morning'], pins)
    baseline, matrices, gates, coverage = {}, {}, {}, {}
    for split, panel in list(panels.items()):
        source = 'morning' if split == 'morning' else 'historical'
        anchor, card, baseline[split] = replay._replay(panel, cards[source], coefficients, split, vectors, proof)
        panels[split] = anchor
        all_cards = card.merge(context[source], on=KEYS, how='left', validate='one_to_one').merge(
            kyi[split].assign(found=True), on=KEYS, how='left', validate='one_to_one')
        common.require(all_cards.found.notna().all(), 'DIRT_KYI_MERGE_KEYS')
        np.testing.assert_array_equal(all_cards[KEYS].to_numpy(object), card[KEYS].to_numpy(object))
        matrices[split], gates[split], known = _matrix(anchor, all_cards)
        coverage[split] = {'races': len(anchor.sizes), 'runners': len(anchor.p), 'both_indices': known,
                           'scopes': {k: int(mask.sum()) for k, mask in gates[split].items()}}
        if split == 'morning':
            modified = all_cards.assign(win_odds=1.01, place_odds=500., place_low=25., place_high=500.,
                                        ref_win=50., ref_place=50., kijun_odds=25., inscribed_odds=100.)
            mx, scopes, _ = _matrix(anchor, modified)
            for k, original in matrices[split].items():
                np.testing.assert_array_equal(original, mx[k])
            for k, original in gates[split].items():
                np.testing.assert_array_equal(original, scopes[k])
    common.require(max(panels['2026'].days) < min(panels['morning'].days), 'DIRT_KYI_HOLDOUT_DATE_OVERLAP')
    combinations = ({'family': f, 'penalty': p, 'share': w, 'scope': s}
                    for f, p, w, s in product(FAMILIES, PENALTIES, SHARES, SCOPES))
    rules = {common.digest(rule): rule for rule in combinations}
    reg = common.seal({'active': active, 'input_pins': pins, 'kyi_only': list(KYI), 'form_and_card_allowlist': [*replay.CARD, *EXTRA],
                       'fit': '2023', 'select': '2024 by worst relative change across three heads', 'holdouts': list(HOLDOUT),
                       'rules': rules, 'same_day_odds_columns': [], 'morning_kyi_sources': morning_sources,
                       'archive_point_in_time_proven': manifest_status()}, 'registration_sha')
    store.write_json('registration.json', reg)
    print(f'Exact dirt v9 verified. Fitting {len(FAMILIES) * len(PENALTIES)} model combinations', flush=True)
    fits = {(f, p): replay.residual._fit(panels['2023'], matrices['2023'][f], p) for f, p in product(FAMILIES, PENALTIES)}
    coef_path = store.write_json('coefficients.json', {f'{k}/{p}': v.tolist() for (k, p), v in fits.items()})
    dev = replay.previous.evaluate(panels['2024'], matrices['2024'], gates['2024'], fits, rules)
    events = replay.previous.previous._events
    base_losses = replay.previous.previous._summaries(events(panels['2024'], panels['2024'].p), gates['2024'])

    def order(key):
        scope = rules[key]['scope']
        rel = [dev[key]['results'][scope][m]['delta'] / base_losses[scope][m] for m in METRICS]
        return max(rel), sum(rel), key

    groups = {field: {value: min((k for k, r in rules.items() if r[field] == value), key=order) for value in choices}
              for field, choices in (('family', FAMILIES), ('scope', SCOPES))}
    shortlist = {k: rules[k] for k in sorted(set(groups['family'].values()) | set(groups['scope'].values()))}
    board = store.write_json('development.json', dev)
    selection = common.seal({'registration_sha': reg['registration_sha'], 'best': min(rules, key=order),
                             'choices': groups, 'shortlist': shortlist, 'development_sha': common.file_sha(board),
                             'coefficients_sha': common.file_sha(coef_path)}, 'selection_sha')
    store.write_json('selection.json', selection)
    print(f'Screened {len(rules)} rules. Checking {len(shortlist)} frozen rules against {HOLDOUT}', flush=True)
    scored = {s: replay.previous.evaluate(panels[s], matrices[s], gates[s], fits, shortlist, detailed=True) for s in HOLDOUT}
    paired, diagnostics, saved = {}, {}, []
    for key, rule in shortlist.items():
        paired[key] = {}
        f, penalty, share, scope = (rule[k] for k in ('family', 'penalty', 'share', 'scope'))
        for split in HOLDOUT:
            panel, gate = panels[split], gates[split][scope]
            adjusted = panel._balanced(matrices[split][f] @ fits[f, penalty])
            candidate = np.where(gate[panel.races, None], panel.p + share * (adjusted - panel.p), panel.p)
            panel.check(candidate)
            paired[key][split] = replay._paired(panel, gate, candidate)
            if split == 'morning':
                values = {f'{tag}_{head}': array[:, i] for tag, array in (('v9', panel.p), ('candidate', candidate))
                          for i, head in enumerate(HEADS)}
                saved.append(panel.rows[KEYS].assign(candidate=key, applied=gate[panel.races], **values))
        diagnostics[key] = _combine_days(paired[key])
    path = store.write_json('candidate-paired-days.json', paired)
    vectors = store.write_parquet('morning-vectors.parquet', pd.concat(saved, ignore_index=True))
    passed = [k for k, r in shortlist.items() if all(_positive(scored[s][k], r['scope']) for s in HOLDOUT)]
    historical = [k for k, r in shortlist.items() if all(_positive(scored[s][k], r['scope']) for s in HOLDOUT[:2])]
    return store.write_json('report.json', common.seal({'baseline_release_sha': active['release_sha'],
        'registration_sha': reg['registration_sha'], 'selection_sha': selection['selection_sha'], 'baseline_replay': baseline,
        'rules_screened': len(rules), 'frozen_count': len(shortlist), 'shortlist': shortlist, 'coverage': coverage,
        'frozen_checks': scored, 'historical_2025_2026_pooled': diagnostics, 'all_three_2025_2026_morning': passed,
        'all_three_2025_2026': historical, 'same_day_odds_used': False, 'market_columns_perturbed': True,
        'morning_kyi_raw_parity': True, 'paired_days_sha': common.file_sha(path), 'morning_vectors_sha': common.file_sha(vectors),
        'limitations': ['Archived JRDB KYI was reconstructed from retained files and lacks original availability proof.',
                        'The original saved-morning fields have been used in previous model rounds.']}, 'report_sha'))


def manifest_status():
    return common.read(LONG)['historical_point_in_time_proven']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
