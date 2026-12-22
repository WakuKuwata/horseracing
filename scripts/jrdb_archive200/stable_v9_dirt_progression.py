"""Screen formal JRDB corner progression and rider continuity against the registered dirt route."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from horseracing_training.source_exclusive180.contract import native_person_id
from threadpoolctl import threadpool_limits

from . import stable_dirt_pace_release as pace
from . import stable_forecast as publisher
from . import stable_v8_dirt_followup as previous

draw, serving, common = pace.draw, publisher.serving, publisher.common
probe, residual, transfer = previous.probe, previous.residual, previous.transfer
KEYS, HEADS, METRICS = probe.KEYS, probe.HEADS, probe.METRICS
ARCHIVE = serving.artifact_root(common.ROOT) / 'release/manifest.json'
PARITY = probe.ROOT / 'stable-v9-dirt-pace-production-parity-20261202-v1'
RAW = ('distance', 'track_code', 'finish_order', 'abnormal_code', 'finish_time', 'corner_2', 'corner_3', 'corner_4')
CARD = ('track_code', 'distance', *pace.RAW_FEATURES, 'jockey_id', 'trainer_id', 'last5_clock_sd',
        'last5_clock_trend', 'last5_finish_span', 'last5_runs', 'workout_relative_index')
PACE_TERMS = ('approach_gain', 'turn_gain', 'stretch_gain', 'late_position', 'clock_midpack_gap')
PAIR_TERMS = ('finish_score', 'clock_midpack_gap', 'turn_gain')
FAMILIES = ('corner_shape', 'target_trip', 'pressure_response', 'jockey_pair', 'rider_change',
            'trainer_change', 'partnership_progression', 'clock_stability', 'unseen_pace', 'combined')
GATES = ('all', 'short', 'middle', 'long', 'past_corner_supported', 'jockey_history_supported')
PENALTIES, SHARES = (.04, .18), (.15, .35)
CHECK = ('2025', '2026', 'morning')


def sealed(path, key):
    return common.sealed(common.read(path), key)


def sources():
    pins = {}

    def checked(path, key=None):
        pins[str(path)] = common.file_sha(path)
        return sealed(path, key) if key else pins[str(path)]

    root = common.ROOT
    active = checked(serving.dirt_pace_activation_path(root), 'active_sha')
    parent = checked(serving.dirt_draw_activation_path(root), 'active_sha')
    turf = checked(serving.turf_identity_activation_path(root), 'active_sha')
    now = datetime.now(UTC)
    common.require(serving.release_for(root, date.fromisoformat(active['effective_date']), now=now) == active,
                   'DIRT_PROGRESSION_WRONG_BASELINE')
    for path in (pace.release_path(root), draw.release_path(root)):
        package = checked(path, 'release_sha')
        for name, digest in package['files'].items():
            common.require(checked(path.with_name(name)) == digest, 'DIRT_PROGRESSION_RELEASE_DRIFT')
    coefficients = draw.load(root, parent, turf), pace.load(root, active, parent)
    route_proof = checked(PARITY / 'report.json', 'report_sha')
    history_proof = checked(PARITY / 'historical-report.json', 'report_sha')
    vectors = PARITY / 'morning-vectors.parquet'
    common.require(checked(vectors) == route_proof['morning_vectors_parquet_sha']
                   and route_proof['release_sha'] == history_proof['release_sha'] == active['release_sha'],
                   'DIRT_PROGRESSION_MORNING_PROOF_DRIFT')
    v7 = checked(probe.INPUT / 'report.json', 'report_sha')
    turf_parent = checked(serving.turf_identity_release_path(root), 'release_sha')
    common.require(v7['release_sha'] == turf_parent['release_sha'] == turf['release_sha'],
                   'DIRT_PROGRESSION_V7_ROUTE_BINDING')
    for split in probe.SPLITS:
        path = probe.roi._pinned(probe.INPUT, v7, f'{split}/forecasts.parquet')
        checked(path)
    history = probe.forecast.dirt.t.HISTORY
    replay = probe.forecast.c.REPLAY
    save = checked(replay, 'morning_sha')
    saved = replay.with_name('morning-features.parquet')
    common.require(checked(history) == history_proof['research_feature_parquet_sha'] == v7['sources'][str(history)]
                   and pins[str(replay)] == v7['sources'][str(replay)]
                   and checked(saved) == save['files'][saved.name]['sha256']
                   and checked(probe.forecast.c.MORNING) == save['morning_manifest']
                   and save['odd_prices_at_target_used'] is False,
                   'DIRT_PROGRESSION_CARD_DRIFT')
    archive = checked(ARCHIVE, 'release_sha')
    form = ARCHIVE.with_name('form.parquet')
    common.require(checked(form) == archive['files'][form.name], 'DIRT_PROGRESSION_FORM_DRIFT')
    refs = {split: pd.read_parquet(path, columns=KEYS + list(CARD))
            for split, path in (('historical', history), ('morning', saved))}
    return active, coefficients, refs, archive, save, pd.read_parquet(vectors), history_proof, pins


def _late_form(member):
    day = member.day
    names = (*RAW, 'jockey_code', 'trainer_code')
    offsets = {field.name: field for field in publisher.LAYOUT.fields}
    records, rejects, _ = publisher.split_records(member.raw, publisher.LAYOUT.data_length)
    common.require(not rejects, 'DIRT_PROGRESSION_FORMAL_SED_INVALID')
    result = []
    for line, _, raw in records:
        rid = publisher.race_id_from_key(raw[:8].decode('ascii'), file_year=day.year)
        if rid is None:
            continue
        common.require(raw[18:26] == day.strftime('%Y%m%d').encode(), 'DIRT_PROGRESSION_SED_DAY_DRIFT')
        values = {name: publisher.decode_field(raw, offsets[name], line) for name in names}
        status, order = values['abnormal_code'], values['finish_order']
        if values['track_code'] != 2 or not (status in (0, 3, 4, 5, 6) or (status is None and (order or 0) > 0)):
            continue
        values['finish_order'] = order if status not in (3, 4) and (order or 0) > 0 else None
        seconds = values['finish_time']
        values['finish_time'] = seconds.total_seconds() if seconds else np.nan
        for role in ('jockey', 'trainer'):
            values[f'{role}_id'] = native_person_id(role, values.pop(f'{role}_code'))
        result.append(dict(race_date=day.isoformat(), race_id=rid, horse_number=int(raw[8:10]),
                           horse_id=publisher.horse_id_from_blood_no(raw[10:18].decode('ascii'), race_year=day.year),
                           **values))
    return pd.DataFrame(result, columns=[*KEYS, *RAW, 'jockey_id', 'trainer_id'])


def _past_values(form):
    rows = form.loc[form.track_code.eq(2)].sort_values(KEYS).reset_index(drop=True)
    common.require(not rows.duplicated(KEYS).any(), 'DIRT_PROGRESSION_FORM_DUPLICATES')
    n = rows.groupby('race_id').horse_number.transform('size')
    divisor = (n - 1).where(n.gt(1))
    ranks = {col: rows[col].where(rows[col].between(1, n)) for col in ('corner_2', 'corner_3', 'corner_4', 'finish_order')}
    rows['approach_gain'] = (ranks['corner_2'] - ranks['corner_3']) / divisor
    rows['turn_gain'] = (ranks['corner_3'] - ranks['corner_4']) / divisor
    rows['stretch_gain'] = (ranks['corner_4'] - ranks['finish_order']) / divisor
    rows['late_position'] = (ranks['corner_4'] - 1) / divisor
    seconds = rows.finish_time.where(rows.finish_time.gt(0) & ranks['finish_order'].notna())
    midpack = seconds.groupby(rows.race_id).transform('median')
    rows['clock_midpack_gap'] = (midpack - seconds) / (rows.distance / 1000)
    rows['finish_score'] = 1 - (ranks['finish_order'] - 1) / divisor
    rows['past_day'] = pd.to_datetime(rows.race_date).astype('datetime64[us]')
    rows['effective_on'] = rows.past_day + pd.Timedelta(days=publisher.ability.LAG)
    rows['course'] = rows.race_id.str[4:6]
    rows['band'] = np.digitize(rows.distance, weak_bands())
    return rows


def weak_bands():
    return (pace.LIMITS[0], pace.LIMITS[1] + 1)


def _past_facts(form, horses):
    rows = form.loc[form.horse_id.isin(horses)].copy()
    common.require(not rows.duplicated(['horse_id', 'past_day']).any(), 'DIRT_PROGRESSION_AMBIGUOUS_HORSE_DAY')
    rows = rows.sort_values(['horse_id', 'past_day'])

    def make(keys, kind, metrics, window):
        view = rows.dropna(subset=keys).copy()
        grouped = view.groupby(keys, sort=False)
        data = view[[*keys, 'effective_on']].copy()
        data[f'{kind}_day'] = view.past_day
        data[f'{kind}_count'] = grouped.cumcount() + 1
        values = grouped[list(metrics)].rolling(window, min_periods=1).mean().droplevel(list(range(len(keys))))
        data[[f'{kind}_{metric}' for metric in metrics]] = values.reindex(data.index).to_numpy()
        if kind == 'all':
            data['last_jockey'] = view.jockey_id
            data['last_trainer'] = view.trainer_id
            data['last_distance'] = view.distance
        return keys, data

    return (
        make(['horse_id'], 'all', (*PACE_TERMS, 'finish_score'), 3),
        make(['horse_id', 'course', 'band'], 'trip', PACE_TERMS, 3),
        make(['horse_id', 'jockey_id'], 'pair', PAIR_TERMS, 5),
        make(['horse_id', 'trainer_id'], 'stable', PAIR_TERMS, 5),
    )


def _prior(rows, facts):
    at = pd.to_datetime(rows.race_date).astype('datetime64[us]')
    frames = [publisher.ability._asof(rows, data, keys, at) for keys, data in facts]
    joined = pd.concat(frames, axis=1)
    for kind in ('all', 'trip', 'pair', 'stable'):
        days = (at - joined.pop(f'{kind}_day')).dt.days
        common.require(days.dropna().ge(publisher.ability.LAG).all(), 'DIRT_PROGRESSION_HISTORICAL_LEAKAGE')
        joined[f'{kind}_days'] = days
    return joined


def _morning_facts(archive, replay, past, panel):
    manifest = publisher.rank._manifest(probe.forecast.c.MORNING, 'jrdb-morning-dataset-v1')
    facts, verified, decoded = {}, {}, {}
    for stamp, rows in panel.rows.groupby('race_date', sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest['days'][stamp]['cutoff'])
        common.require(datetime.fromisoformat(archive['archive_ready_at']) <= cutoff,
                       'DIRT_PROGRESSION_ARCHIVE_NOT_AVAILABLE')
        members = publisher._recent(day - timedelta(days=publisher.ability.LAG), cutoff)
        refs = [publisher.morning.reference(member) for member in members]
        common.require(refs == replay['recent_formal_sources'][stamp], 'DIRT_PROGRESSION_MORNING_SED_DRIFT')
        for member, ref in zip(members, refs, strict=True):
            digest = ref['member_sha256']
            if digest not in decoded:
                decoded[digest] = _past_values(_late_form(member))
        visible = pd.concat([past, *(decoded[ref['member_sha256']] for ref in refs)], ignore_index=True)
        facts[stamp] = _past_facts(visible, set(rows.horse_id))
        verified[stamp] = {'cutoff': cutoff.isoformat(), 'formal_sed': refs}
    return facts, verified


def _replay(panel, cards, coeffs, split, vectors, history_proof):
    joined = panel.rows[KEYS].merge(cards, on=KEYS, how='left', validate='one_to_one')
    common.require(len(joined) == len(panel.rows) and joined.track_code.eq(2).all(), 'DIRT_PROGRESSION_CARD_NOT_MATCHED')
    diagnostics = []
    v8 = draw.apply(joined, panel.sizes, panel.p, coeffs[0], on_fallback=diagnostics.append)
    v9 = pace.apply(joined, panel.sizes, v8, coeffs[1], on_fallback=diagnostics.append)
    middle = joined.distance.between(*pace.LIMITS).to_numpy()[panel.starts]
    np.testing.assert_array_equal(v8[~middle[panel.races]], v9[~middle[panel.races]])
    common.require(diagnostics == [{}, {}], 'DIRT_PROGRESSION_BASELINE_FALLBACK')
    anchored = probe.Panel(panel.rows.assign(**dict(zip(HEADS, v9.T, strict=True))))
    if split == 'morning':
        actual = panel.rows[KEYS].merge(vectors[KEYS + [f'v9_{head}' for head in HEADS]], on=KEYS,
                                      validate='one_to_one')
        np.testing.assert_array_equal(actual[KEYS].to_numpy(), panel.rows[KEYS].to_numpy())
        np.testing.assert_array_equal(actual[[f'v9_{head}' for head in HEADS]].to_numpy(float), v9)
    elif split in CHECK:
        expected = history_proof['scope'][f'{split}-dirt']
        events = previous.previous._events
        before, after = events(panel, v8), events(anchored, v9)
        common.require(expected['races'] == len(middle) and expected['adjusted_races'] == middle.sum()
                       and all(abs(float(((after[k][0] - before[k][0])[middle]).sum() / after[k][1][middle].sum())
                                       - expected['middle_loss_delta'][k]) < 1e-12 for k in METRICS),
                       'DIRT_PROGRESSION_HISTORICAL_V9_DRIFT')
    return anchored, joined, {'races': len(middle), 'v9_middle_races': int(middle.sum()), 'runners': len(v9),
                              'prediction_sha': transfer.core._hash(v9)}


def _design(panel, cards, facts, morning):
    rows = cards.assign(course=cards.race_id.str[4:6], band=np.digitize(cards.distance, weak_bands()))
    if morning:
        past = pd.concat([_prior(part, facts[stamp]) for stamp, part in rows.groupby('race_date')]).reindex(rows.index)
    else:
        past = _prior(rows, facts)

    def columns(names):
        return past[list(names)].to_numpy(float, na_value=np.nan)

    def frame(*terms):
        return transfer._standardize(pd.DataFrame(np.column_stack(terms)), panel)

    all_pace = columns(f'all_{key}' for key in PACE_TERMS)
    trip_pace = columns(f'trip_{key}' for key in PACE_TERMS)
    pair, stable = (columns(f'{kind}_{key}' for key in PAIR_TERMS) for kind in ('pair', 'stable'))
    counts = columns(f'{kind}_count' for kind in ('all', 'trip', 'pair', 'stable'))
    weights = np.nan_to_num(counts, nan=0) / (np.nan_to_num(counts, nan=0) + 3)
    ages = columns(f'{kind}_days' for kind in ('all', 'trip', 'pair', 'stable'))
    recency = np.exp(-ages / 180)
    last_distance = past.last_distance.to_numpy(float, na_value=np.nan)
    close_trip = np.exp(-np.abs(rows.distance.to_numpy(float) - last_distance) / 200)
    early = rows.form_early_pos_frac_mean3.to_numpy(float, na_value=np.nan)
    known_early = np.add.reduceat(np.isfinite(early), panel.starts)
    leaders = np.add.reduceat(early <= .25, panel.starts)
    pressure = np.where(known_early >= 3, leaders / np.maximum(known_early, 1) - .30, 0)[panel.races]
    jockey_change = rows.jockey_id.ne(past.last_jockey).where(rows.jockey_id.notna() & past.last_jockey.notna())
    trainer_change = rows.trainer_id.ne(past.last_trainer).where(rows.trainer_id.notna() & past.last_trainer.notna())
    rider_changed = jockey_change.to_numpy(float, na_value=np.nan)
    trainer_changed = trainer_change.to_numpy(float, na_value=np.nan)
    base_pair = columns(('all_finish_score', 'all_clock_midpack_gap', 'all_turn_gain'))
    pair_advantage = (pair - base_pair) * weights[:, 2, None] * recency[:, 2, None]
    stable_advantage = (stable - base_pair) * weights[:, 3, None] * recency[:, 3, None]
    curve = rows[['last5_clock_sd', 'last5_clock_trend', 'last5_finish_span', 'last5_runs', 'workout_relative_index']].to_numpy(float, na_value=np.nan)
    model_win = np.sqrt(panel.p[:, [0]])
    design = {
        'corner_shape': frame(all_pace, all_pace[:, :3] * recency[:, :1]),
        'target_trip': frame(trip_pace * weights[:, 1:2], all_pace * close_trip[:, None], np.log1p(counts[:, 1])),
        'pressure_response': frame(all_pace[:, :4], all_pace[:, :4] * pressure[:, None],
                                   all_pace[:, 1] * all_pace[:, 3]),
        'jockey_pair': frame(pair_advantage, pair * weights[:, 2:3], np.log1p(counts[:, 2]), recency[:, 2]),
        'rider_change': frame(rider_changed, rider_changed * recency[:, 0], rider_changed * close_trip,
                              rider_changed[:, None] * base_pair),
        'trainer_change': frame(trainer_changed, trainer_changed * recency[:, 0], stable_advantage,
                                np.log1p(counts[:, 3])),
        'partnership_progression': frame(pair_advantage, all_pace[:, :3] * weights[:, 2:3],
                                         pair_advantage * pressure[:, None]),
        'clock_stability': frame(all_pace[:, 4], curve[:, :4], curve[:, :3] * pressure[:, None],
                                 all_pace[:, 4] * curve[:, 0]),
        'unseen_pace': frame(np.isfinite(all_pace[:, :3]), np.log1p(counts[:, 0]),
                             curve[:, 4] * (1 - weights[:, 0]), (1 - weights[:, 0, None]) * model_win),
        'combined': frame(all_pace, all_pace[:, :3] * pressure[:, None], pair_advantage, stable_advantage,
                          trip_pace * weights[:, 1:2], rider_changed, trainer_changed, curve[:, :3]),
    }
    cut = rows.band.to_numpy()[panel.starts]
    corner_support = np.isfinite(all_pace[:, 1:3]).any(axis=1)
    rider_support = weights[:, 2] > 0
    gates = dict(zip(GATES, (np.ones(len(cut), dtype=bool), cut == 0, cut == 1, cut == 2,
                             np.add.reduceat(corner_support, panel.starts) >= .50 * panel.sizes,
                             np.add.reduceat(rider_support, panel.starts) >= .25 * panel.sizes), strict=True))
    coverage = {'corner_runners': int(corner_support.sum()), 'pair_runners': int(rider_support.sum()),
                'known_rider_change_runners': int(np.isfinite(rider_changed).sum()),
                'exact_course_band_runners': int(np.isfinite(counts[:, 1]).sum()),
                'scopes': {name: {'races': int(mask.sum()), 'days': len(set(panel.days[mask])),
                                  'runners': int(panel.sizes[mask].sum())} for name, mask in gates.items()}}
    return design, gates, coverage


def _paired(panel, gate, values):
    events = previous.previous._events
    new, old = events(panel, values), events(panel, panel.p)
    days, idx = np.unique(panel.days[gate], return_inverse=True)
    return {m: {str(day): {'loss_delta_sum': float(change), 'denominator': int(n)}
                for day, change, n in zip(days, np.bincount(idx, weights=(new[m][0] - old[m][0])[gate]),
                                          np.bincount(idx, weights=new[m][1][gate]), strict=True)}
            for m in METRICS}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    active, coefficients, cards, archive, replay, vectors, proof, pins = sources()
    panels = {split: panel for (surface, split), panel in probe._prepared() if surface == 'dirt'}
    prior = _past_values(pd.read_parquet(ARCHIVE.with_name('form.parquet'), columns=[*KEYS, *RAW, 'jockey_id', 'trainer_id']))
    historical = _past_facts(prior, set().union(*(set(p.rows.horse_id) for split, p in panels.items() if split != 'morning')))
    observed, morning_proof = _morning_facts(archive, replay, prior, panels['morning'])
    del prior
    designs, gates, coverage, base = {}, {}, {}, {}
    for split, panel in panels.items():
        morning = split == 'morning'
        panels[split], frame, base[split] = _replay(panel, cards['morning' if morning else 'historical'],
                                                   coefficients, split, vectors, proof)
        designs[split], gates[split], coverage[split] = _design(panels[split], frame,
                                                               observed if morning else historical, morning)
    rules = [dict(family=f, penalty=p, share=w, scope=g) for f, p, w, g in product(FAMILIES, PENALTIES, SHARES, GATES)]
    rules = {common.digest(rule): rule for rule in rules}
    registration = common.seal({'baseline': active, 'baseline_replay': base, 'input_pins': pins,
                                'code_sha': common.file_sha(Path(__file__)), 'morning_sources': morning_proof,
                                'fit': '2023 development', 'selection': '2024 development', 'fixed_checks': list(CHECK),
                                'same_day_odds_columns': [], 'feature_columns': list(CARD), 'rules': rules,
                                'archive_result_lag_days': publisher.ability.LAG,
                                'labels': 'Winner log loss, top-two Brier and JRA paid-place Brier by actual eligibility.'},
                               'registration_sha')
    store.write_json('registration.json', registration)
    print(f'Dirt v9 replay verified for all periods; fitting {len(FAMILIES) * len(PENALTIES)} designs', flush=True)
    fits = {(f, p): residual._fit(panels['2023'], designs['2023'][f], p) for f, p in product(FAMILIES, PENALTIES)}
    fit_path = store.write_json('coefficients.json', {f'{k}/{p}': v.tolist() for (k, p), v in fits.items()})
    validation = panels['2024']
    board = previous.evaluate(validation, designs['2024'], gates['2024'], fits, rules)
    summ = previous.previous._summaries
    event = previous.previous._events
    base_losses = summ(event(validation, validation.p), gates['2024'])

    def ordering(item):
        name = rules[item]['scope']
        components = [board[item]['results'][name][m]['delta'] / base_losses[name][m] for m in METRICS]
        return max(components), sum(components), item

    best_scope = {g: min((key for key, rule in rules.items() if rule['scope'] == g), key=ordering) for g in GATES}
    best_family = {f: min((key for key, rule in rules.items() if rule['family'] == f), key=ordering) for f in FAMILIES}
    fixed = {key: rules[key] for key in sorted(set(best_family.values()) | set(best_scope.values()))}
    selection = common.seal({'registration_sha': registration['registration_sha'], 'by_scope': best_scope,
                             'by_family': best_family, 'frozen': fixed, 'coefficients_sha': common.file_sha(fit_path),
                             'method': '2024 minimum worst relative loss across three heads, then relative loss sum.'},
                            'selection_sha')
    store.write_json('development.json', board)
    store.write_json('selection.json', selection)
    print(f'Dirt {len(rules)} rules screened in 2024, {len(fixed)} frozen before checking 2025/2026/morning', flush=True)
    result = {split: previous.evaluate(panels[split], designs[split], gates[split], fits, fixed, detailed=True) for split in CHECK}
    deltas = {}
    for key, rule in fixed.items():
        fitspec = (rule['family'], rule['penalty'])
        deltas[key] = {}
        for split in CHECK:
            panel = panels[split]
            gate = gates[split][rule['scope']]
            proposal = panel._balanced(designs[split][fitspec[0]] @ fits[fitspec])
            adjusted = np.where(gate[panel.races, None], panel.p + rule['share'] * (proposal - panel.p), panel.p)
            deltas[key][split] = _paired(panel, gate, adjusted)
    paired = store.write_json('candidate-paired-days.json', deltas)

    def improves(key, split):
        return all(record['delta'] is not None and record['delta'] < 0
                   for record in result[split][key]['results'][fixed[key]['scope']].values())

    return store.write_json('report.json', common.seal({'registration_sha': registration['registration_sha'],
        'selection_sha': selection['selection_sha'], 'rules_screened': len(rules), 'frozen_count': len(fixed),
        'baseline_replay': base, 'coverage': coverage, 'frozen_candidates': fixed, 'frozen_checks': result,
        'candidate_paired_days_sha': common.file_sha(paired), 'same_day_odds_used': False,
        'all_three_2025_2026': [key for key in fixed if all(improves(key, split) for split in CHECK[:2])],
        'all_three_2025_2026_morning': [key for key in fixed if all(improves(key, split) for split in CHECK)],
        'limitations': 'Annual replay and original saved mornings are reused from baseline development. The present shortlist used only 2024 for selection. No new future races.'}, 'report_sha'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
