"""Test chronological turf clock, grade movement and race-shape features against v9."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_pace_release as pace
from . import stable_forecast as publisher
from . import stable_v9_turf_collateral_study as incumbent

common, p, serving, ROOT = incumbent.common, incumbent.probe, incumbent.serving, incumbent.ROOT
KEYS, METRICS, LAG, CHECK = p.KEYS, p.METRICS, incumbent.LAG, incumbent.CHECK
RAW = ('distance', 'track_code', 'finish_order', 'abnormal_code', 'finish_time', 'first_3f', 'last_3f',
       'corner_2', 'corner_3', 'corner_4')
CARD = tuple(dict.fromkeys((
    'track_code', 'distance', *pace.RAW_FEATURES, 'joken_code', 'grade_code', 'venue_code',
    'previous_days_ago', 'last5_runs', 'last5_finish_sd', 'last5_clock_sd', 'workout_relative_index',
    'workout_relative_finish', 'workout_fresh_index', 'sire_surface_distance_top3_advantage',
    'damsire_surface_distance_top3_advantage',
)))
CLASS = {'A1': 0., 'A3': 1., '05': 2., '10': 3., '16': 4., 'OP': 5.}
GRADED = {6: .5, 3: 1., 2: 1.5, 1: 2.}
FAMILIES = ('course_clock', 'sectional_pace', 'class_movement', 'route_clock', 'rest_workout',
            'draw_run_style', 'graduation_clock', 'combined')
SCOPES = ('all', 'short', 'middle', 'long', 'clock_supported')
PENALTIES, SHARES = (.015, .06, .24), (.125, .25, .50, .75)


def _grade(rows):
    condition = rows.joken_code.str.strip().str.upper().map(CLASS)
    listed = rows.grade_code.map(GRADED).fillna(0.)
    return condition + listed.where(condition.eq(CLASS['OP']), 0.)


def _saved_sed(member):
    """Decode only the historical performance fields used by the challenger."""
    day = member.day
    offsets = {field.name: field for field in publisher.LAYOUT.fields}
    records, rejects, _ = publisher.split_records(member.raw, publisher.LAYOUT.data_length)
    common.require(not rejects, 'TURF_CLOCK_FORMAL_SED_REJECTS')
    result = []
    for line, _, raw in records:
        rid = publisher.race_id_from_key(raw[:8].decode('ascii'), file_year=day.year)
        if rid is None:
            continue
        common.require(raw[18:26] == day.strftime('%Y%m%d').encode(), 'TURF_CLOCK_SED_DATE')
        values = {name: publisher.decode_field(raw, offsets[name], line) for name in RAW}
        status, order = values['abnormal_code'], values['finish_order']
        if values['track_code'] != 1 or not (status in (0, 3, 4, 5, 6) or (status is None and (order or 0) > 0)):
            continue
        horse = publisher.horse_id_from_blood_no(raw[10:18].decode('ascii'), race_year=day.year)
        values['finish_order'] = order if status not in (3, 4) and (order or 0) > 0 else None
        clock = values['finish_time']
        values['finish_time'] = clock.total_seconds() if clock else np.nan
        result.append((day.isoformat(), rid, horse, int(raw[8:10]), *(values[k] for k in RAW)))
    frame = pd.DataFrame(result, columns=[*KEYS, *RAW])
    return frame.assign(**{name: pd.to_numeric(frame[name]) for name in RAW})


def _clock_facts(raw, metadata):
    h = raw.loc[raw.track_code.eq(1)].copy()
    h = h.merge(metadata, how='left', on=KEYS, validate='one_to_one')
    h['venue'] = h.race_id.str[4:6]
    h['past_day'] = pd.to_datetime(h.race_date).astype('datetime64[us]')
    roster = h.groupby('race_id', sort=False).horse_number.transform('size')
    size = (roster - 1).where(roster.gt(1))
    order = h.finish_order.where(h.finish_order.between(1, roster))
    valid = order.notna() & ~h.abnormal_code.isin((3, 4))
    t = h.finish_time.where(valid & h.finish_time.between(40, 280))
    early = h.first_3f.where(valid & h.first_3f.between(28, 47))
    late = h.last_3f.where(valid & h.last_3f.between(28, 52))
    corner = [h[f'corner_{i}'].where(h[f'corner_{i}'].between(1, roster)) for i in (2, 3, 4)]
    h['clock_km'] = t * 1000 / h.distance
    h['early_split'], h['late_split'] = early, late
    race = h.groupby(['past_day', 'venue', 'distance', 'race_id'], sort=False)[['clock_km', 'early_split', 'late_split']].median()
    day = race.groupby(level=[0, 1, 2]).median().reset_index()
    reference_cols = ['clock_km', 'early_split', 'late_split']
    par = (day.sort_values('past_day').groupby(['venue', 'distance'], as_index=True)
           .rolling('730D', on='past_day', closed='left', min_periods=6)[reference_cols].mean().reset_index())
    joined = h[['past_day', 'venue', 'distance']].merge(par, on=['past_day', 'venue', 'distance'],
                                                       validate='many_to_one', sort=False)
    h['speed_par'] = joined.clock_km.to_numpy() - h.clock_km.to_numpy()
    h['early_par'] = joined.early_split.to_numpy() - early.to_numpy()
    h['late_par'] = joined.late_split.to_numpy() - late.to_numpy()
    h['race_quality'] = h.speed_par.groupby(h.race_id).transform('median')
    h['finish_quality'] = 1 - (order - 1) / size
    h['stretch_gain'] = (corner[2] - order) / size
    h['turn_gain'] = (corner[1] - corner[2]) / size
    h['front'] = 1 - (corner[0].fillna(corner[1]) - 1) / size
    h['kick'] = late.groupby(h.race_id).transform('median') - late
    h['won'] = order.eq(1).astype(float).where(valid)
    return h[['horse_id', 'past_day', 'venue', 'distance', 'class_strength', 'old_weight',
              'speed_par', 'early_par', 'late_par', 'race_quality', 'finish_quality',
              'stretch_gain', 'turn_gain', 'front', 'kick', 'won']]


def _history(pins, dates, historical_cards):
    raw_path = incumbent.form.core.refine.RELEASE / 'form.parquet'
    archive_path = raw_path.with_name('manifest.json')
    archive = p.roi._sealed(archive_path, 'release_sha')
    pins.update({str(path): common.file_sha(path) for path in (archive_path, raw_path)})
    common.require(pins[str(raw_path)] == archive['files'][raw_path.name], 'TURF_CLOCK_ARCHIVE_BYTES')
    raw = pd.read_parquet(raw_path, columns=[*KEYS, *RAW], filters=[('track_code', '==', 1)])
    metadata = historical_cards[KEYS].assign(class_strength=_grade(historical_cards),
                                              old_weight=historical_cards.carried_weight)
    all_history = _clock_facts(raw, metadata)
    morning_path = incumbent.form.core.MORNING
    morning = incumbent.form.core.refine.rank._manifest(morning_path, 'jrdb-morning-dataset-v1')
    pins[str(morning_path)] = common.file_sha(morning_path)
    captured, cached, source, fact_cache = {}, {}, {}, {(): all_history}
    for stamp in np.unique(dates):
        cutoff = datetime.fromisoformat(morning['days'][stamp]['cutoff'])
        limit = date.fromisoformat(stamp) - timedelta(days=LAG)
        common.require(datetime.fromisoformat(archive['archive_ready_at']) <= cutoff, 'TURF_CLOCK_ARCHIVE_LATE')
        members = publisher._recent(limit, cutoff)
        for member in members:
            if member.source_id not in cached:
                cached[member.source_id] = _saved_sed(member)
        edition = tuple(member.source_id for member in members)
        if edition not in fact_cache:
            fact_cache[edition] = _clock_facts(pd.concat([raw, *(cached[key] for key in edition)], ignore_index=True),
                                               metadata)
        captured[stamp] = fact_cache[edition]
        source[stamp] = {'cutoff': cutoff.isoformat(), 'lag_endpoint': limit.isoformat(),
                         'formal_sed': [publisher.morning.reference(m) for m in members]}
    return all_history, captured, source


def _horse_history(cards, history):
    venue = cards.venue_code.astype('string').str.zfill(2)
    common.require(venue.notna().all() and venue.eq(cards.race_id.str[4:6]).all(), 'TURF_CLOCK_CARD_VENUE')
    query = cards[['horse_id', 'race_date', 'distance', 'venue_code']].rename(
        columns={'distance': 'target_distance', 'venue_code': 'target_course'}
    ).assign(row=np.arange(len(cards)), target_day=pd.to_datetime(cards.race_date), target_course=venue)
    joined = query.merge(history, on='horse_id', validate='many_to_many')
    age = (joined.target_day - joined.past_day).dt.days
    eligible = age.between(LAG, 420) & joined.finish_quality.notna()
    joined = joined.loc[eligible].sort_values(['row', 'past_day'], ascending=[True, False], kind='stable')
    take = joined.groupby('row', sort=False).head(7).copy()
    age = (take.target_day - take.past_day).dt.days.to_numpy()
    different = (take.target_distance - take.distance).abs().to_numpy()
    same = take.venue.eq(take.target_course).to_numpy()
    latest = take.drop_duplicates('row').set_index('row').reindex(range(len(cards)))
    longest = take.groupby('row', sort=False).tail(3)
    fast = incumbent.previous.weighted(take, ('speed_par', 'early_par', 'late_par', 'race_quality', 'finish_quality',
                                              'stretch_gain', 'turn_gain', 'front', 'kick'),
                                        np.exp(-age / 120), len(cards))
    local = incumbent.previous.weighted(take, ('speed_par', 'finish_quality', 'late_par'),
                                         np.exp(-age / 150 - different / 400) * (1 + same), len(cards))
    old = incumbent.previous.weighted(longest, ('speed_par', 'finish_quality'), np.ones(len(longest)), len(cards))
    support = take.speed_par.notna().groupby(take.row).sum().reindex(range(len(cards)), fill_value=0).to_numpy()
    fast['speed_change'] = fast.speed_par - old.speed_par
    fast['result_change'] = fast.finish_quality - old.finish_quality
    fast['class_change'] = _grade(cards) - latest.class_strength
    fast['weight_change'] = cards.carried_weight - latest.old_weight
    fast['latest_win'] = latest.won
    fast['latest_speed'] = latest.speed_par
    fast['latest_rating'] = latest.finish_quality
    fast['clock_support'] = support
    return pd.concat([fast, local.add_prefix('local_')], axis=1)


def _design(panel, card, history):
    if isinstance(history, dict):
        d = pd.concat([_horse_history(group.reset_index(drop=True), history[stamp]).set_axis(group.index)
                       for stamp, group in card.groupby('race_date', sort=True)]).reindex(card.index)
    else:
        d = _horse_history(card, history)

    def block(*cols):
        return incumbent.previous.form._standardize(d[list(cols)], panel)

    course = block('speed_par', 'latest_speed', 'race_quality', 'speed_change')
    section = block('early_par', 'late_par', 'front', 'turn_gain', 'stretch_gain', 'kick')
    route = block('local_speed_par', 'local_finish_quality', 'local_late_par', 'clock_support')
    move = block('class_change', 'weight_change', 'latest_win', 'latest_rating')
    steady = block('finish_quality', 'result_change', 'speed_change')
    extra = incumbent.previous.form._standardize(card[['workout_relative_index', 'workout_relative_finish',
        'workout_fresh_index', 'last5_finish_sd', 'last5_clock_sd', 'age', 'frame',
        'sire_surface_distance_top3_advantage', 'damsire_surface_distance_top3_advantage']], panel)
    rest = card.previous_days_ago.to_numpy(float, na_value=np.nan)
    layoff = np.where(np.isfinite(rest), np.clip((rest - 21.) / 100, -.21, 1.5), 0.)
    pace_raw = d.front.to_numpy(float)
    present = np.isfinite(pace_raw)
    observed = np.add.reduceat(present, panel.starts)
    press = np.add.reduceat(present & (pace_raw >= .70), panel.starts) / np.maximum(observed, 1)
    press = np.where(observed >= 3, press - .25, 0.)[panel.races]
    distance = card.distance.to_numpy(float)[panel.starts]
    long_trip = np.clip((card.distance.to_numpy(float) - 1650) / 600., -1.5, 2.)
    small_course = card.venue_code.isin(('01', '02', '03', '04', '07', '10')).to_numpy(float)
    draws = np.column_stack([section[:, [0, 2, 4]], extra[:, 6], section[:, 2] * extra[:, 6],
                            section[:, 0] * press, section[:, 3] * press, section[:, 4] * press,
                            section[:, 2] * extra[:, 6] * small_course])
    class_clock = np.column_stack([move, course, move[:, 0] * course[:, 0], move[:, 1] * section[:, 1],
                                   move[:, 0] * extra[:, 5], move[:, 2] * course[:, 0]])
    freshness = np.column_stack([steady, extra[:, :6], steady[:, 0] * layoff,
                                 extra[:, 0] * layoff, extra[:, 2] * layoff, course[:, 3] * layoff])
    designs = (course, np.column_stack([section, section[:, 0] * press, section[:, 1] * press,
                                       section[:, 1] * long_trip]), move,
               np.column_stack([route, route[:, 0] * long_trip, route[:, 2] * press, extra[:, 7:]]),
               freshness, draws, class_clock, np.column_stack([course, section, route, class_clock, freshness, draws]))
    support = np.add.reduceat(d.clock_support.to_numpy() >= 2, panel.starts) / panel.sizes
    scopes = (np.ones(len(distance), dtype=bool), distance <= 1400, (distance > 1400) & (distance <= 2000),
              distance > 2000, support >= .50)
    return dict(zip(FAMILIES, designs, strict=True)), dict(zip(SCOPES, scopes, strict=True)), d


def _day_sums(panel, values, selected):
    events = p.accuracy._events(panel.rows, values, panel.labels)
    days = panel.days[selected]
    return {m: {str(day): {'loss_delta_sum': float((events[m][0] - panel.base[m][0])[selected][days == day].sum()),
                           'denominator': int(panel.base[m][1][selected][days == day].sum())}
                for day in np.unique(days)} for m in METRICS}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    draw, base = pace.draw, incumbent.previous.residual
    _, pins = base._feature_inputs()
    now = datetime.now(UTC)
    deploy = serving.dirt_pace_activation_path(ROOT)
    active = p.roi._sealed(deploy, 'active_sha')
    parent = serving.dirt_draw_activation(ROOT, now=now)
    turf = serving.turf_identity_activation(ROOT, now=now)
    common.require(active == serving.release_for(ROOT, date.fromisoformat(active['effective_date']), now=now),
                   'TURF_CLOCK_CURRENT_ROUTE')
    draw_coeff, pace_coeff = draw.load(ROOT, parent, turf), pace.load(ROOT, active, parent)
    proof_path = p.INPUT / 'report.json'
    proof = p.roi._sealed(proof_path, 'report_sha')
    reg_path = p.INPUT / 'registration.json'
    prior = p.roi._sealed(reg_path, 'registration_sha')
    common.require(prior['registration_sha'] == proof['registration_sha'] and prior['market_prices_at_target_used'] is False
                   and proof['release_sha'] == turf['release_sha'], 'TURF_CLOCK_BASELINE_PRICE_PROOF')
    for path in (Path(__file__), Path(incumbent.__file__), Path(incumbent.previous.__file__), Path(base.__file__),
                 deploy, proof_path, reg_path, pace.release_path(ROOT), draw.release_path(ROOT),
                 serving.turf_identity_release_path(ROOT)):
        pins[str(path)] = common.file_sha(path)
    panels = {split: pan for (side, split), pan in p._prepared() if side == 'turf'}
    card_sources = {'historical': p.forecast.dirt.t.HISTORY,
                    'morning': p.forecast.c.REPLAY.with_name('morning-features.parquet')}
    compact = {split: pd.read_parquet(path, columns=[*KEYS, *CARD], filters=[('track_code', '==', 1)])
               for split, path in card_sources.items()}
    for split in panels:
        path = p.roi._pinned(p.INPUT, proof, f'{split}/forecasts.parquet')
        pins[str(path)] = common.file_sha(path)
    historical, morning, receipt = _history(pins, panels['morning'].days, compact['historical'])
    common.require(not set(panels['2026'].days) & set(panels['morning'].days), 'TURF_CLOCK_SAVED_OVERLAP')
    trial = ({'family': f, 'penalty': pen, 'share': weight, 'scope': s}
             for f, pen, weight, s in product(FAMILIES, PENALTIES, SHARES, SCOPES))
    rules = {common.digest(rule): rule for rule in trial}
    registration = common.seal({'code_and_input_sha': pins, 'production_release_sha': active['release_sha'],
        'rules': rules, 'fit': '2023', 'selection': '2024 only', 'test': list(CHECK),
        'past_result_lag_days': LAG, 'scope': 'archived same-venue/distance par, official paid place labels',
        'saved_cutoffs': receipt, 'used_same_day_win_place_odds': False,
        'historical_card_ingestion_time_known': False, 'reused_saved_cohort': True,
    }, 'registration_sha')
    store.write_json('registration.json', registration)
    designs, scopes, coverage = {}, {}, {}
    for split, panel in panels.items():
        card = panel.rows[KEYS].merge(compact['morning' if split == 'morning' else 'historical'],
                                    on=KEYS, how='left', validate='one_to_one')
        common.require(card.track_code.eq(1).all() and card.distance.gt(0).all(), 'TURF_CLOCK_CARD_COVERAGE')
        before = draw.apply(card, panel.sizes, panel.p, draw_coeff)
        current = pace.apply(card, panel.sizes, before, pace_coeff)
        np.testing.assert_array_equal(current, panel.p)
        designs[split], scopes[split], observed = _design(panel, card, morning if split == 'morning' else historical)
        coverage[split] = {'races': len(panel.sizes), 'runners': len(panel.p), 'days': len(set(panel.days)),
                           'baseline_sha': incumbent.previous.digest(current),
                           'scope_races': {k: int(x.sum()) for k, x in scopes[split].items()},
                           'observed_runners': {k: int(v) for k, v in observed.notna().sum().items()}}
        if split == 'morning':
            shocked = card.assign(win_odds=1., place_odds=999., ref_win=99., ref_place=111., popularity=9.)
            changed, gates, _ = _design(panel, shocked, morning)
            for f in FAMILIES:
                np.testing.assert_array_equal(changed[f], designs[split][f])
            for s in SCOPES:
                np.testing.assert_array_equal(gates[s], scopes[split][s])
        print(split, coverage[split]['scope_races'], flush=True)
    fits = {(f, pen): base._fit(panels['2023'], designs['2023'][f], pen)
            for f, pen in product(FAMILIES, PENALTIES)}
    saved_fit = store.write_json('coefficients.json', {f'{f}/{k}': v.tolist() for (f, k), v in fits.items()})

    def forecasts(period, ids):
        panel = panels[period]
        cached = {}
        for key in ids:
            trial = rules[key]
            fit = trial['family'], trial['penalty']
            if fit not in cached:
                cached[fit] = panel._balanced(designs[period][fit[0]] @ fits[fit]) - panel.p
            mask = scopes[period][trial['scope']][panel.races]
            revised = np.where(mask[:, None], panel.p + trial['share'] * cached[fit], panel.p)
            panel.check(revised)
            yield key, revised

    dev = panels['2024']
    board = {}
    for key, y in forecasts('2024', rules):
        take = scopes['2024'][rules[key]['scope']]
        old = {m: float(dev.base[m][0][take].sum() / dev.base[m][1][take].sum()) for m in METRICS}
        events = p.accuracy._events(dev.rows, y, dev.labels)
        delta = {m: float(events[m][0][take].sum() / events[m][1][take].sum()) - old[m] for m in METRICS}
        board[key] = {'base': old, 'delta': delta, 'races': int(take.sum())}

    def rank(key):
        r = board[key]
        rel = [r['delta'][m] / r['base'][m] for m in METRICS]
        return max(rel), sum(rel), key

    by_family = {f: min((key for key in board if rules[key]['family'] == f), key=rank) for f in FAMILIES}
    by_scope = {s: min((key for key in board if rules[key]['scope'] == s), key=rank) for s in SCOPES}
    chosen = sorted(set(by_family.values()) | set(by_scope.values()))
    selection = common.seal({'registration_sha': registration['registration_sha'], 'board': board,
        'family': by_family, 'scope': by_scope, 'best': min(chosen, key=rank),
        'coefficients_file_sha': common.file_sha(saved_fit),
    }, 'selection_sha')
    store.write_json('selection.json', selection)
    print('fixed before comparison', len(chosen), 'from', len(board), flush=True)
    prediction = {split: dict(forecasts(split, chosen)) for split in CHECK}
    results, paired, frames = {}, {}, []
    for key in chosen:
        r = rules[key]
        row = {split: incumbent._bound({split: panels[split]}, {split: prediction[split][key]}, r, scopes,
                                       by_morning=split == 'morning') for split in CHECK}
        row['pooled'] = incumbent._bound({split: panels[split] for split in CHECK[:2]},
                                         {split: prediction[split][key] for split in CHECK[:2]}, r, scopes)
        results[key] = {'rule': r, **row}
        paired[key] = {split: _day_sums(panels[split], prediction[split][key], scopes[split][r['scope']])
                       for split in CHECK}
        saved = panels['morning']
        frames.append(saved.rows[[*KEYS, 'win', 'top2', 'top3', 'place', 'place_training_eligible']].assign(
            candidate=key, affected=scopes['morning'][r['scope']][saved.races],
            **{f'base_{head}': saved.p[:, j] for j, head in enumerate(p.HEADS)},
            **{f'candidate_{head}': prediction['morning'][key][:, j] for j, head in enumerate(p.HEADS)},
        ))
    data = store.write_parquet('morning-vectors.parquet', pd.concat(frames, ignore_index=True))
    pairs = store.write_json('paired-days.json', paired)
    passing = [key for key in chosen if all(max(results[key][split]['delta'].values()) < 0 for split in CHECK)]
    return store.write_json('report.json', common.seal({'production_release_sha': active['release_sha'],
        'registration_sha': registration['registration_sha'], 'selection_sha': selection['selection_sha'],
        'rules_screened': len(board), 'rules_fixed': len(chosen), 'coverage': coverage,
        'best': selection['best'], 'full_field_best': by_scope['all'], 'results': results,
        'all_three_every_confirmation': passing, 'used_same_day_win_place_odds': False,
        'morning_price_column_invariance': True, 'morning_prediction_file_sha': common.file_sha(data),
        'paired_days_file_sha': common.file_sha(pairs),
    }, 'report_sha'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    print(run(cli.parse_args().output), flush=True)
