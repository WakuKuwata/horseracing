"""Evaluate causal JRDB opponent and timing ratings on the registered dirt route."""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_turf_clock_release as anchor
from . import stable_v9_dirt_kyi_followup as audit
from . import stable_v9_dirt_progression as old
from .stable_v7_residual_morning_parity import _morning_raw

common, serving, publisher = old.common, old.serving, old.publisher
probe, pace, draw = old.probe, old.pace, old.draw
KEYS, HEADS, METRICS, HOLDOUT = old.KEYS, old.HEADS, old.METRICS, old.CHECK
ROOT = common.ROOT
DEPLOY = serving.artifact_root(ROOT) / 'deployment/turf-clock-20261202-v1'
RAW = ('distance', 'track_code', 'finish_order', 'finish_time')
CARD = ('track_code', 'distance', *pace.RAW_FEATURES)
PROFILE = ('overall', 'overall_clock', 'dirt_quick', 'dirt_long', 'dirt_clock', 'turf', 'turf_clock')
HALF = np.array([365., 270., 105., 540., 380., 500., 380.])
STEP = np.array([.27, .24, .51, .29, .32, .28, .29])
# Profiles updated by a race on either surface, and profiles based on timing margins.
CHANNELS = {1: (0, 1, 5, 6), 2: (0, 1, 2, 3, 4)}
MARGIN = {1, 4, 6}
FAMILIES = ('dirt_finish', 'dirt_clock', 'turf_transfer', 'pairwise_speed', 'acceleration', 'expectation_residual',
            'course_and_trip', 'opponent_class', 'inexperienced_transfer', 'large_field_speed', 'ability_confirmation', 'combined')
SCOPES = ('all_dirt', 'short', 'middle', 'long', 'thin_dirt', 'local_supported', 'many_runners')
PENALTIES, SHARES = (.025, .12, .5), (.125, .35, .65)
LAG = publisher.ability.LAG


def _input(path, key, pins):
    pins[str(path)] = common.file_sha(path)
    return old.sealed(path, key)


def _verify(path, expected, pins):
    pins[str(path)] = common.file_sha(path)
    common.require(pins[str(path)] == expected, 'DIRT_OPPONENT_INPUT_HASH')
    return path


def _baseline():
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    switched = _input(DEPLOY / 'receipt.json', 'receipt_sha', pins)
    preflight = _input(DEPLOY / 'preflight.json', 'preflight_sha', pins)
    v10_path = serving.turf_clock_release_path(ROOT)
    v10 = _input(v10_path, 'release_sha', pins)
    parent = _input(serving.dirt_pace_activation_path(ROOT), 'active_sha', pins)
    now = datetime.now(UTC)
    effective = date.fromisoformat(switched['effective_date'])
    active = serving.release_for(ROOT, effective, now=now)
    common.require(active == switched['flat'] and active['model_version'] == serving.TURF_CLOCK_MODEL
                   and active['release_sha'] == v10['release_sha'] == preflight['release_sha']
                   and parent == switched['previous_flat']
                   and v10['parent_release_sha'] == active['dirt_pace_release_sha'] == parent['release_sha']
                   and switched['preflight']['preflight_sha'] == preflight['preflight_sha']
                   and preflight['dirt_exact_v9'] and sum(d['saved_dirt_races'] for d in preflight['days']) == 49,
                   'DIRT_OPPONENT_WRONG_V10_ROUTE')
    anchor.verify_release(ROOT, v10)
    dparent = serving.dirt_draw_activation(ROOT, now=now)
    turf = serving.turf_identity_activation(ROOT, now=now)
    coefficients = draw.load(ROOT, dparent, turf), pace.load(ROOT, parent, dparent)
    history_proof = _input(old.PARITY / 'historical-report.json', 'report_sha', pins)
    morning_proof = _input(old.PARITY / 'report.json', 'report_sha', pins)
    common.require(history_proof['release_sha'] == morning_proof['release_sha'] == parent['release_sha'],
                   'DIRT_OPPONENT_PARENT_PARITY')
    vectors = pd.read_parquet(_verify(old.PARITY / 'morning-vectors.parquet', morning_proof['morning_vectors_parquet_sha'], pins))
    baseline = _input(probe.INPUT / 'report.json', 'report_sha', pins)
    common.require(baseline['release_sha'] == turf['release_sha'], 'DIRT_OPPONENT_ANCESTOR')
    for split in probe.SPLITS:
        path = probe.roi._pinned(probe.INPUT, baseline, f'{split}/forecasts.parquet')
        pins[str(path)] = common.file_sha(path)
    archive_path = probe.forecast.dirt.t.HISTORY
    _verify(archive_path, history_proof['research_feature_parquet_sha'], pins)
    morning_path = probe.forecast.c.REPLAY
    saved = _input(morning_path, 'morning_sha', pins)
    snapshots = probe.forecast.c.MORNING
    _verify(snapshots, saved['morning_manifest'], pins)
    _verify(morning_path, baseline['sources'][str(morning_path)], pins)
    origin = morning_path.with_name('morning-features.parquet')
    _verify(origin, saved['files'][origin.name]['sha256'], pins)
    cards = {name: pd.read_parquet(path, columns=[*KEYS, *CARD])
             for name, path in (('historical', archive_path), ('morning', origin))}
    panels, frames, checks = {}, {}, {}
    for (track, split), panel in probe._prepared():
        if track == 'dirt':
            panels[split], frames[split], checks[split] = old._replay(
                panel, cards['morning' if split == 'morning' else 'historical'], coefficients, split, vectors, history_proof)
    return active, parent, panels, frames, checks, saved, pins


def _history(saved, frames, pins):
    archive = _input(old.ARCHIVE, 'release_sha', pins)
    path = old.ARCHIVE.with_name('form.parquet')
    prior = pd.read_parquet(_verify(path, archive['files'][path.name], pins), columns=[*KEYS, *RAW])
    dates = sorted(frames['morning'].race_date.unique())
    manifest = publisher.rank._manifest(probe.forecast.c.MORNING, 'jrdb-morning-dataset-v1')
    raw = _morning_raw(manifest, dates)
    editions, receipts, supplements = {}, {}, {}
    must_match = ['track_code', 'distance', 'frame', 'carried_weight', 'age']
    for stamp in dates:
        day, cutoff = date.fromisoformat(stamp), datetime.fromisoformat(manifest['days'][stamp]['cutoff'])
        common.require(datetime.fromisoformat(archive['archive_ready_at']) <= cutoff, 'DIRT_OPPONENT_ARCHIVE_LATE')
        card = anchor._actual_cards(day, cutoff, raw[stamp]).loc[:, [*KEYS, *must_match]]
        want = frames['morning'].loc[frames['morning'].race_date.eq(stamp), [*KEYS, *must_match]]
        seen = want[KEYS].merge(card, on=KEYS, how='left', validate='one_to_one')
        np.testing.assert_array_equal(want[must_match].to_numpy(float), seen[must_match].to_numpy(float))
        members = publisher._recent(day - timedelta(days=LAG), cutoff)
        references = [publisher.morning.reference(member) for member in members]
        common.require(references == saved['recent_formal_sources'][stamp], 'DIRT_OPPONENT_SED_CUTOFF')
        edition = tuple(ref['member_sha256'] for ref in references)
        for digest, member in zip(edition, members, strict=True):
            if digest not in supplements:
                decoded = publisher._result_fields(member)[0][[*KEYS, *RAW]]
                common.require(decoded.race_date.gt(prior.race_date.max()).all(), 'DIRT_OPPONENT_SED_OVERLAP')
                supplements[digest] = decoded
        editions[stamp] = edition
        receipts[stamp] = {'cutoff': cutoff.isoformat(), 'formal_sed': references, 'native_card_runners': len(seen)}
    return prior, editions, supplements, receipts


def _ledger(history, horses, names, state, updated):
    frame = history.loc[history.track_code.isin((1, 2))].sort_values(['race_date', 'race_id', 'horse_number']).reset_index(drop=True)
    common.require(not frame.duplicated(KEYS).any() and frame.horse_id.notna().all(), 'DIRT_OPPONENT_FORM_KEYS')
    horse = names.get_indexer(frame.horse_id)
    common.require((horse >= 0).all(), 'DIRT_OPPONENT_FORM_UNKNOWN_HORSE')
    keep = names.isin(horses)[horse]
    retained = np.cumsum(keep) - 1
    days = pd.to_datetime(frame.race_date).to_numpy(dtype='datetime64[D]').astype(int)
    race = frame.race_id.to_numpy()
    track = frame.track_code.to_numpy(int)
    order = frame.finish_order.to_numpy(float, na_value=np.nan)
    elapsed = frame.finish_time.to_numpy(float, na_value=np.nan) / frame.distance.to_numpy(float)
    states = np.zeros((keep.sum(), len(PROFILE)))
    context = np.full((keep.sum(), 3), np.nan)
    for start, end in pairwise(np.r_[0, np.flatnonzero(race[:-1] != race[1:]) + 1, len(frame)]):
        count = end - start
        if count < 2:
            continue
        current = slice(start, end)
        codes, epoch = horse[current], days[start]
        market_free = state[:, codes] * np.exp2((updated[codes] - epoch) / HALF[:, None])
        positions = np.where((order[current] >= 1) & (order[current] <= count), order[current], count + 1)
        ranks = .5 + .5 * np.sign(positions[None, :] - positions[:, None])
        timing = elapsed[current]
        contrast = np.clip(.5 + (timing[None, :] - timing[:, None]) * 1000. / 4., 0, 1)
        margin = np.where(np.isfinite(contrast) & (positions[:, None] <= count) & (positions[None, :] <= count), contrast, ranks)
        active = CHANNELS[track[start]]
        outcomes = np.stack([margin if channel in MARGIN else ranks for channel in active])
        predicted = market_free[list(active)]
        expected = 1. / (1. + np.exp(predicted[:, None, :] - predicted[:, :, None]))
        variation = (outcomes - expected).sum(axis=2) / (count - 1)
        market_free[list(active)] += STEP[list(active), None] * variation
        state[:, codes] = market_free
        updated[codes] = epoch
        use = keep[current]
        ix = retained[current][use]
        states[ix] = market_free[:, use].T
        context[ix] = np.column_stack([variation[0], variation[1], (predicted[0].sum() - predicted[0])/(count-1)])[use]
    return frame.loc[keep, [*KEYS, 'track_code', 'distance']].reset_index(drop=True).assign(
        past_day=pd.to_datetime(frame.loc[keep, 'race_date']).to_numpy(),
        course=frame.loc[keep, 'race_id'].str[4:6].to_numpy(),
        **{name: states[:, i] for i, name in enumerate(PROFILE)},
        surprise=context[:, 0], clock_surprise=context[:, 1], field_strength=context[:, 2],
    )


def _relative_means(query, n, weights):
    idx = query.row.to_numpy(int)
    columns = ['surprise', 'clock_surprise', 'field_strength']
    values = query[columns].to_numpy(float)
    parts = []
    for col in values.T:
        ok = np.isfinite(col)
        denom = np.bincount(idx[ok], weights[ok], minlength=n)
        parts.append(np.bincount(idx[ok], weights[ok] * col[ok], minlength=n) / (.75 + denom))
    return np.column_stack(parts)


def _project(cards, ledger):
    n = len(cards)
    target = cards[['horse_id', 'race_date', 'race_id', 'distance']].assign(
        row=np.arange(n), current_day=pd.to_datetime(cards.race_date), current_course=cards.race_id.str[4:6],
    ).rename(columns={'distance': 'distance_now'}).drop(columns=['race_date', 'race_id'])
    history = ledger.drop(columns=['race_id', 'horse_number', 'race_date'])
    joined = target.merge(history, on='horse_id', validate='many_to_many')
    joined['age_days'] = (joined.current_day - joined.past_day).dt.days
    joined = joined.loc[joined.age_days.ge(LAG)].sort_values(['row','past_day'],ascending=[True,False],kind='stable')
    latest = joined.drop_duplicates('row').set_index('row').reindex(range(n))
    profile = latest[list(PROFILE)].to_numpy(float) * np.exp2(-latest.age_days.to_numpy(float)[:, None] / HALF)
    recent = joined.loc[joined.track_code.eq(2) & joined.age_days.le(540)].groupby('row', sort=False).head(8)
    days = recent.age_days.to_numpy(float)
    near = (recent.distance_now - recent.distance).abs().to_numpy(float)
    same = recent.current_course.eq(recent.course).to_numpy(bool)
    counts = np.bincount(recent.row.to_numpy(int), minlength=n)
    local_counts = np.bincount(recent.row.to_numpy(int), (same & (near <= 201.)).astype(float), minlength=n)
    fixed = np.exp2(-days / 160.)
    aggregate = _relative_means(recent, n, fixed)
    specific = _relative_means(recent, n, fixed * np.exp(-near/320.) * (1 + 1.6 * same))
    return np.nan_to_num(profile), aggregate, specific, counts, local_counts, latest.track_code.eq(1).to_numpy(bool)


def _design(panel, cards, projected):
    profile, aggregate, specific, observed, familiar, switches = projected
    n = np.maximum(1., observed + 1.)
    support = observed / (3. + observed)
    overall, overall_clock, dirt_quick, dirt_long, dirt_clock, rival_turf, turf_clock = profile.T
    now = old.transfer._standardize(cards[['age', 'carried_weight', 'frame']], panel)
    prediction = old.transfer._standardize(pd.DataFrame(np.log(np.maximum(panel.p, 1e-12))), panel)
    venue = cards.race_id.str[4:6].to_numpy()
    known_trip = np.isin(venue, ['01','02','03','04','05','06','07','08','09','10'])
    common.require(known_trip.all(), 'DIRT_OPPONENT_CARD_VENUE')
    large = (panel.sizes[panel.races] >= 14).astype(float)
    trip = np.clip((cards.distance.to_numpy(float)-1600.)/450., -1.5, 1.5)
    switch_strength = switches / np.sqrt(n)
    slope = dirt_quick-dirt_long
    combo = (dirt_long, dirt_quick, dirt_clock, overall, overall_clock, slope*support, specific,
             aggregate, rival_turf*switch_strength, turf_clock*switch_strength, dirt_clock*large,
             dirt_long*prediction[:, 0], dirt_clock*prediction[:, 1], now[:, 0]*slope)
    pieces = (
        (dirt_long, dirt_quick, overall), (dirt_clock, overall_clock, dirt_clock-dirt_long),
        (overall, rival_turf/np.sqrt(n), turf_clock/np.sqrt(n), dirt_long, turf_clock*switch_strength),
        (dirt_clock, overall_clock, dirt_clock*trip, overall_clock*now[:, 1]),
        (dirt_quick, dirt_long, slope*support, slope*now[:,0], slope*trip),
        (aggregate, dirt_long, dirt_clock*aggregate[:, 1]),
        (specific, specific-aggregate, dirt_clock*trip, specific[:,0]*np.log1p(familiar)),
        (aggregate[:,2], specific[:,2], dirt_long, dirt_long*specific[:,2], overall*aggregate[:,2]),
        (rival_turf*switch_strength, turf_clock*switch_strength, overall/np.sqrt(n), dirt_long*support, np.log1p(observed)),
        (dirt_long, dirt_clock, overall_clock, dirt_clock*large, aggregate[:,1]*large),
        (dirt_long, dirt_clock, dirt_clock*prediction[:,0], dirt_long*prediction[:,1], overall*prediction[:,2]), combo,
    )
    terms = dict(zip(FAMILIES, (old.transfer._standardize(pd.DataFrame(np.column_stack(x)), panel) for x in pieces), strict=True))
    distance = cards.distance.to_numpy(float)[panel.starts]
    gates = (np.ones(len(distance), dtype=bool), distance<=1400, (distance>1400)&(distance<=1800), distance>1800,
             np.add.reduceat(observed<3, panel.starts)>=.4*panel.sizes,
             np.add.reduceat(familiar>=1, panel.starts)>=.35*panel.sizes, panel.sizes>=14)
    return terms, dict(zip(SCOPES,gates,strict=True)), {'prior_dirt_runners': int((observed>0).sum()),
                                                       'locally_observed_runners': int((familiar>0).sum())}


def _success(cell, rule):
    return all(cell['results'][rule['scope']][m]['delta'] is not None and cell['results'][rule['scope']][m]['delta']<0 for m in METRICS)


@threadpool_limits.wrap(limits=1)
def run(output):
    store=ArtifactStore(output.resolve())
    active, parent, panels, cards, checks, saved, pins = _baseline()
    raw, editions, supplements, receipts = _history(saved, cards, pins)
    selected = pd.Index(pd.concat([card.horse_id for card in cards.values()], ignore_index=True).unique())
    names = pd.Index(pd.concat([raw.horse_id, *(item.horse_id for item in supplements.values())], ignore_index=True).unique())
    state, updated = np.zeros((len(PROFILE), len(names))), np.zeros(len(names), dtype=int)
    ledger = _ledger(raw, selected, names, state, updated)
    daily = {(): ledger}
    for edition in set(editions.values()) - {()}:
        later = pd.concat([supplements[record] for record in edition], ignore_index=True)
        extra = _ledger(later, selected, names, state.copy(), updated.copy())
        daily[edition] = pd.concat([ledger, extra], ignore_index=True)
    del raw
    print('Dirt v10 actual baseline and all six raw morning sources verified. Chronological archive built.', flush=True)
    designs,gates,coverage = {},{},{}
    for split,panel in panels.items():
        frame=cards[split]
        if split=='morning':
            parts=[_project(part, daily[editions[stamp]])
                   for stamp,part in frame.groupby('race_date',sort=True)]
            projected=[np.concatenate(x) for x in zip(*parts,strict=True)]
        else:
            projected=_project(frame,ledger)
        designs[split], gates[split], support = _design(panel, frame, projected)
        coverage[split] = checks[split] | support | {'scopes':{k:int(mask.sum()) for k,mask in gates[split].items()}}
        if split=='morning':
            altered=frame.assign(win_odds=99.9, place_low=2., place_high=6., ref_win=99., kijun_odds=9., popularity=1)
            changed, scopes, _ = _design(panel,altered,projected)
            for key,x in changed.items():
                np.testing.assert_array_equal(x,designs[split][key])
            for key,x in scopes.items():
                np.testing.assert_array_equal(x,gates[split][key])
    common.require(max(panels['2026'].days)<min(panels['morning'].days),'DIRT_OPPONENT_HOLDOUT_OVERLAP')
    rules=({'family':f,'penalty':p,'share':s,'scope':g} for f,p,s,g in product(FAMILIES,PENALTIES,SHARES,SCOPES))
    rules={common.digest(rule):rule for rule in rules}
    registration=common.seal({'active':active,'parent':parent,'input_sha':pins,'morning_sources':receipts,
                              'fit':2023,'select':2024,'holdouts':list(HOLDOUT),'rules':rules,
                              'same_day_odds_columns':[],'own_raw_fields':list(RAW),'formal_result_lag_days':LAG,
                              'historical_card_asof_proven':False},'registration_sha')
    store.write_json('registration.json',registration)
    residual=old.residual
    fits={(f,k):residual._fit(panels['2023'],designs['2023'][f],k) for f,k in product(FAMILIES,PENALTIES)}
    coeff=store.write_json('coefficients.json',{f'{f}/{k}':v.tolist() for (f,k),v in fits.items()})
    development=old.previous.evaluate(panels['2024'],designs['2024'],gates['2024'],fits,rules)
    baseline=old.previous.previous
    old_scores=baseline._summaries(baseline._events(panels['2024'],panels['2024'].p),gates['2024'])

    def order(key):
        g=rules[key]['scope']
        delta=[development[key]['results'][g][m]['delta']/old_scores[g][m] for m in METRICS]
        return max(delta),sum(delta),key

    layers={tag:{v:min((key for key,r in rules.items() if r[tag]==v),key=order) for v in options}
            for tag,options in (('family',FAMILIES),('scope',SCOPES))}
    shortlist={key:rules[key] for key in sorted(set(layers['family'].values())|set(layers['scope'].values()))}
    development_path=store.write_json('development.json',development)
    select=common.seal({'by_group':layers,'best':min(rules,key=order),'rules':shortlist,
                        'selection_year':2024,'registration_sha':registration['registration_sha'],
                        'coefficients_sha':common.file_sha(coeff),'development_sha':common.file_sha(development_path)},'selection_sha')
    store.write_json('selection.json',select)
    print(f'Screened {len(rules)} configurations in 2024, frozen {len(shortlist)} before holdout scoring.',flush=True)
    results={s:old.previous.evaluate(panels[s],designs[s],gates[s],fits,shortlist,detailed=True) for s in HOLDOUT}
    paired, vectors = {},[]
    for key,r in shortlist.items():
        paired[key]={}
        for split in HOLDOUT:
            panel=panels[split]
            f,k,a,g=(r[n] for n in ('family','penalty','share','scope'))
            revised=panel._balanced(designs[split][f]@fits[f,k])
            gate=gates[split][g]
            candidate=np.where(gate[panel.races,None],panel.p+a*(revised-panel.p),panel.p)
            panel.check(candidate)
            paired[key][split]=old._paired(panel,gate,candidate)
            if split=='morning':
                vectors.append(panel.rows[KEYS].assign(candidate=key,applied=gate[panel.races],**{
                    f'{kind}_{head}':p[:,i] for kind,p in (('v10',panel.p),('candidate',candidate))
                    for i,head in enumerate(HEADS)}))
    table=store.write_parquet('morning-vectors.parquet',pd.concat(vectors,ignore_index=True))
    evidence=store.write_json('candidate-paired-days.json',paired)
    return store.write_json('report.json',common.seal({'active_release_sha':active['release_sha'],
        'numeric_parent_release_sha':parent['release_sha'],'registration_sha':registration['registration_sha'],
        'selection_sha':select['selection_sha'],'rules_screened':len(rules),'frozen_count':len(shortlist),
        'frozen_rules':shortlist,'coverage':coverage,'frozen_checks':results,
        'all_three_2025_2026':[key for key,r in shortlist.items() if all(_success(results[s][key],r) for s in HOLDOUT[:2])],
        'all_three_2025_2026_morning':[key for key,r in shortlist.items() if all(_success(results[s][key],r) for s in HOLDOUT)],
        'historical_2025_2026_pooled':{k:audit._combine_days(p) for k,p in paired.items()},
        'same_day_odds_used':False,'dated_card_invariance':True,'matching_original_morning_card':True,
        'morning_vectors_sha':common.file_sha(table),'paired_days_sha':common.file_sha(evidence),
        'limitations':['Archived card times are reconstructed. Saved morning data have been used in prior study rounds.',
                       'The pre-existing pace model is unchanged numerically on dirt in v10.']},'report_sha'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(run(parser.parse_args().output))
