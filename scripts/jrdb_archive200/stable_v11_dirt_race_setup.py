"""Test race setup and handicap changes against the released dirt v11 probabilities."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_dirt_opponent_release as live
from . import stable_v9_dirt_kyi_followup as intervals
from . import stable_v9_turf_clock_conditions as class_codes

ref, p, common, ROOT, publisher = live.research, live.p, live.common, live.ROOT, live.publisher
KEYS, HEADS, METRICS, CHECK = live.KEYS, live.HEADS, live.METRICS, ref.HOLDOUT
LAG, serving = ref.LAG, live.serving
RAW_CARD = ('joken_code', 'grade_code', 'jockey_id', 'trainer_id', 'cyb_workout_index')
EXTRA = (*RAW_CARD, 'form_last_distance_gap', 'form_last_same_surface', 'previous_days_ago', 'form_surface_starts')
CARD = tuple(dict.fromkeys([*ref.CARD, *EXTRA]))
PREVIOUS = ('old_grade', 'old_weight', 'old_jockey', 'old_trainer', 'old_distance', 'old_course', 'old_surface')
FAMILIES = ('handicap_movement', 'class_movement', 'joint_handicap_class', 'new_conditions', 'surface_transition',
            'rider_stable_transition', 'position_and_field', 'position_and_draw', 'workout_recovery', 'combined')
SCOPES = ('all_dirt', 'short', 'middle', 'long', 'competitive_classes', 'changed_conditions', 'history_complete')
PENALTIES, MIX = (.025, .1, .35), (.15, .35, .65)


def _setup():
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    model = live.release_path(ROOT)
    release = ref._input(model, 'release_sha', pins)
    active = ref._input(serving.dirt_opponent_activation_path(ROOT), 'active_sha', pins)
    receipt = ref._input(serving.artifact_root(ROOT) / 'deployment/dirt-opponent-20261202-v1/receipt.json', 'receipt_sha', pins)
    now = datetime.now(UTC)
    effective = date.fromisoformat(receipt['effective_date'])
    common.require(active == receipt['flat'] == serving.release_for(ROOT, effective, now=now)
                   and active['release_sha'] == release['release_sha'], 'V11_DIRT_SETUP_NOT_ACTIVE')
    fitted, state, ledger_path, history = live.verify_release(ROOT, release)
    stage = p.ROOT / live.STUDY
    evidence = ref._input(stage / 'report.json', 'report_sha', pins)
    registered = ref._input(stage / 'registration.json', 'registration_sha', pins)
    proof = ref._input(ref.old.PARITY / 'historical-report.json', 'report_sha', pins)
    parent = serving.dirt_pace_activation(ROOT, now=now)
    parent_proof = ref._input(ref.old.PARITY / 'report.json', 'report_sha', pins)
    common.require(evidence['report_sha'] == live.RESEARCH_SHA and registered['registration_sha'] == evidence['registration_sha']
                   and registered['active']['release_sha'] == release['parent_release_sha']
                   and parent['release_sha'] == proof['release_sha'] == parent_proof['release_sha']
                   and evidence['same_day_odds_used'] is False, 'V11_DIRT_SETUP_PARENT_EVIDENCE')
    previous_vectors = a_table(ref.old.PARITY / 'morning-vectors.parquet', parent_proof['morning_vectors_parquet_sha'], pins)
    saved = a_table(model.with_name('morning-predictions.parquet'), release['files']['morning-predictions.parquet'], pins)
    raw_history = ref._verify(ref.old.ARCHIVE.with_name('form.parquet'), history['files']['form.parquet'], pins)
    archive = p.forecast.dirt.t.HISTORY
    first = p.forecast.c.REPLAY.with_name('morning-features.parquet')
    replay = ref._input(p.forecast.c.REPLAY, 'morning_sha', pins)
    control = ref._input(p.INPUT / 'report.json', 'report_sha', pins)
    for split in p.SPLITS:
        target = p.roi._pinned(p.INPUT, control, f'{split}/forecasts.parquet')
        pins[str(target)] = common.file_sha(target)
    raw_manifest = p.forecast.c.MORNING
    ref._verify(raw_manifest, replay['morning_manifest'], pins)
    cards = {split: a_table(file, expected, pins, columns=[*KEYS, *CARD])
             for split, file, expected in (
                 ('history', archive, proof['research_feature_parquet_sha']),
                 ('morning', first, replay['files'][first.name]['sha256']))}
    raw = pd.read_parquet(raw_history, columns=[*KEYS, *ref.RAW, 'jockey_id', 'trainer_id'])
    prior_cards = cards['history'][[*KEYS, 'joken_code', 'grade_code', 'carried_weight']]
    raw = raw.merge(prior_cards, on=KEYS, how='left', validate='one_to_one')
    ledger = a_table(ledger_path, release['files'][ledger_path.name], pins)
    return active, receipt, fitted, state, ledger, evidence, registered, proof, previous_vectors, saved, cards, raw, raw_manifest, pins


def a_table(path, sha, pins, **kwargs):
    return pd.read_parquet(ref._verify(path, sha, pins), **kwargs)


def _metadata(rows):
    return rows.assign(old_grade=class_codes._grade(rows), old_weight=rows.carried_weight,
                       old_jockey=rows.jockey_id, old_trainer=rows.trainer_id, old_distance=rows.distance,
                       old_course=rows.race_id.str[4:6], old_surface=rows.track_code)[['race_date', 'horse_id', *PREVIOUS]]


def _sed_cards(member, official):
    layout = publisher.LAYOUT
    by_name = {field.name: field for field in layout.fields}
    records, rejects, _ = publisher.split_records(member.raw, layout.data_length)
    common.require(not rejects, 'V11_DIRT_INVALID_PAST_SED')
    day = member.day
    extras = []
    for line, _, raw in records:
        race = publisher.race_id_from_key(raw[:8].decode('ascii'), file_year=day.year)
        if race is None:
            continue
        horse = publisher.horse_id_from_blood_no(raw[10:18].decode('ascii'), race_year=day.year)
        common.require(raw[18:26] == day.strftime('%Y%m%d').encode(), 'V11_DIRT_PAST_SED_DATE')
        extra = tuple(publisher.decode_field(raw, by_name[n], line) for n in ('joken_code', 'jockey_weight', 'grade_code'))
        people = tuple(ref.old.native_person_id(role, publisher.decode_field(raw, by_name[f'{role}_code'], line))
                       for role in ('jockey', 'trainer'))
        extras.append((day.isoformat(), race, horse, int(raw[8:10]), *extra, *people))
    notes = pd.DataFrame(extras, columns=[*KEYS, 'joken_code', 'carried_weight', 'grade_code', 'jockey_id', 'trainer_id'])
    notes['joken_code'] = notes.joken_code.astype('string')
    notes['carried_weight'] = pd.to_numeric(notes.carried_weight).astype(float)
    return _metadata(official.merge(notes, on=KEYS, validate='one_to_one', how='left'))


def _prior(cards, metadata):
    past = metadata.assign(horse_id=metadata.horse_id.astype(object),
                           past=pd.to_datetime(metadata.race_date).astype('datetime64[us]')).drop(columns='race_date')
    common.require(not past.duplicated(['horse_id', 'past']).any(), 'V11_DIRT_AMBIGUOUS_OLD_DAY')
    target = cards[['horse_id']].assign(horse_id=cards.horse_id.astype(object),
                                       today=pd.to_datetime(cards.race_date).astype('datetime64[us]'), i=np.arange(len(cards)))
    target['max_day'] = target.today - pd.Timedelta(days=LAG)
    previous = pd.merge_asof(target.sort_values('max_day'), past.sort_values('past'),
                            by='horse_id', left_on='max_day', right_on='past', direction='backward').sort_values('i')
    previous['gap'] = (previous.today - previous.past).dt.days
    common.require(previous.gap.dropna().ge(LAG).all(), 'V11_DIRT_TRANSITION_FUTURE_RESULT')
    return previous.reset_index(drop=True)


def _morning(dates, manifest_path, actual, raw, state, ledger, registered):
    manifest = publisher.rank._manifest(manifest_path, 'jrdb-morning-dataset-v1')
    members = ref._morning_raw(manifest, dates)
    names = pd.Index(state.horse_id)
    matrices = state[list(ref.PROFILE)].to_numpy(float).T
    last = state.updated_day.to_numpy(int)
    histories, metadata, source = {}, {}, {}
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(manifest['days'][stamp]['cutoff'])
        prior = publisher._recent(day-timedelta(days=LAG), cutoff)
        receipts = [publisher.morning.reference(x) for x in prior]
        common.require(receipts == registered['morning_sources'][stamp]['formal_sed'], 'V11_DIRT_SED_EDITION')
        current = publisher.morning.build_features(day, members[stamp], cutoff)
        wanted = actual.loc[actual.race_date.eq(stamp)]
        known = wanted[KEYS].merge(current[[*KEYS, *RAW_CARD]], on=KEYS, validate='one_to_one', how='left')
        pd.testing.assert_frame_equal(known[list(RAW_CARD)].reset_index(drop=True),
                                      wanted[list(RAW_CARD)].reset_index(drop=True), check_dtype=False, check_exact=True)
        frames, notes = [], []
        for member in prior:
            past = publisher._result_fields(member)[0]
            frames.append(past[[*KEYS, *ref.RAW]])
            notes.append(_sed_cards(member, past[[*KEYS, 'distance', 'track_code']]))
        if frames:
            extra = pd.concat(frames, ignore_index=True)
            index = names.append(pd.Index(extra.horse_id.unique()).difference(names, sort=False))
            ratings = np.zeros((len(ref.PROFILE), len(index)))
            ratings[:, :len(names)] = matrices
            updated = np.zeros(len(index), dtype=int)
            updated[:len(names)] = last
            more = ref._ledger(extra, pd.Index(wanted.horse_id), index, ratings, updated)
            histories[stamp] = pd.concat([ledger[ledger.horse_id.isin(wanted.horse_id)], more], ignore_index=True)
        else:
            histories[stamp] = ledger[ledger.horse_id.isin(wanted.horse_id)]
        metadata[stamp] = pd.concat([raw.loc[raw.horse_id.isin(wanted.horse_id)],
                                     *(x[x.horse_id.isin(wanted.horse_id)] for x in notes)], ignore_index=True)
        source[stamp] = {'cutoff': cutoff.isoformat(), 'formal_sed': receipts, 'exact_native_cards': len(wanted)}
    return histories, metadata, source


def _columns(fields, names):
    return fields[list(names)].to_numpy(float, na_value=np.nan)


def _design(panel, cards, previous, ratings):
    profile, residual, local, count, support, _ = ratings
    older = _columns(previous, ('old_grade', 'old_weight', 'old_distance', 'old_surface', 'gap'))
    last_class, last_weight, last_distance, last_surface, gap = older.T
    grade = class_codes._grade(cards).to_numpy(float, na_value=np.nan)
    weight, distance, age, frame, early, kick, workout = _columns(cards, (
        'carried_weight', 'distance', 'age', 'frame', 'form_early_pos_frac_mean3',
        'form_last3f_frac_last', 'cyb_workout_index')).T
    change_class = np.clip(grade-last_class, -3., 3.)
    change_weight = np.clip(weight-last_weight, -5., 5.)
    change_trip = np.clip((distance-last_distance)/400., -3., 3.)
    layoff = np.log1p(np.minimum(np.nan_to_num(gap, nan=60.), 420.))/5.
    same_course = cards.race_id.str[4:6].eq(previous.old_course).fillna(False).to_numpy(bool)
    switch = last_surface == 1
    rider, stable = (cards[k].ne(previous[n]).fillna(False).to_numpy(bool) & cards[k].notna().to_numpy(bool)
                     & previous[n].notna().to_numpy(bool) for k, n in [('jockey_id', 'old_jockey'), ('trainer_id', 'old_trainer')])
    strength, timing = profile[:, 3], profile[:, 4]
    speed_change = profile[:, 2] - strength
    few = 1 / np.sqrt(1. + count)
    load = (weight-55.) / 3.
    leading = early <= .25
    early_n = np.add.reduceat(np.isfinite(early), panel.starts)
    lead_fraction = np.add.reduceat(leading, panel.starts) / np.maximum(early_n, 1)
    pressure = np.where(early_n >= 3, lead_fraction-.25, 0.)[panel.races]
    panel_p = np.log(np.maximum(panel.p[:, 0], 1e-8))
    prepared = np.where(np.isfinite(workout), (workout-55.)/10., 0.)
    weight_terms = (change_weight, change_weight*strength, change_weight*timing, load*speed_change, change_weight*(age<=3))
    class_terms = (change_class, change_class*strength, np.maximum(change_class,0.)*timing,
                   np.minimum(change_class,0.)*local[:, 2], change_class*residual[:, 2])
    condition_terms = (change_trip*strength, change_trip*local[:,0], same_course*local[:,0],
                       np.log1p(support)*speed_change, same_course*change_weight)
    transfer_terms = (switch*profile[:,5], switch*profile[:,6], switch*profile[:,6]*few, switch*load, switch*speed_change)
    connection_terms = (rider, stable, rider*local[:, 0], stable*timing, rider*change_class, stable*layoff)
    pack_terms = (early*pressure, kick*pressure, timing*pressure, strength*early*pressure, residual[:,0]*pressure)
    draw_terms = (early*frame, frame*pressure*leading, strength*frame*pressure, timing*frame*kick, frame*change_trip)
    rest_terms = (layoff*prepared, layoff*prepared*strength, layoff*speed_change, strength*prepared,
                  layoff*local[:,1], prepared*panel_p)
    design = (weight_terms, class_terms, weight_terms+class_terms, condition_terms, transfer_terms, connection_terms,
              pack_terms, draw_terms, rest_terms, weight_terms+class_terms+condition_terms+transfer_terms+connection_terms+pack_terms+draw_terms+rest_terms)
    features = {n: ref.old.transfer._standardize(pd.DataFrame(np.column_stack(x)), panel) for n, x in zip(FAMILIES, design, strict=True)}
    d = distance[panel.starts]
    changed = (np.abs(change_trip)>=.5) | switch | (np.abs(change_weight)>=1.5) | (np.abs(change_class)>=1)
    complete = np.isfinite(last_class) & np.isfinite(last_weight)
    gates = dict(zip(SCOPES, (np.ones(len(d), bool), d<=1400, (d>1400)&(d<=1800), d>1800, grade[panel.starts]>=2,
                              np.add.reduceat(changed,panel.starts)>=.40*panel.sizes,
                              np.add.reduceat(complete,panel.starts)>=.60*panel.sizes), strict=True))
    return features, gates


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    active, receipt, fitted, state, ledger, evidence, registered, proof, vectors, saved, cards, raw, manifest, pins = _setup()
    now = datetime.now(UTC)
    draw_parent = serving.dirt_draw_activation(ROOT, now=now)
    turf_parent = serving.turf_identity_activation(ROOT, now=now)
    pace_parent = serving.dirt_pace_activation(ROOT, now=now)
    coeffs = ref.draw.load(ROOT, draw_parent, turf_parent), ref.pace.load(ROOT, pace_parent, draw_parent)
    historical = _metadata(raw)
    del raw
    panels, designs, gates, coverage = {}, {}, {}, {}
    book = ref.old.previous.previous
    for (surface, split), original in p._prepared():
        if surface!='dirt':
            continue
        morning = split=='morning'
        fields = cards['morning' if morning else 'history']
        parent, current, _ = ref.old._replay(original, fields, coeffs, split, vectors, proof)
        if morning:
            dates=sorted(current.race_date.unique())
            histories, metadata, receipts = _morning(dates, manifest, current, historical, state, ledger, registered)
            groups = [(day, group) for day, group in current.groupby('race_date', sort=True)]
            ratings = tuple(np.concatenate(xs) for xs in zip(*(ref._project(group, histories[day]) for day,group in groups),strict=True))
            earlier = pd.concat([_prior(group,metadata[day]) for day,group in groups],ignore_index=True)
        else:
            ratings = ref._project(current, ledger.loc[ledger.horse_id.isin(current.horse_id)])
            earlier = _prior(current,historical.loc[historical.horse_id.isin(current.horse_id)])
        comparison = ref._design(parent,current,ratings)[0][live.RECIPE['family']]
        v11 = parent.p + live.RECIPE['share']*(parent._balanced(comparison @ fitted)-parent.p)
        parent.check(v11)
        if morning:
            np.testing.assert_array_equal(current[KEYS].to_numpy(object),saved[KEYS].to_numpy(object))
            exact = saved[[f'candidate_{head}' for head in HEADS]].to_numpy(float)
            np.testing.assert_allclose(v11,exact,rtol=0,atol=1e-12)
            v11=exact
        if split in CHECK:
            old, new=book._events(parent,parent.p),book._events(parent,v11)
            want=evidence['frozen_checks'][split][live.RULE]['results']['all_dirt']
            common.require(all(abs(float((new[m][0]-old[m][0]).sum()/new[m][1].sum())-want[m]['delta'])<1e-12
                               for m in METRICS), 'V11_DIRT_ARCHIVE_BASELINE_LOSS_DRIFT')
        panel=p.Panel(parent.rows.assign(**dict(zip(HEADS,v11.T,strict=True))))
        panels[split]=panel
        designs[split],gates[split]=_design(panel,current,earlier,ratings)
        if morning:
            altered=current.assign(win_odds=99.,place_low=1.,place_high=7.,kijun_odds=600.,ref_win=88.,ref_place=12.,popularity=1)
            changed, masks=_design(panel,altered,earlier,ratings)
            for key in FAMILIES:
                np.testing.assert_array_equal(changed[key],designs[split][key])
            for key in SCOPES:
                np.testing.assert_array_equal(masks[key],gates[split][key])
        coverage[split]={'races':len(panel.starts),'runners':len(panel.p),
                         'races_per_scope':{k:int(v.sum()) for k,v in gates[split].items()}}
        print(split,coverage[split],flush=True)

    rules = {common.digest(r):r for r in ({'family':f,'penalty':pen,'share':mix,'scope':s}
             for f,pen,mix,s in product(FAMILIES,PENALTIES,MIX,SCOPES))}
    registration=common.seal({'active_release_sha':active['release_sha'],'receipt_sha':receipt['receipt_sha'],
        'fit':'2023','select':'2024','confirm':list(CHECK),'past_result_lag_days':LAG,'same_day_odds_used':False,
        'source_sha':pins,'morning_sources':receipts,'rules':rules},'registration_sha')
    store.write_json('registration.json',registration)
    fits={(f,k):ref.old.residual._fit(panels['2023'],designs['2023'][f],k) for f,k in product(FAMILIES,PENALTIES)}
    coefficients=store.write_json('coefficients.json',{f'{f}/{k}':v.tolist() for (f,k),v in fits.items()})
    evaluate=ref.old.previous.evaluate
    dev=panels['2024']
    scores=evaluate(dev,designs['2024'],gates['2024'],fits,rules)
    bases=book._summaries(book._events(dev,dev.p),gates['2024'])

    def ranking(key):
        scope=rules[key]['scope']
        relative=[scores[key]['results'][scope][m]['delta']/bases[scope][m] for m in METRICS]
        return max(relative),sum(relative),key

    shortlist={key:rules[key] for key in sorted({min((k for k,r in rules.items() if r[field]==value),key=ranking)
                                                for field, group in [('family',FAMILIES),('scope',SCOPES)] for value in group})}
    ranking_file=store.write_json('development.json',scores)
    selection=common.seal({'registration_sha':registration['registration_sha'],'best':min(rules,key=ranking),
                           'shortlist':shortlist,'scores_sha':common.file_sha(ranking_file),
                           'coefficients_sha':common.file_sha(coefficients)},'selection_sha')
    store.write_json('selection.json',selection)
    print(f'Frozen {len(shortlist)} of {len(rules)} before holdout scoring',flush=True)
    scored={split:evaluate(panels[split],designs[split],gates[split],fits,shortlist,detailed=True) for split in CHECK}
    paired,vectors={},[]
    for k,r in shortlist.items():
        paired[k]={}
        for split in CHECK:
            panel=panels[split]
            gate=gates[split][r['scope']]
            proposal=panel._balanced(designs[split][r['family']]@fits[r['family'],r['penalty']])
            values=np.where(gate[panel.races,None],panel.p+r['share']*(proposal-panel.p),panel.p)
            panel.check(values)
            paired[k][split]=ref.old._paired(panel,gate,values)
            if split=='morning':
                vectors.append(panel.rows[KEYS].assign(candidate=k,applied=gate[panel.races],**{
                    f'{tag}_{head}':arr[:,i] for tag,arr in [('v11',panel.p),('candidate',values)] for i,head in enumerate(HEADS)}))
    paired_path=store.write_json('candidate-paired-days.json',paired)
    vector_path=store.write_parquet('morning-vectors.parquet',pd.concat(vectors,ignore_index=True))
    return store.write_json('report.json',common.seal({'active_release_sha':active['release_sha'],
        'registration_sha':registration['registration_sha'],'selection_sha':selection['selection_sha'],
        'rules_screened':len(rules),'frozen_count':len(shortlist),'frozen_rules':shortlist,'coverage':coverage,
        'frozen_checks':scored,'historical_2025_2026_pooled':{k:intervals._combine_days(x) for k,x in paired.items()},
        'all_three_2025_2026_morning':[k for k,r in shortlist.items() if all(ref._success(scored[s][k],r) for s in CHECK)],
        'all_three_2025_2026':[k for k,r in shortlist.items() if all(ref._success(scored[s][k],r) for s in CHECK[:2])],
        'morning_vectors_sha':common.file_sha(vector_path),'paired_days_sha':common.file_sha(paired_path),
        'same_day_odds_used':False,'signed_v11_baseline':True,'matching_original_morning_card':True,
        'limits':['Same morning fields were used in earlier research.',
                  'Archived pre-race cards are reconstructed; their contemporary acquisition times are unproven.']},'report_sha'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(run(parser.parse_args().output))
