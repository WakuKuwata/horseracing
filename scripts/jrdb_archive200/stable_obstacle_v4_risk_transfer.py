"""Evaluate causal obstacle reliability and surface transfer against released v4."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_connections as reference

champion, ref, v1, v3 = reference.champion, reference.ref, reference.v1, reference.v3
study, old, common, ROOT = reference.study, reference.old, reference.common, reference.ROOT
KEYS, HEADS, METRICS, LAG = reference.KEYS, reference.HEADS, reference.METRICS, reference.LAG
FIT = (2018, 2019, 2020, 2021, 2022)
CHECK = (2024, 2025, 2026)
FAMILIES = (
    'course_risk', 'race_risk_residual', 'layoff_after_stops', 'finish_tail',
    'route_tail', 'flat_tail', 'flat_surface_disagreement', 'flat_jump_transfer',
    'probability_shape', 'class_weight_shape', 'completion_conditional', 'combined',
)
GATES = ('all', 'novice_fields', 'experienced_fields')
PENALTIES = (.025, .12, .45)
SHARES = (.15, .35, .65)


def _ledger(history, horses):
    history = history.sort_values(['race_date', 'race_id', 'horse_number'], kind='stable')
    success = history.result_status.eq('finished').to_numpy(bool)
    order = history.finish_order.to_numpy(float)
    sizes = v1.ranking.race.sizes_from_ids(history.race_id.to_numpy())
    starts = np.r_[0, sizes.cumsum()[:-1]]
    n = np.repeat(sizes, sizes)
    finished = np.repeat(np.add.reduceat(success, starts), sizes)
    quality = np.where(success, 1 - (order - 1) / np.maximum(finished - 1, 1), 0.)
    residual = (1. - success) - np.clip((n - 1 - finished + success) / np.maximum(n - 1, 1), 0., 1.)
    field_failure = (n - finished) / n
    common.require(np.isfinite(quality).all() and (n >= 2).all(), 'OBSTACLE_RISK_LEDGER')
    take = history.horse_id.isin(horses)
    return history.loc[take].assign(quality=np.clip(quality[take], 0., 1.),
                                    failed=(~success[take]).astype(float),
                                    field_failure=field_failure[take], dropout_residual=residual[take]).reset_index(drop=True)


def _form(ledger, targets):
    history = ledger.groupby('horse_id', sort=False).indices
    days, target_days = map(study._stamps, (ledger.race_date, targets.race_date))
    jump = ledger.track_code.eq(3).to_numpy(bool)
    turf = ledger.track_code.eq(1).to_numpy(bool)
    route = ledger.distance.to_numpy(float)
    course = ledger.venue_code.astype(int).to_numpy()
    quality, failed, peers, residual = ledger[['quality','failed','field_failure','dropout_residual']].to_numpy(float).T
    output = np.zeros((len(targets), 32))

    def smooth(indices, data, prior=0.):
        return float(np.sum(data[indices] - prior)) / (len(indices) + 2.5)

    def tail(indices):
        complete = indices[failed[indices] == 0.]
        if not len(complete):
            return (0., 0., 0., 0.)
        q = quality[complete]
        shrink = len(q) / (len(q) + 2.5)
        return tuple(shrink * x for x in (q.mean() - .5, q.std(), q.max() - .65, q.min() - .30))

    for i, (row, day) in enumerate(zip(targets.itertuples(index=False), target_days, strict=True)):
        idx = history.get(row.horse_id)
        if idx is None:
            continue
        before = idx[:np.searchsorted(days[idx], day - LAG, side='right')]
        if not len(before):
            continue
        obstacles = before[jump[before]][-14:]
        flat = before[~jump[before]][-14:]
        if len(obstacles):
            near = obstacles[np.abs(route[obstacles] - row.distance) <= 350][-8:]
            same = obstacles[course[obstacles] == row.venue][-8:]
            last = obstacles[-6:]
            cumulative = failed[last].cumsum()
            recent_fail = obstacles[failed[obstacles] > 0.]
            output[i, :8] = (
                smooth(last, failed, .09), smooth(near, failed, .09), smooth(same, failed, .09),
                smooth(last, residual), smooth(near, residual), smooth(last, peers, .09),
                min(1., cumulative[-1] / 3),
                float(np.exp(-(day - days[recent_fail[-1]]) / 100)) if len(recent_fail) else 0.,
            )
            output[i, 8:12] = tail(last)
            output[i, 12:16] = tail(near)
            output[i, 16:20] = (tail(same)[0], np.log1p(len(same)), np.log1p(len(near)),
                                float(np.log1p(day - days[obstacles[-1]]) / 6.))
        if len(flat):
            f_turf, f_dirt = (flat[turf[flat]][-6:], flat[~turf[flat]][-6:])
            output[i, 20:24] = tail(flat[-6:])
            output[i, 24:28] = np.asarray(tail(f_turf)) - tail(f_dirt)
            output[i, 28:32] = (tail(flat[-3:])[0] - tail(flat[:-3])[0],
                                smooth(flat[-8:], failed, .02), float(np.log1p(day - days[flat[-1]]) / 6.),
                                np.log1p(len(flat)))
    return output


def _design(panel, form):
    row, p = panel.rows, panel.p
    sizes, starts, races = panel.sizes, panel.starts, panel.races
    starts_prior = row.jump_starts.fillna(0).to_numpy(float)
    novice = 1 / (1 + starts_prior[:, None])
    mean = lambda x: (np.add.reduceat(x, starts) / sizes)[races]
    novice_fields = mean((starts_prior <= 1).astype(float))
    strength = np.log(np.maximum(sizes[races] * p[:, 0], 1e-8)).clip(-3., 3.)
    place_shape = p[:, 2] - p[:, 1]
    second_shape = p[:, 1] - p[:, 0]
    pressure = mean(form[:, 0])
    distance = ((row.distance.to_numpy(float) - 3000) / 700).clip(-1.5, 1.5)
    opened = row.open_race.fillna(.5).to_numpy(float)
    weight = row.relative_weight.fillna(0.).to_numpy(float) / 3.
    age = row.relative_age.fillna(0.).to_numpy(float) / 3.
    families = {
        'course_risk': np.column_stack((form[:, :3], form[:, 1] * distance, form[:, 2] * novice_fields)),
        'race_risk_residual': np.column_stack((form[:, 3:6], form[:, 3] * pressure, form[:, 3] * strength)),
        'layoff_after_stops': np.column_stack((form[:, 6:8], form[:, 19], form[:, 7] * form[:, 19],
                                              form[:, 0] * form[:, 19], form[:, 7] * strength)),
        'finish_tail': np.column_stack((form[:, 8:12], form[:, 9] * strength, form[:, 11] * place_shape)),
        'route_tail': np.column_stack((form[:, 12:19], form[:, 12] - form[:, 8], form[:, 13] - form[:, 9])),
        'flat_tail': np.column_stack((novice * form[:, 20:24], novice * form[:, 28:32])),
        'flat_surface_disagreement': np.column_stack((novice * form[:, 24:28], form[:, 24] * novice_fields)),
        'flat_jump_transfer': np.column_stack((novice * (form[:, 20:24] - form[:, 8:12]),
                                              form[:, 20] * novice_fields, form[:, 28] * form[:, 19])),
        'probability_shape': np.column_stack((strength, place_shape, second_shape, strength**2,
                                              strength * novice_fields, place_shape * pressure,
                                              second_shape * form[:, 0], place_shape * form[:, 9])),
        'class_weight_shape': np.column_stack((weight * opened, age * opened, form[:, 9] * opened,
                                              form[:, 20] * (1 - opened) * novice[:, 0],
                                              weight * strength, age * strength)),
        'completion_conditional': np.column_stack((form[:, :3], form[:, 3], form[:, 8:12],
                                                   form[:, 0] * form[:, 8], form[:, 2] * form[:, 16],
                                                   form[:, 0] * second_shape, form[:, 0] * place_shape)),
    }
    families['combined'] = np.column_stack([families[k] for k in FAMILIES[:-1]])
    masks = {'all': np.ones(len(p), bool), 'novice_fields': novice_fields >= .35, 'experienced_fields': novice_fields < .35}
    return {k: ref.adjustment._scale(v, panel) for k, v in families.items()}, masks


def _periods(pins):
    anchor, evaluation, published, base, dataset, evidence, coefficients = reference._release(pins)
    c7, idm, clock_coeff, clocks, form_coeff = coefficients
    history_path = v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    history = pd.read_parquet(history_path, columns=study.HISTORY_COLUMNS)
    pins[str(history_path)] = common.file_sha(history_path)
    files = ref.ROOT / champion.STUDY
    historical, _ = old.shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = old.shared.attach(old.shared.attach(rows, historical), old._comparison_cards(dataset, pins))
    head_columns = [f'{champion.RULE[:12]}_{h}' for h in HEADS]
    score_file = reference._parquet(files / 'recent_pooled-predictions.parquet', published['prediction_files']['recent_pooled'], pins)
    overlay = score_file[KEYS + ['v3_fallback'] + head_columns]
    morning_path = champion.release_path(ROOT).with_name('morning-predictions.parquet')
    saved = reference._parquet(morning_path, anchor['files'][morning_path.name], pins)
    morning_manifest = dataset['original_morning_manifest']
    signed = old.replay._hashed(Path(morning_manifest['path']), morning_manifest['sha256'], pins)
    morning_manifest = study.adoption.publisher.rank._manifest(signed, 'jrdb-morning-dataset-v1')
    settled, supplement = old.replay._outcomes(dataset, pins)
    common.require(supplement['manifest_sha'] == published['settlement_sha'], 'OBSTACLE_RISK_SETTLEMENT')
    morning = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, 'morning-features.parquet'))
    morning = morning.sort_values(['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
    morning = morning.merge(settled, on=KEYS, validate='one_to_one', sort=False)
    common.require(morning.training_eligible.all(), 'OBSTACLE_RISK_MORNING_OUTCOMES')
    dates = sorted(saved.race_date.unique())
    raw = study.adoption._morning_raw(morning_manifest, dates)
    day_history, formal_sources = {}, {}
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(morning_manifest['days'][stamp]['cutoff'])
        members = v1.inputs._recent_members(ROOT, day - timedelta(days=LAG), cutoff)
        formal_sources[stamp] = [v1.inputs.morning.reference(m) for m in members]
        original = evaluation['saved_morning_cutoffs'][stamp]
        common.require(cutoff.isoformat() == original['cutoff'] and formal_sources[stamp] == original['recent_formal_sed']
                       and datetime.fromisoformat(dataset['archive_ready_at']) <= cutoff, 'OBSTACLE_RISK_CUTOFF')
        card = study.adoption.publisher.morning.build_features(day, raw[stamp], cutoff)
        card = card.loc[card.track_code.eq(3) & card.entry_status.eq('started')].sort_values(
            ['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
        expect = saved.loc[saved.race_date.eq(stamp)].reset_index(drop=True)
        pd.testing.assert_frame_equal(card[KEYS], expect[KEYS], check_exact=True)
        values, proof = champion.predict(ROOT, anchor, card, day, cutoff)
        common.require(not proof['fallback_races'], 'OBSTACLE_RISK_MORNING_FALLBACK')
        np.testing.assert_array_equal(values, expect[[f'candidate_{h}' for h in HEADS]].to_numpy())
        day_history[stamp] = [v1.inputs._history_frame(v1.inputs.sed_history(member))[study.HISTORY_COLUMNS]
                              for member in members]
    pd.testing.assert_frame_equal(morning[KEYS], saved[KEYS], check_exact=True)
    saved_values = saved[[f'candidate_{h}' for h in HEADS]].to_numpy()
    saved_panel = ref._panel(morning, saved_values)
    np.testing.assert_allclose(list(study._outcome(morning, saved_values).values()),
                               [evaluation['holdouts']['morning']['metrics']['candidate'][m] for m in METRICS],
                               atol=1e-12, rtol=0)
    print('Real original capture: V4 exact on 6 races / 65 runners', flush=True)

    learn = rows.loc[rows.race_date.str[:4].isin([str(y) for y in (*FIT, 2023)])]
    archived_clocks = champion.clock.project(learn, clocks)
    ratings = study._opponent_strength(history, pd.Index(learn.horse_id.unique()))
    periods = {}
    for year in (*FIT, 2023):
        frame, p, _ = ref._historical(rows, base, evidence, year)
        take = learn.race_date.str.startswith(str(year))
        pd.testing.assert_frame_equal(frame[KEYS], learn.loc[take, KEYS].reset_index(drop=True), check_exact=True)
        fold = old.Fold(frame, p, archived_clocks[take], np.zeros((len(frame), 8)))
        incumbent = study._clock_baseline(fold, (c7, idm), clock_coeff)
        design = study._form(ratings, frame, clocks)
        before = ref._panel(frame, incumbent.probabilities)
        residual = before._balanced(study._design(before, design)[champion.RECIPE['family']] @ form_coeff)
        usable = incumbent.rows.v3_fallback.eq('').to_numpy(bool) & np.isfinite(
            frame[[*v3.KYI, 'idm', 'distance', 'venue', 'jump_starts']].to_numpy(float, na_value=np.nan)
        ).all(axis=1)
        usable = (np.add.reduceat(usable, before.starts) == before.sizes)[before.races]
        p = np.where(usable[:, None], before.p + champion.RECIPE['share'] * (residual - before.p), before.p)
        periods[str(year)] = ref._panel(frame, p), usable
    for name in (*map(str, CHECK), 'recent_pooled'):
        selection = rows.race_date.str[:4].isin(list(map(str, CHECK))) if name == 'recent_pooled' else rows.race_date.str.startswith(name)
        frame = rows.loc[selection].reset_index(drop=True)
        picked = overlay if name == 'recent_pooled' else overlay.loc[overlay.race_date.str.startswith(name)]
        expected = evaluation['holdouts'][name]
        periods[name] = reference._archived_panel(frame, picked, head_columns, expected,
                                                  expected['metrics']['candidate'], 'v3_fallback')
    periods['morning'] = saved_panel, np.ones(len(morning), bool)
    ledger = _ledger(history, pd.Index(rows.horse_id.unique()))
    prepared = {}
    for period, (panel, guard) in periods.items():
        if period != 'morning':
            form = _form(ledger, panel.rows)
        else:
            parts = []
            for stamp, group in morning.groupby('race_date', sort=True):
                available = pd.concat([history, *day_history[stamp]], ignore_index=True)
                local_ledger = _ledger(available, pd.Index(group.horse_id.unique()))
                parts.append(_form(local_ledger, group))
            form = np.concatenate(parts)
        prepared[period] = panel, guard, form
    return anchor, evaluation, prepared, formal_sources


def _predictions(panel, usable, design, fit, rules):
    features, masks = design
    cached = {}
    for rule in rules:
        key = rule['family'], rule['penalty']
        if key not in cached:
            cached[key] = panel._balanced(features[key[0]] @ fit[key])
        gate = usable & masks[rule['gate']]
        out = np.where(gate[:, None], panel.p + rule['share'] * (cached[key] - panel.p), panel.p)
        panel.check(out)
        yield common.digest(rule), out, gate


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__)),
            str(Path(reference.__file__)): common.file_sha(Path(reference.__file__))}
    anchor, evaluation, periods, formal_sources = _periods(pins)
    rules = [{'family': family, 'gate': gate, 'penalty': p, 'share': mix}
             for family, gate, p, mix in product(FAMILIES, GATES, PENALTIES, SHARES)]
    reg = common.seal({
        'v4_release_sha': anchor['release_sha'], 'v4_evaluation_sha': evaluation['evaluation_sha'],
        'source_pins': pins, 'same_day_odds_used': False, 'history_lag_days': LAG, 'fit_years': list(FIT),
        'selection_year': 2023, 'test_years': list(CHECK), 'rules': rules, 'morning_formal_sources': formal_sources,
    }, 'registration_sha')
    store.write_json('registration.json', reg)
    fits = [periods[str(y)] for y in FIT]
    train = ref._panel(pd.concat([panel.rows for panel, _, _ in fits], ignore_index=True),
                       np.concatenate([panel.p for panel, _, _ in fits]))
    usable = np.concatenate([g for _, g, _ in fits])
    form = np.concatenate([x for _, _, x in fits])
    x, _ = _design(train, form)
    weight = usable * (1 + .5 * train.p[:, 2]) / train.sizes[train.races]
    fit = {(fam, p): ref.adjustment._fit(train, x[fam], weight, p) for fam, p in product(FAMILIES, PENALTIES)}

    dev, dev_gate, dev_data = periods['2023']
    dev_baseline = study._outcome(dev.rows, dev.p)
    dev_results = {key: study._outcome(dev.rows, p)
                   for key, p, _ in _predictions(dev, dev_gate, _design(dev, dev_data), fit, rules)}

    def order(rule):
        key = common.digest(rule)
        relative = [dev_results[key][m] / dev_baseline[m] - 1 for m in METRICS]
        return max(relative), sum(relative), key

    chosen = sorted([min((r for r in rules if r['family'] == family), key=order) for family in FAMILIES], key=order)
    sel = common.seal({'registration_sha': reg['registration_sha'], 'rules': chosen, 'best': common.digest(chosen[0]),
                       'baseline': dev_baseline, 'development': dev_results}, 'selection_sha')
    store.write_json('selection.json', sel)
    reports, files = {}, {}
    by_key = {common.digest(r): r for r in chosen}
    for period in (*map(str, CHECK), 'recent_pooled', 'morning'):
        panel, eligible, derived = periods[period]
        reports[period] = {}
        arrays = {f'v4_{h}': panel.p[:, i] for i, h in enumerate(HEADS)}
        for key, p, gate in _predictions(panel, eligible, _design(panel, derived), fit, chosen):
            score = reference._new_score(panel, by_key[key], p, panel.rows)
            score['races_adjusted'] = int(gate[panel.starts].sum())
            reports[period][key] = score
            arrays.update({f'{key[:12]}_{h}': p[:, i] for i, h in enumerate(HEADS)})
        if period in ('recent_pooled', 'morning'):
            base_frame = panel.rows[KEYS + ['win', 'top2', 'top3', 'place', 'place_training_eligible']]
            path = store.write_parquet(f'{period}-predictions.parquet', base_frame.assign(**arrays))
            files[period] = common.file_sha(path)
    passing = [k for k in by_key if all(max(board[k]['delta'].values()) < 0 for board in reports.values())]
    matched = [k for k in by_key if all(max(reports[period][k]['delta'].values()) < 0 for period in ('recent_pooled', 'morning'))]
    proof = common.seal({
        'v4_release_sha': anchor['release_sha'], 'registration_sha': reg['registration_sha'],
        'selection_sha': sel['selection_sha'], 'best_2023': sel['best'], 'candidates_tested': len(rules),
        'candidates_frozen': len(chosen), 'reports': reports, 'prediction_files': files,
        'all_years_and_morning': passing, 'recent_pooled_and_morning': matched,
        'morning_v4_bit_exact': True, 'recent_archive_v4_metric_parity': True, 'same_day_odds_used': False,
        'limitations': [
            'Historical pre-race cards are reconstructed. The captured mornings use recorded JRDB cutoffs.',
            'Prior studies have used these same recent and captured fields. No fresh-live inference claim.',
            'Earlier 2015–17 v4 analog is not used for challenger holdout after fitting 2018–22.',
        ],
    }, 'report_sha')
    print(store.write_json('report.json', proof), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
