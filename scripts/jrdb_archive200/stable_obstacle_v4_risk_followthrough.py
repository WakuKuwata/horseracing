"""Check frozen obstacle risk recipes on an older era and missing recent JRDB results."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_risk_transfer as risk

reference = risk.reference
champion, ref, v1, v3 = risk.champion, risk.ref, risk.v1, risk.v3
study, old, common, ROOT = risk.study, risk.old, risk.common, risk.ROOT
KEYS, HEADS, METRICS, LAG = risk.KEYS, risk.HEADS, risk.METRICS, risk.LAG
PRIOR = ref.ROOT / 'stable-obstacle-v4-risk-transfer-20261202-v1'
RULE_IDS = (
    'f92496144a1794a36bfb7cd221eeebf3b6552d7060c4730eb1ce76138cc5f0cb',
    'f34de9ffcd1117a422643acae24a4c091013d32dcc8e362a9cee352297ac0097',
)
TRAIN = tuple(range(2010, 2015))
EVAL = (2015, 2016, 2017)
STRESS_LAGS = (7, 14, 28, 56)


def _signed_recipes(pins):
    registration = reference._read(PRIOR / 'registration.json', 'registration_sha', pins)
    selection = reference._read(PRIOR / 'selection.json', 'selection_sha', pins)
    report = reference._read(PRIOR / 'report.json', 'report_sha', pins)
    by_id = {common.digest(rule): rule for rule in selection['rules']}
    common.require(registration['registration_sha'] == selection['registration_sha'] == report['registration_sha']
                   and report['selection_sha'] == selection['selection_sha']
                   and set(RULE_IDS) == set(report['all_years_and_morning'])
                   and selection['best'] == RULE_IDS[0] and registration['selection_year'] == 2023
                   and registration['same_day_odds_used'] is False and report['same_day_odds_used'] is False
                   and registration['source_pins'][str(Path(risk.__file__))] == common.file_sha(Path(risk.__file__)),
                   'OBSTACLE_RISK_FOLLOWTHROUGH_RECIPE')
    return report, [by_id[k] for k in RULE_IDS]


def _fit(learn, rules):
    panel = ref._panel(pd.concat([p.rows for p, _, _ in learn], ignore_index=True),
                       np.concatenate([p.p for p, _, _ in learn]))
    guard = np.concatenate([ok for _, ok, _ in learn])
    form = np.concatenate([x for _, _, x in learn])
    x, _ = risk._design(panel, form)
    weight = guard * (1 + .5 * panel.p[:, 2]) / panel.sizes[panel.races]
    return {(rule['family'], rule['penalty']): ref.adjustment._fit(panel, x[rule['family']], weight, rule['penalty'])
            for rule in rules}


def _older_training(rows, history, clocks, base, evidence, pins):
    dates = rows.race_date.str[:4].astype(int).to_numpy()
    early = rows.loc[np.isin(dates, TRAIN)].reset_index(drop=True)
    clock_features = champion.clock.project(rows.loc[np.isin(dates, (2009, *TRAIN))], clocks)
    rating = study._opponent_strength(history, pd.Index(early.horse_id.unique()))
    features = study._form(rating, early, clocks)
    _, experience, _ = old.replay._recipe(pins)
    folds = {}
    cursor = 0
    for year in (2009, *TRAIN):
        frame, p, chronology = ref._historical(rows, base, evidence, year)
        common.require(chronology['train_last'] < chronology['calibration_last'] < chronology['eval_first']
                       and frame[KEYS].equals(rows.loc[dates == year, KEYS].reset_index(drop=True)),
                       'OBSTACLE_RISK_FOLLOWTHROUGH_TIME')
        take = clock_features[cursor:cursor+len(frame)]
        folds[year] = old.Fold(frame, p, take, np.zeros((len(frame), 8)))
        cursor += len(frame)
    common.require(cursor == len(clock_features), 'OBSTACLE_RISK_FOLLOWTHROUGH_CLOCK_ROWS')
    early_v2, early_v3, training = {}, {}, []
    for year in TRAIN:
        prior_folds = old._assemble([folds[y] for y in range(2009, year)])
        parents = old._fit_earlier_base(prior_folds, experience)
        v2 = old._rebased(folds[year], parents)
        if early_v2:
            clock_fit = study._fit_clock(old._assemble(list(early_v2.values())))
            pv3, failed = v3.apply(v2.rows, v2.probabilities, v2.clock, clock_fit)
        else:
            pv3, failed = v2.probabilities, {}
        early_v2[year] = v2
        frame = v2.rows.assign(v3_fallback=v2.rows.race_id.map(failed).fillna(''))
        p3 = v2._replace(rows=frame, probabilities=pv3)
        earlier = early.race_date.str[:4].astype(int).to_numpy()
        own_form = features[earlier == year]
        eligible = frame.v3_fallback.eq('').to_numpy(bool)
        panel = ref._panel(frame, pv3)
        if early_v3:
            key = (champion.RECIPE['family'], champion.RECIPE['weight'], champion.RECIPE['penalty'])
            train_v3 = old._assemble(list(early_v3.values()))
            coeff = study._fit(train_v3, features[earlier < year], [key])[key]
            design = study._design(panel, own_form)[key[0]]
            alternative = panel._balanced(design @ coeff)
            pv4 = np.where(eligible[:, None], pv3 + champion.RECIPE['share'] * (alternative - pv3), pv3)
            panel.check(pv4)
        else:
            pv4 = pv3
        early_v3[year] = p3
        training.append((ref._panel(frame, pv4), eligible))
    ledger = risk._ledger(history, pd.Index(early.horse_id.unique()))
    return [(p, ok, risk._form(ledger, p.rows)) for p, ok in training]


def _details(panel, ok, changes, fit, rules):
    arrays, scores = {}, {}
    for key, values, gate in risk._predictions(panel, ok, risk._design(panel, changes), fit, rules):
        trial = next(rule for rule in rules if common.digest(rule) == key)
        out = reference._new_score(panel, trial, values, panel.rows)
        out['races_adjusted'] = int(gate[panel.starts].sum())
        arrays.update({f'{key[:12]}_{h}': values[:, i] for i, h in enumerate(HEADS)})
        scores[key] = out
    return arrays, scores


def _older_evaluation(rows, history, published, evaluation, fit, rules, pins):
    earlier = rows.loc[rows.race_date.str[:4].astype(int).isin(EVAL)].reset_index(drop=True)
    store = ref.ROOT / champion.STUDY
    signed = reference._parquet(store / 'older_pooled-predictions.parquet',
                               published['prediction_files']['older_pooled'], pins)
    cols = [f'{champion.RULE[:12]}_{h}' for h in HEADS]
    archived = signed[KEYS + ['v3_fallback', *cols]]
    ledger = risk._ledger(history, pd.Index(earlier.horse_id.unique()))
    forecasts, reports = None, {}
    for name in (*map(str, EVAL), 'older_pooled'):
        frame = earlier if name == 'older_pooled' else earlier.loc[earlier.race_date.str.startswith(name)].reset_index(drop=True)
        anchor = archived if name == 'older_pooled' else archived.loc[archived.race_date.str.startswith(name)]
        expected = evaluation['holdouts'][name]
        panel, guard = reference._archived_panel(frame, anchor, cols, expected,
                                                 expected['metrics']['candidate'], 'v3_fallback')
        vectors, reports[name] = _details(panel, guard, risk._form(ledger, panel.rows), fit, rules)
        if name == 'older_pooled':
            forecasts = panel.rows[KEYS + ['win', 'top2', 'top3', 'place', 'place_training_eligible']].assign(
                v4_usable=guard, **{f'v4_{h}': panel.p[:, i] for i, h in enumerate(HEADS)}, **vectors,
            )
    return forecasts, reports


def _saved_stress(period, history, formal_sources, dataset, frozen, fit, rules):
    panel, guard, original = period
    pieces = {k: [] for k in ('archive_only', *STRESS_LAGS)}
    for stamp, block in panel.rows.groupby('race_date', sort=True):
        race_day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset['morning_form'][stamp]['cutoff'])
        day_members = v1.inputs._recent_members(ROOT, race_day - timedelta(days=LAG), cutoff)
        common.require([v1.inputs.morning.reference(m) for m in day_members] == formal_sources[stamp],
                       'OBSTACLE_RISK_FOLLOWTHROUGH_MORNING_RECEIPTS')
        signed_extra = [v1.inputs._history_frame(v1.inputs.sed_history(m))[study.HISTORY_COLUMNS] for m in day_members]
        horses = pd.Index(block.horse_id.unique())
        archived = risk._ledger(history, horses)
        received = risk._ledger(pd.concat([history, *signed_extra], ignore_index=True), horses)
        pieces['archive_only'].append(risk._form(archived, block))
        for lag in STRESS_LAGS:
            end = (race_day - timedelta(days=lag)).isoformat()
            pieces[lag].append(risk._form(received.loc[received.race_date.le(end)], block))
    np.testing.assert_array_equal(np.concatenate(pieces[LAG]), original)
    results = {str(mode): _details(panel, guard, np.concatenate(parts), fit, rules)[1]
               for mode, parts in pieces.items()}
    for key in RULE_IDS:
        np.testing.assert_allclose([results[str(LAG)][key]['delta'][m] for m in METRICS],
                                   [frozen['reports']['morning'][key]['delta'][m] for m in METRICS], rtol=0, atol=1e-12)
    return results


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(Path(output).resolve())
    modules = (__file__, risk.__file__, study.__file__, reference.__file__)
    pins = {str(Path(f)): common.file_sha(Path(f)) for f in modules}
    frozen, rules = _signed_recipes(pins)
    anchor, evaluation, published, base, dataset, evidence, coefficients = reference._release(pins)
    common.require(frozen['v4_release_sha'] == anchor['release_sha'], 'OBSTACLE_RISK_FOLLOWTHROUGH_BASE')
    history_path = v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    pins[str(history_path)] = common.file_sha(history_path)
    history = pd.read_parquet(history_path, columns=study.HISTORY_COLUMNS)
    historical, _ = old.shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = old.shared.attach(old.shared.attach(rows, historical), old._comparison_cards(dataset, pins))
    _, clocks_eval, periods, formal_sources = risk._periods(pins)
    common.require(evaluation == clocks_eval, 'OBSTACLE_RISK_FOLLOWTHROUGH_V4_CHANGED')
    registration = common.seal({
        'source_pins': pins, 'frozen_report_sha': frozen['report_sha'], 'frozen_rules': rules,
        'v4_release_sha': anchor['release_sha'], 'older_candidate_fit_years': list(TRAIN), 'older_test_years': list(EVAL),
        'morning_formal_sources': formal_sources, 'saved_stress_lags': list(STRESS_LAGS), 'same_day_odds_used': False,
        'notes': 'Recipe families and thresholds were taken from the signed 2023 selection. Earlier coefficients are fitted on 2010–14 using year-forward incumbent folds. Saved morning stresses alter only challenger history and keep released v4 fixed.',
    }, 'registration_sha')
    store.write_json('registration.json', registration)
    older_learn = _older_training(rows, history, coefficients[3], base, evidence, pins)
    archived, old_results = _older_evaluation(rows, history, published, evaluation, _fit(older_learn, rules), rules, pins)
    path = store.write_parquet('older-predictions.parquet', archived)
    print('Older signed v4 baseline reproduced, new coefficients trained in 2010–14', flush=True)
    fit = _fit([periods[str(y)] for y in risk.FIT], rules)
    stress = _saved_stress(periods['morning'], history, formal_sources, dataset, frozen, fit, rules)
    return store.write_json('report.json', common.seal({
        'registration_sha': registration['registration_sha'], 'v4_release_sha': anchor['release_sha'],
        'previous_research_sha': frozen['report_sha'], 'frozen_rule_ids': list(RULE_IDS),
        'archived_prediction_file_sha': common.file_sha(path), 'earlier_results': old_results,
        'saved_morning_history_stress': stress, 'same_day_odds_used': False,
        'older_only_all_three_each_year_and_pool': [k for k in RULE_IDS if all(max(r[k]['delta'].values()) < 0 for r in old_results.values())],
        'saved_stress_all_three_every_scenario': [k for k in RULE_IDS if all(max(r[k]['delta'].values()) < 0 for r in stress.values())],
        'limitations': ['Older-era coefficients are retrospective forward-trained analogs; released v4 is reproduced exactly on original saved mornings.',
                        'The available saved morning cohort is the same 6 hurdle races from prior rounds.'],
    }, 'report_sha'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
