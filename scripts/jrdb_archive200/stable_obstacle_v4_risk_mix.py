"""Evaluate pre-race mixes of the two frozen obstacle risk forecasts."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_risk_followthrough as follow

risk, ref, v1 = follow.risk, follow.ref, follow.v1
reference, champion, common, study = follow.reference, follow.champion, follow.common, follow.study
KEYS, HEADS, METRICS = follow.KEYS, follow.HEADS, follow.METRICS
OLDER = ref.ROOT / 'stable-obstacle-v4-risk-followthrough-20261202-v1'
FAMILIES = ('fixed', 'novices', 'many_runners', 'favorite', 'diffuse', 'risk_exposure')
PROFILES = (.25, .50, .75)
MIX = (.50, .75, 1.)


def _new_rules():
    return [{'family': f, 'center': h, 'share': m} for f, h, m in product(FAMILIES, PROFILES, MIX)]


def _candidates(panel, ok, form, frozen_fit, frozen_rules):
    values = {key: p for key, p, _ in risk._predictions(panel, ok, risk._design(panel, form), frozen_fit, frozen_rules)}
    return values[follow.RULE_IDS[0]], values[follow.RULE_IDS[1]]


def _forecast(panel, form, candidates, rules):
    rows, sizes, starts, rr = panel.rows, panel.sizes, panel.starts, panel.races
    novices = np.add.reduceat(rows.jump_starts.fillna(0).le(1).to_numpy(float), starts) / sizes
    favorite = np.maximum.reduceat(panel.p[:, 0], starts)
    exposure = np.add.reduceat(form[:, 0], starts) / sizes
    offsets = {
        'fixed': np.zeros(len(sizes)), 'novices': .8 * (.35 - novices),
        'many_runners': .35 * np.clip((sizes - 11) / 5, -1, 1),
        'favorite': .35 * np.clip((favorite - .32) / .16, -1, 1),
        'diffuse': .35 * np.clip((.32 - favorite) / .16, -1, 1),
        'risk_exposure': .35 * np.clip(exposure / .05, -1, 1),
    }
    first, second = candidates
    for rule in rules:
        share = np.clip(rule['center'] + offsets[rule['family']], 0., 1.)[rr, None]
        p = panel.p + rule['share'] * (share * (first - panel.p) + (1 - share) * (second - panel.p))
        panel.check(p)
        yield common.digest(rule), p


def _older_population(pins, rules):
    report = reference._read(OLDER / 'report.json', 'report_sha', pins)
    training = reference._read(OLDER / 'registration.json', 'registration_sha', pins)
    common.require(report['registration_sha'] == training['registration_sha']
                   and training['older_candidate_fit_years'] == list(follow.TRAIN)
                   and report['frozen_rule_ids'] == list(follow.RULE_IDS), 'OBSTACLE_RISK_MIX_OLDER_SELECTION')
    source = reference._parquet(OLDER / 'older-predictions.parquet', report['archived_prediction_file_sha'], pins)
    _, eval_report, _, _, dataset, _, _ = reference._release(pins)
    history_path = v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    history = pd.read_parquet(history_path, columns=study.HISTORY_COLUMNS)
    pins[str(history_path)] = common.file_sha(history_path)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    frame = rows.loc[rows.race_date.str[:4].astype(int).isin(follow.EVAL)].reset_index(drop=True)
    hints = risk.old.shared.attach(frame, risk.old.shared.verified_cards(dataset, pins)[0])
    columns = [f'v4_{h}' for h in HEADS]
    group = eval_report['holdouts']['older_pooled']
    panel, _ = reference._archived_panel(hints, source[KEYS + columns].assign(guard=''), columns, group,
                                         group['metrics']['candidate'], 'guard')
    common.require(panel.rows[KEYS].equals(source[KEYS]), 'OBSTACLE_RISK_MIX_OLDER_KEYS')
    ledger = risk._ledger(history, pd.Index(panel.rows.horse_id.unique()))
    form = risk._form(ledger, panel.rows)
    forecasts = tuple(source[[f'{key[:12]}_{h}' for h in HEADS]].to_numpy(float) for key in follow.RULE_IDS)
    for key, candidate in zip(follow.RULE_IDS, forecasts, strict=True):
        got = study._outcome(panel.rows, candidate)
        want = report['earlier_results']['older_pooled'][key]['metrics']['candidate']
        np.testing.assert_allclose([got[m] for m in METRICS], [want[m] for m in METRICS], atol=1e-12, rtol=0)
    results = {}
    for label in (*map(str, follow.EVAL), 'older_pooled'):
        mask = np.ones(len(panel.rows), bool) if label == 'older_pooled' else panel.rows.race_date.str.startswith(label).to_numpy()
        part = ref._panel(panel.rows.loc[mask].reset_index(drop=True), panel.p[mask])
        expected = tuple(p[mask] for p in forecasts)
        results[label] = {key: reference._new_score(part, next(r for r in rules if common.digest(r) == key), p, part.rows)
                          for key, p in _forecast(part, form[mask], expected, rules)}
    return results


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(f)): common.file_sha(Path(f)) for f in (__file__, risk.__file__, follow.__file__)}
    frozen, frozen_rules = follow._signed_recipes(pins)
    anchor, _, panels, sources = risk._periods(pins)
    common.require(anchor['release_sha'] == frozen['v4_release_sha'], 'OBSTACLE_RISK_MIX_RELEASE')
    fit = follow._fit([panels[str(y)] for y in risk.FIT], frozen_rules)
    rules = _new_rules()
    registration = common.seal({
        'source_pins': pins, 'v4_release_sha': anchor['release_sha'], 'fixed_parent_rules': list(follow.RULE_IDS),
        'fixed_parent_report_sha': frozen['report_sha'], 'rules': rules, 'selection_year': 2023,
        'same_day_odds_used': False, 'formal_sources': sources,
    }, 'registration_sha')
    store.write_json('registration.json', registration)
    board = {}
    panel, ok, form = panels['2023']
    dev = study._outcome(panel.rows, panel.p)
    for key, p in _forecast(panel, form, _candidates(panel, ok, form, fit, frozen_rules), rules):
        board[key] = study._outcome(panel.rows, p)

    def priority(rule):
        scores = board[common.digest(rule)]
        vector = [scores[m] / dev[m] - 1 for m in METRICS]
        return max(vector), sum(vector), common.digest(rule)

    chosen = [min((r for r in rules if r['family'] == family), key=priority) for family in FAMILIES]
    lookup = {common.digest(rule): rule for rule in chosen}
    selection = common.seal({'registration_sha': registration['registration_sha'], 'frozen': lookup,
                             'development': board, 'best_2023': common.digest(min(chosen, key=priority))}, 'selection_sha')
    store.write_json('selection.json', selection)
    reports = {}
    for period in ('2024', '2025', '2026', 'recent_pooled', 'morning'):
        panel, ok, form = panels[period]
        inputs = _candidates(panel, ok, form, fit, frozen_rules)
        for source, values in zip(follow.RULE_IDS, inputs, strict=True):
            got = study._outcome(panel.rows, values)
            expected = frozen['reports'][period][source]['metrics']['candidate']
            np.testing.assert_allclose([got[m] for m in METRICS], [expected[m] for m in METRICS], atol=1e-12, rtol=0)
        reports[period] = {key: reference._new_score(panel, lookup[key], p, panel.rows)
                           for key, p in _forecast(panel, form, inputs, chosen)}
    earlier = _older_population(pins, chosen)
    newer_passing = [k for k in lookup if all(max(row[k]['delta'].values()) < 0 for row in reports.values())]
    older_passing = [k for k in lookup if all(max(row[k]['delta'].values()) < 0 for row in earlier.values())]
    return store.write_json('report.json', common.seal({
        'source_pins': pins, 'registration_sha': registration['registration_sha'], 'selection_sha': selection['selection_sha'],
        'v4_release_sha': anchor['release_sha'], 'rules_screened': len(rules), 'rules_fixed': len(chosen),
        'recent_and_morning': reports, 'older_evaluation': earlier, 'best_2023': selection['best_2023'],
        'recent_and_morning_all_three_each': newer_passing, 'older_all_three_each': older_passing,
        'all_three_every_cohort': sorted(set(newer_passing) & set(older_passing)), 'same_day_odds_used': False,
        'limitations': ['Current and historic validation pools were used in earlier research rounds; the mixtures were selected only on 2023.',
                        'The 2015–17 base and candidate forecasts use year-forward older-era fits.'],
    }, 'report_sha'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(run(parser.parse_args().output), flush=True)
