"""Screen odds-free common-opponent and v5 correction signals on chronological hurdle data."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_recent_forward_adoption as archive
from . import stable_recent_teacher_obstacle as deployed
from . import stable_v12_v4_joint_scores as scoring

risk, ref, common = archive.risk, archive.ref, archive.common
KEYS, HEADS, METRICS = archive.KEYS, archive.HEADS, archive.METRICS
FIT = tuple(str(year) for year in risk.FIT)
DEV = '2023'
TEACHER = ('2024', '2025')
PERIODS = (*FIT, DEV, *TEACHER, '2026', 'morning')
ARCHIVE = ref.ROOT / 'stable-obstacle-recent-forward-adoption-20261202-v2'
PUBLIC = deployed.release_path(deployed.ROOT)
PROFILES = ((120, 350, False), (365, 650, False), (365, 650, True))
FAMILIES = ('short_graph', 'long_graph', 'clean_graph', 'graph_consensus',
            'trusted_opponents', 'v5_change', 'graph_v5_agreement')
PENALTIES, MIXES = (0.025, 0.10, 0.40), (0.20, 0.40, 0.65)
OBJECTIVES = ('rank', 'paid_place')
LIMIT = 8


class OpponentGraph:
    """Use only earlier, directly observed hurdle encounters to connect current rivals."""

    def __init__(self, history):
        jump = history.loc[history.track_code.eq(3)].sort_values(
            ['race_date', 'race_id', 'horse_number'], kind='stable'
        ).reset_index(drop=True)
        common.require(not jump.duplicated(KEYS).any(), 'V5_HURDLE_HISTORY_KEY')
        self.days = jump.race_date.to_numpy(dtype='datetime64[D]').astype(int)
        self.horse = jump.horse_id.to_numpy(str)
        self.venues = jump.venue_code.to_numpy(int)
        self.metres = jump.distance.to_numpy(float)
        self.own = jump.groupby('horse_id', sort=False).indices
        ranks = jump.finish_order.to_numpy(float, na_value=np.nan)
        self.finished = jump.result_status.eq('finished').to_numpy() & np.isfinite(ranks)
        self.rank = np.where(self.finished, ranks, 100.0)
        sizes = deployed.v1.ranking.race.sizes_from_ids(jump.race_id.to_numpy())
        self.starts = np.r_[0, sizes.cumsum()]
        self.races = np.repeat(np.arange(len(sizes)), sizes)

    def _encounters(self, horse, day, venue, distance):
        own = self.own.get(horse, ())
        visible = np.searchsorted(self.days[own], day - risk.LAG, side='right') if len(own) else 0
        priors = own[max(0, visible - 14):visible]
        book = {}
        for row in priors:
            age = day - self.days[row]
            if age > 1095:
                continue
            step = self.races[row]
            rivals = slice(self.starts[step], self.starts[step + 1])
            rank = self.rank[rivals]
            targets = np.sign(rank - self.rank[row])
            known = self.finished[rivals] & self.finished[row]
            resemblance = 0.65 + 0.35 * (venue == self.venues[row])
            weight = np.array([
                np.exp2(-age / half_life) * np.exp(-abs(distance - self.metres[row]) / scale)
                * resemblance for half_life, scale, _ in PROFILES
            ])
            for name, target, full in zip(self.horse[rivals], targets, known, strict=True):
                if name == horse:
                    continue
                match = book.setdefault(name, np.zeros((len(PROFILES), 2)))
                mass = weight * np.array([True, True, full])
                match[:, 0] += mass * target
                match[:, 1] += mass
        return book

    def project(self, panel):
        rows = panel.rows
        days = rows.race_date.to_numpy(dtype='datetime64[D]').astype(int)
        horses = rows.horse_id.to_numpy(str)
        courses = rows.venue.to_numpy(int)
        distance = rows.distance.to_numpy(float)
        result = np.zeros((len(rows), len(PROFILES), 5))
        for start, n in zip(panel.starts, panel.sizes, strict=True):
            stop = start + n
            field = horses[start:stop]
            excluded = set(field)
            histories = [self._encounters(h, days[start], courses[start], distance[start]) for h in field]
            for i, j in zip(*np.triu_indices(n, k=1), strict=True):
                a, b = histories[i], histories[j]
                common_rivals = sorted((a.keys() & b.keys()) - excluded)
                if not common_rivals:
                    continue
                one = np.stack([a[key] for key in common_rivals])
                two = np.stack([b[key] for key in common_rivals])
                # Require evidence on both legs. Laplace shrinkage limits a single result.
                exposure = np.minimum(one[:, :, 1], two[:, :, 1])
                edge = one[:, :, 0] / (one[:, :, 1] + 0.5) - two[:, :, 0] / (two[:, :, 1] + 0.5)
                support = exposure.sum(axis=0)
                aggregate = (exposure * edge).sum(axis=0) / (support + 0.50)
                positive = (exposure * np.sign(edge)).sum(axis=0) / (support + 0.50)
                for me, rival, sign in ((i, j, 1), (j, i, -1)):
                    ix = start + me
                    rival_weight = min(n * panel.p[start + rival, 0], 3.0)
                    result[ix, :, 0] += sign * aggregate / (n - 1)
                    result[ix, :, 1] += sign * positive / (n - 1)
                    result[ix, :, 2] += sign * aggregate * rival_weight / (n - 1)
                    result[ix, :, 3] += np.log1p(support) / (n - 1)
                    result[ix, :, 4] += (support > 0) / (n - 1)
        return result


def _features(panel, v4, graph):
    size = panel.sizes[panel.races, None]
    shift = np.clip((panel.p - v4) * size, -1, 1)
    support = graph[:, 1, 3]
    strength = np.log(np.maximum(panel.p[:, 0] * size[:, 0], 1e-8)).clip(-3, 3)
    graph_sign = graph[:, 1, 0]
    packs = {
        'short_graph': graph[:, 0],
        'long_graph': graph[:, 1],
        'clean_graph': graph[:, 2],
        'graph_consensus': np.column_stack([graph[:, 1], graph[:, 0, :3] - graph[:, 1, :3],
                                            graph[:, 1, :3] - graph[:, 2, :3]]),
        'trusted_opponents': np.column_stack([graph[:, :, 2], graph[:, :, 4],
                                              graph_sign * strength, graph_sign * support]),
        'v5_change': np.column_stack([shift, shift * strength[:, None], shift * np.abs(shift)]),
        'graph_v5_agreement': np.column_stack([graph[:, 1], shift, shift * graph_sign[:, None],
                                               shift * support[:, None]]),
    }
    # Keep the sample-size signal of sparse graphs, using fixed units rather than a field z-score.
    def center(value):
        scaled = (np.add.reduceat(value, panel.starts, axis=0) / panel.sizes[:, None])[panel.races]
        return (value - scaled) * 2

    exposed = np.maximum.reduceat(graph[:, 1, 4], panel.starts) > 0
    return {key: center(value) for key, value in packs.items()}, exposed


def _signed(pins):
    release = risk.reference._read(PUBLIC, 'release_sha', pins)
    active_path = deployed.serving.obstacle_support_activation_path(deployed.ROOT)
    active = risk.reference._read(active_path, 'active_sha', pins)
    selector = deployed.serving.obstacle_release_for(
        deployed.ROOT, date.fromisoformat(active['effective_date']), now=datetime.now(UTC)
    )
    common.require(selector == active and active['release_sha'] == release['release_sha'], 'V5_HURDLE_ACTIVE')
    parent, _, (beta, meta) = deployed.verify_release(deployed.ROOT, release)
    for name in deployed.FILES:
        path = deployed.v1._manifest_file(PUBLIC.parent, release, name)
        pins[str(path)] = common.file_sha(path)
    signed = risk.reference._read(ARCHIVE / 'report.json', 'report_sha', pins)
    common.require(release['parent_release_sha'] == parent['release_sha'] == signed['v4_release_sha']
                   and signed['same_day_odds_used'] is False, 'V5_HURDLE_ARCHIVE_BASE')
    vectors = risk.reference._parquet(ARCHIVE / 'predictions.parquet', signed['predictions_sha'], pins)
    morning = pd.read_parquet(PUBLIC.with_name('morning-predictions.parquet'))
    return release, signed, beta, meta, vectors, morning


def _data(pins):
    release, signed, beta, meta, vectors, morning = _signed(pins)
    # The legacy loader validates that v4 resolves at its original activation date.
    # Use the real selector with only its successor receipt hidden inside this replay.
    serving = deployed.serving
    successor = serving.obstacle_support_activation_path(deployed.ROOT)
    read_activation = serving._surface_activation

    def legacy_activation(path, model, *, now):
        return None if path == successor else read_activation(path, model, now=now)

    with patch.object(serving, '_surface_activation', legacy_activation):
        anchor, evidence, periods, formal = risk._periods(pins)
    common.require(common.file_sha(successor) == pins[str(successor)], 'V5_HURDLE_ACTIVATION_CHANGED')
    common.require(anchor['release_sha'] == release['parent_release_sha'], 'V5_HURDLE_PARENT')
    dataset = risk.v1._read(ref.DATA / 'manifest.json', 'manifest_sha')
    path = risk.v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    history = pd.read_parquet(path, columns=risk.study.HISTORY_COLUMNS)
    ledger = OpponentGraph(history)
    forecasts = {}
    columns = [f'{deployed.RULE}_{head}' for head in HEADS]
    for name in PERIODS:
        panel, guard, form = periods[name]
        if name in (*TEACHER, '2026', 'morning'):
            expected = vectors.loc[vectors['mode'].eq('fixed_2018_2022') & vectors.period.eq(name)].reset_index(drop=True)
            pd.testing.assert_frame_equal(panel.rows[KEYS], expected[KEYS], check_exact=True)
            np.testing.assert_array_equal(panel.p, expected[[f'v4_{head}' for head in HEADS]])
            value = expected[columns].to_numpy(float)
            if name == 'morning':
                pd.testing.assert_frame_equal(panel.rows[KEYS], morning[KEYS], check_exact=True)
                np.testing.assert_allclose(value, morning[columns], atol=1e-12, rtol=0)
                value = morning[columns].to_numpy(float)
        else:
            value, fallback = deployed._apply(panel.rows, panel.p, (beta, meta), projected=(panel.rows, form))
            unexpected = set(fallback) - set(panel.rows.loc[~guard, 'race_id'])
            common.require(not unexpected, 'V5_HURDLE_HISTORICAL_FALLBACK')
            value = np.where(guard[:, None], value, panel.p)
        target = ref._panel(panel.rows, value)
        if name != 'morning':
            features = ledger.project(target)
        else:
            chunks = []
            for stamp, group in panel.rows.groupby('race_date', sort=True):
                cutoff = datetime.fromisoformat(evidence['saved_morning_cutoffs'][stamp]['cutoff'])
                members = deployed.src._recent_members(deployed.ROOT, date.fromisoformat(stamp) - timedelta(days=risk.LAG), cutoff)
                observed = [deployed.src.morning.reference(member) for member in members]
                common.require(observed == formal[stamp], 'V5_HURDLE_FORMAL_HISTORY')
                past = pd.concat([history, *[deployed.src._history_frame(deployed.src.sed_history(member))[risk.study.HISTORY_COLUMNS]
                                           for member in members]], ignore_index=True)
                chunks.append(OpponentGraph(past).project(ref._panel(group, value[group.index])))
            features = np.concatenate(chunks)
        forecasts[name] = target, panel.p, features, guard
        print(f'{name}: {len(target.sizes)} races, {len(target.p)} runners', flush=True)
    return release, signed, forecasts, formal


def _combine(periods):
    panel = ref._panel(pd.concat([row[0].rows for row in periods], ignore_index=True),
                       np.concatenate([row[0].p for row in periods]))
    return panel, *(np.concatenate([row[i] for row in periods]) for i in range(1, 4))


def _prepare_features(period):
    panel, v4, graph, guard = period
    panels, support = _features(panel, v4, graph)
    return panel, panels, guard, support


def _predict(ready, recipes, fits):
    panel, groups, guard, support = ready
    cached = {}
    for key, rule in recipes.items():
        case = rule['family'], rule['objective'], rule['penalty']
        if case not in cached:
            cached[case] = panel._balanced(groups[case[0]] @ fits[case]) - panel.p
        gate = guard & (support[panel.races] if rule['gate'] == 'bridged' else True)
        prob = np.where(gate[:, None], panel.p + rule['share'] * cached[case], panel.p)
        panel.check(prob)
        yield key, prob


def _grid():
    recipes = (dict(family=family, objective=objective, penalty=penalty, share=share, gate=gate)
               for family, objective, penalty, share, gate
               in product(FAMILIES, OBJECTIVES, PENALTIES, MIXES, ('all', 'bridged')))
    return {common.digest(recipe)[:16]: recipe for recipe in recipes}


def _fit(ready):
    panel, groups, guard, _ = ready
    labels = ref._panel(panel.rows.loc[guard], panel.p[guard])
    return {(family, objective, penalty): (
        ref.adjustment._fit(labels, groups[family][guard], 1.0 / labels.sizes[labels.races], penalty)
        if objective == 'rank' else scoring._fit(labels, groups[family][guard], objective, penalty))
        for family, objective, penalty in product(FAMILIES, OBJECTIVES, PENALTIES)}


def _improved(score):
    return all(score['delta'][metric] < -1e-12 for metric in METRICS)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(module)): common.file_sha(Path(module)) for module in
            (__file__, risk.__file__, deployed.__file__, scoring.__file__, ref.adjustment.__file__)}
    release, archive_report, periods, formal = _data(pins)
    recipes = _grid()
    registration = common.seal({
        'v5_release_sha': release['release_sha'], 'parent_replay_sha': archive_report['report_sha'],
        'source_sha': pins, 'recipe_catalog': recipes, 'fit': FIT, 'selection': DEV, 'teacher_eval': TEACHER,
        'morning_example_cutoffs': formal, 'historical_lag_days': risk.LAG,
        'past_opponent_profiles': PROFILES, 'max_recipe_choices_per_family': 1,
        'same_day_odds_prediction_input': False,
        'selection_method': 'Freeze each family by the smallest worst relative loss change on 2023 only.'
    }, 'registration_sha')
    store.write_json('registration.json', registration)
    ready = {name: _prepare_features(periods[name]) for name in (*TEACHER, '2026', 'morning', DEV)}
    ready['teacher_2024_2025'] = _prepare_features(_combine([periods[name] for name in TEACHER]))
    training = _combine([periods[name] for name in FIT])
    common.require(training[0].days.max() < ready[DEV][0].days.min(), 'V5_HURDLE_TRAIN_CHRONOLOGY')
    fits = _fit(_prepare_features(training))
    scores, predictions = {}, {}

    def evaluate(name):
        context = ready[name]
        panel = context[0]
        mask = np.ones(len(panel.sizes), bool)
        predictions[name] = dict(_predict(context, recipes, fits))
        scores[name] = {k: scoring._score(panel, p, mask) for k, p in predictions[name].items()}

    evaluate(DEV)
    selection = {family: min((key for key, recipe in recipes.items() if recipe['family'] == family),
                             key=lambda key: (scores[DEV][key]['worst_relative'], key)) for family in FAMILIES}
    tune_sha = store.write_json('selection.json', common.seal({
        'registration_sha': registration['registration_sha'], 'chosen_family_recipes': selection,
        'coefficients': {':'.join(map(str, case)): values.tolist() for case, values in fits.items()},
    }, 'selection_sha'))
    for name in ready:
        if name != DEV:
            evaluate(name)
    original, prior, graph, guard = periods['morning']
    mutate = {name: 470.0 + i for i, name in enumerate(('win_odds', 'win_price', 'odds10_win', 'place_odds',
                    'place_low', 'place_high', 'place_price_low', 'place_price_high', 'odds10_place_low',
                    'odds10_place_high', 'jra_win_odds', 'jra_place_odds_low', 'jra_place_odds_high'))}
    mutated = ref._panel(original.rows.assign(**mutate), original.p)
    changed = dict(_predict(_prepare_features((mutated, prior, graph, guard)), recipes, fits))
    for key, values in changed.items():
        np.testing.assert_array_equal(values, predictions['morning'][key])
    teacher, morning = scores['teacher_2024_2025'], scores['morning']
    both = {k for k in recipes if _improved(teacher[k]) and _improved(morning[k])}
    shortlist = sorted(set(selection.values()) | both | set(sorted(teacher, key=lambda k: teacher[k]['worst_relative'])[:LIMIT]))
    detailed = {}
    for key in shortlist:
        detailed[key] = {name: scoring._score(ready[name][0], predictions[name][key],
                           np.ones(len(ready[name][0].sizes), bool), detail=True) for name in ready}
    output_predictions = []
    for name in (*TEACHER, '2026', 'morning'):
        panel = ready[name][0]
        output_predictions.append(archive._vectors(panel, {key: predictions[name][key] for key in shortlist},
                                                     'v5_certified_baseline', name).rename(columns={f'v4_{h}': f'v5_{h}' for h in HEADS}))
    prediction_path = store.write_parquet('predictions.parquet', pd.concat(output_predictions, ignore_index=True))
    return store.write_json('report.json', common.seal({
        'registration_sha': registration['registration_sha'], 'selection_file_sha': common.file_sha(tune_sha),
        'v5_release_sha': release['release_sha'], 'evaluated_count': len(recipes),
        'by_cohort': scores, 'candidate_details': detailed, 'preregistered': selection,
        'teacher_improved': sorted(k for k in recipes if _improved(teacher[k])),
        'morning_improved': sorted(k for k in recipes if _improved(morning[k])),
        'both_improved_exploratory': sorted(both),
        'both_improved_2023_selected': sorted(both & set(selection.values())),
        'predictions_sha': common.file_sha(prediction_path), 'same_day_odds_prediction_input': False,
        'morning_quote_mutation_probability_bitwise_invariant': True,
        'cohorts': {name: {'races': len(row[0].sizes), 'runners': len(row[0].p),
                           'bridge_covered_races': int(row[3].sum())} for name, row in ready.items()},
        'limitations': [
            '2024–25 uses chronological incumbent v5 recipes rather than inference by the current release model trained after these results.',
            '2018–22 challenger fit reuses the v5 adjustment fit years while holdout and morning are scored separately.',
            'The saved original morning cohort contains six previously evaluated fields across five days.',
            '252 comparisons on the same cohort are exploratory. The fixed choices were selected using 2023 only.',
        ],
    }, 'report_sha'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    print(run(parser.parse_args().output), flush=True)
