"""Compare course-specialized and head-to-head obstacle probabilities with signed v4."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_v4_risk_followthrough as older
from . import stable_obstacle_v4_risk_transfer as risk

reference, champion, ref, v1 = risk.reference, risk.champion, risk.ref, risk.v1
study, old, common, ROOT = risk.study, risk.old, risk.common, risk.ROOT
KEYS, HEADS, METRICS, LAG = risk.KEYS, risk.HEADS, risk.METRICS, risk.LAG
FAMILIES = ('head_to_head', 'venue_matchup', 'distance_matchup', 'top_rivals',
            'venue_skill', 'distance_skill', 'course_novelty', 'class_switch',
            'age_and_weight', 'field_context', 'combined')
GATES = ('all', 'matchups', 'course_support', 'light_support')
PENALTIES, MIXES = (.02, .08, .30), (.20, .45, .70)


class CourseBook:
    """Represent observed prior encounters and runner ability before those encounters."""

    def __init__(self, results):
        hurdle = results.loc[results.track_code.eq(3)].sort_values(
            ['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
        self.days = study._stamps(hurdle.race_date)
        finished = hurdle.result_status.eq('finished').to_numpy(bool)
        size = hurdle.field_size.to_numpy(float)
        pos = hurdle.finish_order.to_numpy(float)
        position = np.where(finished & np.isfinite(pos), pos, size + 1.)
        quality = np.clip((size - position) / np.maximum(1, size - 1), 0, 1)
        marks = np.column_stack([quality, np.ones(len(hurdle))])
        supply = reference.Book(hurdle, marks).aggregate(hurdle, ('horse_id',), 540)
        self.skill = (supply[:, 0] + 2.5) / (supply[:, 1] + 5)
        field_sizes = v1.ranking.race.sizes_from_ids(hurdle.race_id.to_numpy())
        starts = np.r_[0, field_sizes.cumsum()[:-1]]
        index = np.repeat(np.arange(len(starts)), field_sizes)
        self.residual = quality - self.skill
        self.residual -= (np.add.reduceat(self.residual, starts) / field_sizes)[index]
        self.position = position
        self.quality = quality
        self.distance = hurdle.distance.to_numpy(float)
        self.venue = hurdle.venue_code.astype(int).to_numpy()
        self.horses = hurdle.groupby('horse_id', sort=False).indices
        self.field_maps = []
        for low, high in zip(starts, field_sizes + starts, strict=True):
            entries = hurdle.horse_id.iloc[low:high]
            self.field_maps.append({key: low + i for i, key in enumerate(entries)})
        self.field_index = index

    def project(self, card, offset):
        def native(weights, values):
            return np.dot(weights, values) / (weights.sum() + 2.)

        to = card.rows
        source = self.horses
        days = study._stamps(to.race_date)
        sizes = card.sizes
        current_fields = card.races
        p = card.p
        horses = to.horse_id.to_numpy()
        runner_maps = [{horse: start + i for i, horse in enumerate(horses[start:start+n])}
                       for start, n in zip(card.starts, sizes, strict=True)]
        data = np.zeros((len(to), 25))
        for i, (horse, day, venue, dist, race) in enumerate(zip(
            horses, days, to.venue.to_numpy(int), to.distance.to_numpy(float), current_fields, strict=True,
        )):
            series = source.get(horse)
            if series is None:
                continue
            boundary = np.searchsorted(self.days[series], day - offset, side='right')
            prior = series[max(0, boundary-12):boundary]
            if not len(prior):
                continue
            weight = np.exp2((self.days[prior] - day) / 365.)
            at_course = self.venue[prior] == venue
            route = np.exp(-np.abs(self.distance[prior] - dist) / 350.)
            base = self.residual[prior]
            q = self.quality[prior] - .5
            local = native(weight * at_course, base)
            trip = native(weight * route, base)
            full = native(weight, base)
            data[i, :11] = [full, local, trip, local - full, trip - full,
                            native(weight * route * at_course, base), native(weight * at_course, q),
                            np.log1p(weight[at_course].sum()), np.log1p((weight * route).sum()),
                            at_course[-1], np.log1p(len(prior))]
            opponents = runner_maps[race]
            matchups = []
            for j, lag in enumerate(prior):
                past = self.field_maps[self.field_index[lag]]
                for rival, other in opponents.items():
                    if rival == horse or rival not in past:
                        continue
                    k = past[rival]
                    direct = np.sign(self.position[k] - self.position[lag])
                    pre_expected = np.clip((self.skill[lag] - self.skill[k]) * 1.5, -.8, .8)
                    strength = max(p[other, 0], 1e-8)
                    implied = 2 * max(p[i, 0], 1e-8) / (max(p[i, 0], 1e-8) + strength) - 1
                    is_strong = strength >= 1 / sizes[race]
                    matchups.append((other, weight[j], direct, direct - pre_expected, direct - implied,
                                     at_course[j], route[j], is_strong))
            if not matchups:
                continue
            info = np.asarray(matchups)
            w, direct, residual, unexpected, local, trip, strong = info[:, 1:].T
            data[i, 11:] = [native(w, direct), native(w, residual), native(w, unexpected),
                             native(w * local, unexpected), native(w * trip, unexpected),
                             native(w * local * trip, residual), native(w * strong, unexpected),
                             native(w * strong, residual), np.log1p(w.sum()),
                             len(np.unique(info[:, 0])) / (sizes[race] - 1),
                             np.log1p(np.sum(w * local)), np.log1p(np.sum(w * trip)),
                             np.log1p(np.sum(w * strong)), native(w, direct * (1 - local))]
        return data


def _design(panel, x):
    rows = panel.rows
    p = panel.p
    starts, sizes, races = panel.starts, panel.sizes, panel.races

    def avg(output):
        return (np.add.reduceat(output, starts) / sizes)[races]

    opened = rows.open_race.fillna(0).to_numpy(float)
    age = rows.relative_age.fillna(0).to_numpy(float)
    weight = rows.relative_weight.fillna(0).to_numpy(float)
    novelty = np.exp(-x[:, 7])
    opposition = np.log(np.maximum(sizes[races] * p[:, 0], 1e-7)).clip(-2, 2)
    packed = avg(np.square(p[:, 0] * sizes[races]))
    observed = avg(x[:, 18] > 0)
    course = avg(x[:, 7] > .4)
    xset = {
        'head_to_head': x[:, [11, 12, 13, 19, 20]],
        'venue_matchup': x[:, [14, 16, 21, 24]],
        'distance_matchup': x[:, [11, 15, 16, 22]],
        'top_rivals': np.column_stack([x[:, [17, 18, 23]], x[:, 17] * opposition]),
        'venue_skill': x[:, [0, 1, 3, 5, 6, 7]],
        'distance_skill': x[:, [0, 2, 4, 5, 8]],
        'course_novelty': np.column_stack([x[:, [1, 7, 9, 10]], novelty * opposition, x[:, 13] * novelty]),
        'class_switch': np.column_stack([x[:, [1, 2, 17]] * opened[:, None], x[:, 13]*(1-opened), novelty * opened * opposition]),
        'age_and_weight': np.column_stack([x[:, 3]*age, x[:, 4]*weight, x[:, 13]*age, x[:, 14]*weight, novelty * age]),
        'field_context': np.column_stack([x[:, 13]*observed, x[:, 17]*packed, x[:, 5]*course, x[:, 3]*novelty*packed]),
    }
    xset['combined'] = np.column_stack([xset[key] for key in FAMILIES[:-1]])
    gates = {'all': np.ones(len(rows), bool), 'matchups': observed >= .30,
             'course_support': course >= .35, 'light_support': (course < .35) | (observed < .30)}
    return {key: ref.adjustment._scale(value, panel) for key, value in xset.items()}, gates


def _details(panel, trial, pred, gate):
    report = reference._new_score(panel, trial, pred, panel.rows)
    report['races_adjusted'] = int(gate[panel.starts].sum())
    return report


def _forecasts(panel, usable, choices, data, fitted):
    features, gates = _design(panel, data)
    cache = {}
    for rule_id, rule in choices.items():
        key = rule['family'], rule['penalty']
        if key not in cache:
            cache[key] = panel._balanced(features[key[0]] @ fitted[key])
        gate = usable & gates[rule['gate']]
        p = np.where(gate[:, None], panel.p + rule['share'] * (cache[key] - panel.p), panel.p)
        panel.check(p)
        yield rule_id, p, gate


def _fit(periods, rules, book):
    panel = ref._panel(pd.concat([p.rows for p, *_ in periods], ignore_index=True),
                       np.concatenate([p.p for p, *_ in periods]))
    x = _design(panel, book.project(panel, LAG))[0]
    eligible = np.concatenate([ok for _, ok, *_ in periods])
    weights = eligible / panel.sizes[panel.races]
    return {k: ref.adjustment._fit(panel, x[k[0]], weights, k[1])
            for k in sorted({(r['family'], r['penalty']) for r in rules.values()})}


def _signed_prior(pins):
    release, evaluation, research, base, dataset, evidence, coeff = reference._release(pins)
    history_p = v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    pins[str(history_p)] = common.file_sha(history_p)
    history = pd.read_parquet(history_p, columns=study.HISTORY_COLUMNS)
    archived_cards, _ = old.shared.verified_cards(dataset, pins)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    rows = old.shared.attach(old.shared.attach(rows, archived_cards), old._comparison_cards(dataset, pins))
    return release, evaluation, research, base, dataset, evidence, coeff, history, rows


def _capture(panel, history, dataset, original, lag):
    data = []
    for stamp, rows in panel.rows.groupby('race_date', sort=True):
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(dataset['morning_form'][stamp]['cutoff'])
        sources = v1.inputs._recent_members(ROOT, day - timedelta(days=LAG), cutoff)
        common.require([v1.inputs.morning.reference(item) for item in sources] == original[stamp],
                       'REMATCH_SAVED_FORMAL_SED')
        archive = [v1.inputs._history_frame(v1.inputs.sed_history(item))[study.HISTORY_COLUMNS] for item in sources]
        local = ref._panel(rows, panel.p[rows.index])
        data.append(CourseBook(pd.concat([history, *archive], ignore_index=True)).project(local, lag))
    return np.concatenate(data)


def _old_check(history, rows, record, evaluation, base, evidence, clocks, fixed, book, pins):
    train = older._older_training(rows, history, clocks, base, evidence, pins)
    coefficients = _fit(train, fixed, book)
    folder = ref.ROOT / champion.STUDY
    vectors = reference._parquet(folder/'older_pooled-predictions.parquet', record['prediction_files']['older_pooled'], pins)
    columns = [f'{champion.RULE[:12]}_{h}' for h in HEADS]
    archive = rows.loc[rows.race_date.str[:4].astype(int).isin(older.EVAL)].reset_index(drop=True)
    results, snapshots = {}, {}
    for split in (*map(str, older.EVAL), 'older_pooled'):
        frame = archive if split == 'older_pooled' else archive.loc[archive.race_date.str.startswith(split)].reset_index(drop=True)
        matched = vectors if split == 'older_pooled' else vectors.loc[vectors.race_date.str.startswith(split)]
        anchor = evaluation['holdouts'][split]
        panel, eligible = reference._archived_panel(frame, matched[KEYS + ['v3_fallback', *columns]], columns,
                                                  anchor, anchor['metrics']['candidate'], 'v3_fallback')
        output = list(_forecasts(panel, eligible, fixed, book.project(panel, LAG), coefficients))
        results[split] = {key: _details(panel, fixed[key], pred, gate) for key, pred, gate in output}
        if split == 'older_pooled':
            snapshots[split] = _export(panel, output)
    return results, snapshots


def _export(panel, output):
    vector = {f'v4_{head}': panel.p[:, i] for i, head in enumerate(HEADS)}
    for key, pred, gate in output:
        vector.update({f'{key[:12]}_{h}': pred[:, i] for i, h in enumerate(HEADS)})
        vector[f'{key[:12]}_adjusted'] = gate
    labels = ['win', 'top2', 'top3', 'place', 'place_training_eligible']
    return panel.rows[KEYS + labels].assign(**vector)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(Path(output).resolve())
    pins = {str(Path(path)): common.file_sha(Path(path)) for path in (__file__, risk.__file__, older.__file__)}
    anchor, evaluation, record, base, dataset, evidence, cp, history, rows = _signed_prior(pins)
    same, evaluation_2, periods, saved_sources = risk._periods(pins)
    common.require(anchor == same and evaluation == evaluation_2, 'REMATCH_SIGNED_RELEASE')
    archive = CourseBook(history)
    rules = {common.digest(rule): rule for rule in (
        {'family': family, 'gate': gate, 'penalty': reg, 'share': share}
        for family, gate, reg, share in product(FAMILIES, GATES, PENALTIES, MIXES)
    )}
    registration = common.seal({'v4_release_sha': anchor['release_sha'], 'source_pins': pins, 'rules': rules,
                                'same_day_odds_used': False, 'fit_years': list(risk.FIT), 'selection_year': 2023,
                                'result_lag_days': LAG, 'saved_formal_sources': saved_sources}, 'registration_sha')
    store.write_json('registration.json', registration)
    fitted = _fit([periods[str(y)] for y in risk.FIT], rules, archive)
    dev, dev_guard, _ = periods['2023']
    by_rule = {k: study._outcome(dev.rows, p) for k, p, _ in
               _forecasts(dev, dev_guard, rules, archive.project(dev, LAG), fitted)}
    base_dev = study._outcome(dev.rows, dev.p)

    def order(key):
        rel = [by_rule[key][m] / base_dev[m] - 1 for m in METRICS]
        return max(rel), sum(rel), key

    fixed_ids = {min((k for k, r in rules.items() if r['family'] == family), key=order) for family in FAMILIES}
    fixed = {k: rules[k] for k in sorted(fixed_ids)}
    selection = common.seal({'registration_sha': registration['registration_sha'], 'selected': fixed,
                             'best': min(fixed, key=order), 'development': by_rule}, 'selection_sha')
    store.write_json('selection.json', selection)
    recent, vectors, stress = {}, {}, {}
    for name in (*map(str, risk.CHECK), 'recent_pooled', 'morning'):
        panel, eligible, _ = periods[name]
        features = _capture(panel, history, dataset, saved_sources, LAG) if name == 'morning' else archive.project(panel, LAG)
        predictions = list(_forecasts(panel, eligible, fixed, features, fitted))
        recent[name] = {key: _details(panel, fixed[key], pred, gate) for key, pred, gate in predictions}
        if name in ('recent_pooled', 'morning'):
            vectors[name] = _export(panel, predictions)
        if name == 'morning':
            for distance in (14, 28, 56):
                updated = _capture(panel, history, dataset, saved_sources, distance)
                stress[str(distance)] = {key: _details(panel, fixed[key], p, gate) for key, p, gate in
                                         _forecasts(panel, eligible, fixed, updated, fitted)}
    passing = [k for k in fixed if all(recent[y][k]['races_adjusted'] > 0 and
               max(recent[y][k]['delta'].values()) < 0 for y in (*map(str, risk.CHECK), 'morning'))]
    print(f'Fixed candidates checked on all recent years and morning: {len(passing)}', flush=True)
    previous, archived = _old_check(history, rows, record, evaluation, base, evidence, cp[3], fixed, archive, pins)
    vectors.update(archived)
    exports = {name: common.file_sha(store.write_parquet(f'{name}-predictions.parquet', frame))
               for name, frame in vectors.items()}
    confirmed = [k for k in passing if all(max(r[k]['delta'].values()) < 0 for r in previous.values())]
    chosen = {k: fitted[r['family'], r['penalty']].tolist() for k, r in fixed.items()}
    report = common.seal({'v4_release_sha': anchor['release_sha'], 'registration_sha': registration['registration_sha'],
        'selection_sha': selection['selection_sha'], 'registered': len(rules), 'fixed': len(fixed), 'rules': fixed,
        'same_day_odds_used': False, 'v4_saved_morning_exact': True, 'v4_recent_archive_parity': True,
        'prediction_files': exports, 'recent': recent, 'older': previous, 'morning_history_stress': stress,
        'fitted_recent_coefficients': chosen, 'verified_input_pins': pins,
        'older_fit_years': list(older.TRAIN), 'all_recent_each_and_morning': passing, 'all_older_and_recent': confirmed,
        'limitations': ['Previously used archived and morning cohorts. Older anchor and candidate are chronological refits.'],
    }, 'report_sha')
    print(store.write_json('report.json', report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
