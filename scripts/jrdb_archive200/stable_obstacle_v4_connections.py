"""Screen mount-adjusted JRDB connection form against the registered obstacle v4."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_obstacle_completion_study as cards
from . import stable_obstacle_form_release as champion

v1, v2, v3 = champion.v1, champion.v2, champion.v3
study, ref = champion.research, champion.research.ref
old, common, ROOT = study.previous, champion.common, champion.ROOT
KEYS, HEADS, METRICS = v1.KEYS, champion.serving.PROBABILITIES, v1.METRICS
PEOPLE = ['jockey_id', 'trainer_id']
CONTEXT = [*PEOPLE, 'venue_code', 'distance']
FIT = (2020, 2021, 2022)
CHECK = (2024, 2025, 2026)
LAG = v1.inputs.LAG_DAYS
FAMILIES = (
    'rider_ability', 'trainer_ability', 'stable_rider_pair', 'mount_rider_pair',
    'horse_trainer_pair', 'course_specialization', 'travel_distance', 'new_hurdler_support',
    'observed_partner_change', 'top_mass_interaction', 'combined',
)
PENALTIES = (.025, .12, .45)
SHARES = (.15, .30, .60)
HALF_LIVES = (220, 660)


def _date(frame):
    return study._stamps(frame.race_date)


class Book:
    def __init__(self, rows, marks):
        self.rows = rows
        self.days = _date(rows)
        self.marks = marks
        self.source_groups = {}
        self.origin = self.days.min()

    def aggregate(self, targets, keys, half_life):
        if keys not in self.source_groups:
            self.source_groups[keys] = self.rows.groupby(list(keys), sort=False, dropna=True).indices
        groups = targets.groupby(list(keys), sort=False, dropna=True).indices
        cutoff = _date(targets) - LAG
        rate = np.log(2) / half_life
        cumulative_basis = self.marks * np.exp((self.days - self.origin) * rate)[:, None]
        target_basis = np.exp((self.origin - cutoff) * rate)
        result = np.zeros((len(targets), self.marks.shape[1]))
        for key, requested in groups.items():
            present = self.source_groups[keys].get(key)
            if present is None:
                continue
            count = np.searchsorted(self.days[present], cutoff[requested], side='right')
            use = count > 0
            result[requested[use]] = (cumulative_basis[present].cumsum(axis=0)[count[use] - 1]
                                      * target_basis[requested[use], None])
        return result


def _contexts(frame, novice):
    distance = frame.distance.to_numpy(float)
    return frame.assign(distance_band=np.digitize(distance, [2900, 3200, 3700]),
                        venue_code=frame.venue_code.astype('string').str.zfill(2),
                        novice=np.asarray(novice, dtype=int))


def _mount_adjusted(history):
    history = history.sort_values(['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
    success = history.result_status.eq('finished').to_numpy(bool)
    position = history.finish_order.to_numpy(float)
    starters = history.field_size.to_numpy(float)
    observed = np.column_stack((np.where(success, 1 - (position - 1) / (starters - 1), 0.),
                                success & (position == 1), success & (position <= 3), success))
    np.testing.assert_array_equal(np.isfinite(observed), True)
    marks = np.column_stack((observed, np.ones(len(history))))
    past = Book(history, marks).aggregate(history, ('horse_id',), 540)
    prior_mean = np.column_stack((np.full(len(history), .46), 1 / starters, 3 / starters, np.full(len(history), .89)))
    skill = (past[:, :4] + 4 * prior_mean) / (past[:, -1, None] + 4)
    sizes = v1.ranking.race.sizes_from_ids(history.race_id.to_numpy())
    heads = np.r_[0, sizes.cumsum()[:-1]]
    field = np.repeat(np.arange(len(sizes)), sizes)
    # Credit people for performance above the relative quality of their mount and field.
    residual = observed - skill
    residual -= (np.add.reduceat(residual, heads, axis=0) / sizes[:, None])[field]
    # A separate, uncentered completion residual retains signal from abnormal stops.
    residual = np.column_stack((residual, observed[:, -1] - skill[:, -1], np.ones(len(observed))))
    race_days = _date(history)
    experience = np.zeros(len(history), dtype=int)
    for positions in history.groupby('horse_id', sort=False).indices.values():
        experience[positions] = np.searchsorted(race_days[positions], race_days[positions] - LAG, side='right')
    return Book(_contexts(history, experience <= 1), residual)


def _design(panel, book, context, half_life):
    def shrink(keys, prior, parent=0.):
        counts = book.aggregate(context, keys, half_life)
        positive = counts[:, -1, None]
        return (counts[:, :-1] + prior * parent) / (positive + prior), np.log1p(positive)[:, 0]

    rider, trainer = ('jockey_id',), ('trainer_id',)
    j, nj = shrink(rider, 10.)
    t, nt = shrink(trainer, 14.)
    jt, njt = shrink((*rider, *trainer), 8., (j + t) / 2)
    hj, nhj = shrink(('horse_id', *rider), 4., j)
    ht, nht = shrink(('horse_id', *trainer), 5., t)
    jv, _ = shrink((*rider, 'venue_code'), 8., j)
    tv, _ = shrink((*trainer, 'venue_code'), 10., t)
    jd, _ = shrink((*rider, 'distance_band'), 8., j)
    td, _ = shrink((*trainer, 'distance_band'), 10., t)
    jn, _ = shrink((*rider, 'novice'), 8., j)
    tn, _ = shrink((*trainer, 'novice'), 10., t)
    novice = context.novice.to_numpy(float)
    strength = np.log(np.maximum(panel.sizes[panel.races] * panel.p[:, 0], 1e-8)).clip(-3, 3.)
    carried = panel.p[:, 2] - panel.p[:, 0]
    groups = {
        'rider_ability': np.column_stack((j, nj)),
        'trainer_ability': np.column_stack((t, nt)),
        'stable_rider_pair': np.column_stack((jt - (j + t) / 2, njt)),
        'mount_rider_pair': np.column_stack((hj - j, nhj)),
        'horse_trainer_pair': np.column_stack((ht - t, nht)),
        'course_specialization': np.column_stack((jv - j, tv - t)),
        'travel_distance': np.column_stack((jd - j, td - t)),
        'new_hurdler_support': np.column_stack((jn - j, tn - t, j * novice[:, None], t * novice[:, None])),
        'observed_partner_change': np.column_stack((j * (nhj == 0)[:, None], t * (nht == 0)[:, None],
                                                     hj - j, ht - t, nhj == 0, nht == 0)),
        'top_mass_interaction': np.column_stack((j * strength[:, None], t * strength[:, None],
                                                (jt - (j + t) / 2) * carried[:, None])),
    }
    groups['combined'] = np.column_stack([groups[k] for k in FAMILIES[:-1]])
    return {k: ref.adjustment._scale(v, panel) for k, v in groups.items()}


def _context(rows, archived):
    frame = rows[KEYS + ['jump_starts']].merge(
        archived[KEYS + CONTEXT], on=KEYS, how='left', validate='one_to_one', sort=False,
    )
    pd.testing.assert_frame_equal(frame[KEYS], rows[KEYS], check_exact=True)
    common.require(frame.distance.notna().all() and frame.venue_code.notna().all(), 'OBSTACLE_CONNECTION_TARGET_KEYS')
    return _contexts(frame, frame.jump_starts.fillna(0).le(1))


def _read(path, key, pins):
    return ref._read_input(path, key, pins)


def _parquet(path, expected, pins):
    return pd.read_parquet(old.replay._hashed(path, expected, pins))


def _release(pins):
    path = champion.release_path(ROOT)
    anchor = _read(path, 'release_sha', pins)
    active_path = champion.serving.obstacle_form_activation_path(ROOT)
    active = _read(active_path, 'active_sha', pins)
    active_at = date.fromisoformat(active['effective_date'])
    common.require(champion.serving.obstacle_release_for(ROOT, active_at, now=datetime.now(UTC)) == active
                   and anchor['release_sha'] == active['release_sha']
                   and anchor['target_market_prices_used'] is False, 'OBSTACLE_V4_CONNECTION_RELEASE')
    parent, coeff, (idm_manifest, clock_coeff, clock_history) = champion.verify_release(ROOT, anchor)
    evaluation = _read(path.with_name('evaluation.json'), 'evaluation_sha', pins)
    research_root = ref.ROOT / champion.STUDY
    published = _read(research_root / 'report.json', 'report_sha', pins)
    common.require(evaluation['evaluation_sha'] == anchor['evaluation_sha']
                   and published['report_sha'] == evaluation['research_sha']
                   and published['best_2023'] == anchor['recipe'] == champion.RULE,
                   'OBSTACLE_V4_CONNECTION_ORIGINAL_SELECTION')
    base, _, evidence, dataset = ref._paths(pins)
    checked, c7, idm = v2.verify_release(ROOT, idm_manifest)
    common.require(checked == base and parent['base_release_sha'] == base['release_sha'], 'OBSTACLE_V4_CONNECTION_BASE')
    return anchor, evaluation, published, base, dataset, evidence, (c7, idm, clock_coeff, clock_history, coeff)


def _new_score(panel, trial, p, frame):
    out = v1._quality(frame, p, {'v4': panel.p})
    out['delta'] = {m: out['metrics']['candidate'][m] - out['metrics']['v4'][m] for m in METRICS}
    out['rule'] = trial
    candidate = ref.probe.accuracy._events(panel.rows, p, panel.labels)
    pa = panel.base
    out['leave_one_day_improves_all_three'] = sum(
        all(np.sum((candidate[m][0] - pa[m][0])[panel.days != day]) < 0 for m in METRICS)
        for day in np.unique(panel.days)
    )
    return out


def _forecasts(panel, designs, price_free_fit, rules, guards):
    cached = {}
    for rule in rules:
        identity = common.digest(rule)
        k = rule['family'], rule['half_life'], rule['penalty']
        if k not in cached:
            cached[k] = panel._balanced(designs[k[1]][k[0]] @ price_free_fit[k])
        p = np.where(guards[:, None], panel.p + rule['share'] * (cached[k] - panel.p), panel.p)
        panel.check(p)
        yield identity, p


def _archived_panel(frame, anchor_values, columns, reference, expected, guard):
    match = frame.merge(anchor_values, on=KEYS, how='left', validate='one_to_one', sort=False)
    common.require(len(match) == len(anchor_values) and match[columns].notna().all().all(), 'OBSTACLE_V4_CONNECTION_ARCHIVE_KEYS')
    values = match[columns].to_numpy(float)
    scores = study._outcome(frame, values)
    np.testing.assert_allclose([scores[m] for m in METRICS], [expected[m] for m in METRICS], rtol=0, atol=1e-12)
    common.require(len(frame) == reference['runners'] and frame.race_id.nunique() == reference['races'],
                   'OBSTACLE_V4_CONNECTION_ARCHIVE_COVERAGE')
    return ref._panel(frame, values), match[guard].isin(['']).to_numpy(bool)


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    anchor, evaluation, published, base, dataset, evidence, coefficients = _release(pins)
    c7, idm, clock_coeff, clocks, form_coeff = coefficients
    files = ref.ROOT / champion.STUDY
    historical_path = v1._manifest_file(ref.DATA, dataset, 'history.parquet')
    history = pd.read_parquet(historical_path, columns=[*study.HISTORY_COLUMNS, *PEOPLE])
    pins[str(historical_path)] = common.file_sha(historical_path)
    hurdle_history = history.loc[history.track_code.eq(3)].copy()
    official = _mount_adjusted(hurdle_history)
    pre_race = cards._historical_cards(dataset)
    rows, _ = v1._dataset_rows(ref.DATA, dataset)
    historical, _ = old.shared.verified_cards(dataset, pins)
    rows = old.shared.attach(old.shared.attach(rows, historical), old._comparison_cards(dataset, pins))
    head_columns = [f'{champion.RULE[:12]}_{x}' for x in HEADS]
    score_file = _parquet(files / 'recent_pooled-predictions.parquet', published['prediction_files']['recent_pooled'], pins)
    archived_scores = score_file[KEYS + ['v3_fallback'] + head_columns]
    original_path = champion.release_path(ROOT).with_name('morning-predictions.parquet')
    published_morning = _parquet(original_path, anchor['files'][original_path.name], pins)
    study_morning = _parquet(files / 'morning-predictions.parquet', published['prediction_files']['morning'], pins)
    pd.testing.assert_frame_equal(study_morning[KEYS], published_morning[KEYS], check_exact=True)
    np.testing.assert_allclose(study_morning[head_columns].to_numpy(), published_morning[[f'candidate_{x}' for x in HEADS]],
                               rtol=0, atol=1e-12)
    morning_manifest = dataset['original_morning_manifest']
    signed = old.replay._hashed(Path(morning_manifest['path']), morning_manifest['sha256'], pins)
    morning_manifest = study.adoption.publisher.rank._manifest(signed, 'jrdb-morning-dataset-v1')
    settlements, supplement = old.replay._outcomes(dataset, pins)
    common.require(supplement['manifest_sha'] == published['settlement_sha'], 'OBSTACLE_V4_CONNECTION_SETTLEMENT')
    morning_rows = pd.read_parquet(v1._manifest_file(ref.DATA, dataset, 'morning-features.parquet'))
    morning_rows = morning_rows.sort_values(['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
    morning_rows = morning_rows.merge(settlements, on=KEYS, validate='one_to_one', sort=False)
    common.require(morning_rows.training_eligible.all(), 'OBSTACLE_V4_CONNECTION_MORNING_OUTCOME')
    actual_cards, chosen_days, availabilities = [], {}, {}
    dates = sorted(published_morning.race_date.unique())
    raw = study.adoption._morning_raw(morning_manifest, dates)
    for stamp in dates:
        day = date.fromisoformat(stamp)
        cutoff = datetime.fromisoformat(morning_manifest['days'][stamp]['cutoff'])
        file_list = v1.inputs._recent_members(ROOT, day - timedelta(days=LAG), cutoff)
        availabilities[stamp] = [v1.inputs.morning.reference(m) for m in file_list]
        ref_time = evaluation['saved_morning_cutoffs'][stamp]
        common.require(cutoff.isoformat() == ref_time['cutoff'] and availabilities[stamp] == ref_time['recent_formal_sed']
                       and datetime.fromisoformat(dataset['archive_ready_at']) <= cutoff,
                       'OBSTACLE_V4_CONNECTION_CUTOFF')
        card = study.adoption.publisher.morning.build_features(day, raw[stamp], cutoff)
        card = card.loc[card.track_code.eq(3) & card.entry_status.eq('started')].sort_values(
            ['race_date', 'race_id', 'horse_number'], kind='stable').reset_index(drop=True)
        expect = published_morning.loc[published_morning.race_date.eq(stamp)].reset_index(drop=True)
        pd.testing.assert_frame_equal(card[KEYS], expect[KEYS], check_exact=True)
        values, proof = champion.predict(ROOT, anchor, card, day, cutoff)
        common.require(not proof['fallback_races'], 'OBSTACLE_V4_CONNECTION_MORNING_FALLBACK')
        np.testing.assert_array_equal(values, expect[[f'candidate_{x}' for x in HEADS]].to_numpy())
        actual_cards.append(card[KEYS + CONTEXT])
        decks = [v1.inputs._history_frame(v1.inputs.sed_history(member)) for member in file_list]
        chosen_days[stamp] = (None if not decks else _mount_adjusted(pd.concat([
            hurdle_history, *(d.loc[d.track_code.eq(3), hurdle_history.columns] for d in decks),
        ], ignore_index=True)))
    pre_race_morning = pd.concat(actual_cards, ignore_index=True)
    pd.testing.assert_frame_equal(pre_race_morning[KEYS], morning_rows[KEYS], check_exact=True)
    saved_values = published_morning[[f'candidate_{x}' for x in HEADS]].to_numpy()
    saved_anchor = ref._panel(morning_rows, saved_values)
    np.testing.assert_allclose(list(study._outcome(morning_rows, saved_values).values()),
                               [evaluation['holdouts']['morning']['metrics']['candidate'][m] for m in METRICS],
                               atol=1e-12, rtol=0)
    print('Checked v4 production morning parity for 6 races / 65 runners', flush=True)

    learn = rows.loc[rows.race_date.str[:4].isin([str(y) for y in (*FIT, 2023)])]
    archived_clocks = champion.clock.project(learn, clocks)
    ratings = study._opponent_strength(history, pd.Index(learn.horse_id.unique()))
    periods = {}
    for year in (*FIT, 2023):
        frame, p, _ = ref._historical(rows, base, evidence, year)
        pick = learn.race_date.str.startswith(str(year))
        pd.testing.assert_frame_equal(frame[KEYS], learn.loc[pick, KEYS].reset_index(drop=True), check_exact=True)
        fold = old.Fold(frame, p, archived_clocks[pick], np.zeros((len(frame), 8)))
        active = study._clock_baseline(fold, (c7, idm), clock_coeff)
        frame = frame.assign(venue_code=frame.venue)
        active_design = study._form(ratings, frame, clocks)
        before = ref._panel(frame, active.probabilities)
        candidate = before._balanced(study._design(before, active_design)[champion.RECIPE['family']] @ form_coeff)
        good = active.rows.v3_fallback.eq('').to_numpy(bool) & np.isfinite(
            frame[[*v3.KYI, 'idm', 'distance', 'venue', 'jump_starts']].to_numpy(float, na_value=np.nan),
        ).all(axis=1)
        # Incumbent V4 field guard is atomic across the runner roster.
        good = (np.add.reduceat(good, before.starts) == before.sizes)[before.races]
        release_p = np.where(good[:, None], before.p + champion.RECIPE['share'] * (candidate - before.p), before.p)
        periods[str(year)] = (ref._panel(frame, release_p), _context(frame, pre_race), good)
        print(f'Built chronological v4 development base {year} ({len(before.sizes)} races)', flush=True)

    for name in (*map(str, CHECK), 'recent_pooled'):
        selection = rows.race_date.str[:4].isin(list(map(str, CHECK))) if name == 'recent_pooled' else rows.race_date.str.startswith(name)
        frame = rows.loc[selection].reset_index(drop=True)
        chosen = archived_scores if name == 'recent_pooled' else archived_scores.loc[archived_scores.race_date.str.startswith(name)]
        anchor_metrics = evaluation['holdouts'][name]
        panel, guard = _archived_panel(frame, chosen, head_columns, anchor_metrics,
                                       anchor_metrics['metrics']['candidate'], 'v3_fallback')
        periods[name] = panel, _context(frame, pre_race), guard
    periods['morning'] = saved_anchor, _context(morning_rows, pre_race_morning), np.ones(len(morning_rows), bool)

    rules = [{'family': family, 'half_life': days, 'penalty': penalty, 'share': share}
             for family, days, penalty, share in product(FAMILIES, HALF_LIVES, PENALTIES, SHARES)]
    registered = common.seal({
        'v4_release_sha': anchor['release_sha'], 'v4_evaluation_sha': evaluation['evaluation_sha'],
        'v4_effective_date': _read(champion.serving.obstacle_form_activation_path(ROOT), 'active_sha', pins)['effective_date'],
        'sources': pins, 'formal_history_lag_days': LAG, 'fit_years': list(FIT), 'selection_year': 2023,
        'holdout_years': list(CHECK), 'same_day_odds_used': False, 'morning_repeat_from_prior_research': True,
        'rules': rules,
    }, 'registration_sha')
    store.write_json('registration.json', registered)

    train = [periods[str(y)] for y in FIT]
    train_panel = ref._panel(pd.concat([p.rows for p, _, _ in train], ignore_index=True), np.concatenate([p.p for p, _, _ in train]))
    train_context = pd.concat([c for _, c, _ in train], ignore_index=True)
    train_weights = np.concatenate([keep for _, _, keep in train]) / train_panel.sizes[train_panel.races]
    train_weights *= 1 + .5 * train_panel.p[:, 2]
    designs = {days: _design(train_panel, official, train_context, days) for days in HALF_LIVES}
    models = {(k, days, pen): ref.adjustment._fit(train_panel, designs[days][k], train_weights, pen)
              for k, days, pen in product(FAMILIES, HALF_LIVES, PENALTIES)}

    def board(name, candidates):
        panel, target, gate = periods[name]
        if name == 'morning':
            prepared = {}
            for half in HALF_LIVES:
                parts = []
                for stamp, mask in panel.rows.groupby('race_date', sort=True).indices.items():
                    piece = ref._panel(panel.rows.iloc[mask].reset_index(drop=True), panel.p[mask])
                    parts.append(_design(piece, chosen_days[stamp] or official, target.iloc[mask].reset_index(drop=True), half))
                prepared[half] = {k: np.concatenate([part[k] for part in parts]) for k in FAMILIES}
        else:
            prepared = {half: _design(panel, official, target, half) for half in HALF_LIVES}
        return dict(_forecasts(panel, prepared, models, candidates, gate))

    dev_panel, _, _ = periods['2023']
    dev_base = study._outcome(dev_panel.rows, dev_panel.p)
    development = {k: study._outcome(dev_panel.rows, values) for k, values in board('2023', rules).items()}

    def order(rule):
        key = common.digest(rule)
        delta = [development[key][m] / dev_base[m] - 1 for m in METRICS]
        return max(delta), sum(delta), key

    chosen = sorted([min((r for r in rules if r['family'] == k), key=order) for k in FAMILIES], key=order)
    first = common.digest(chosen[0])
    selected = common.seal({'registration_sha': registered['registration_sha'], 'best': first, 'rules': chosen,
                            'development_base': dev_base, 'development': development}, 'selection_sha')
    store.write_json('selection.json', selected)
    print(f'Frozen {len(chosen)} ideas from {len(rules)} development variants; {chosen[0]["family"]} won', flush=True)
    reports = {}
    prediction_files = {}
    for name in (*map(str, CHECK), 'recent_pooled', 'morning'):
        panel, _, gate = periods[name]
        probs = board(name, chosen)
        if name in ('recent_pooled', 'morning'):
            cards_out = panel.rows[KEYS + ['win', 'top2', 'top3', 'place', 'place_training_eligible']].copy()
            cards_out['incumbent_guard'] = gate
            arrays = {'v4': panel.p, **{key[:12]: p for key, p in probs.items()}}
            cards_out = cards_out.assign(**{f'{prefix}_{h}': p[:, i] for prefix, p in arrays.items() for i, h in enumerate(HEADS)})
            path = store.write_parquet(f'{name}-predictions.parquet', cards_out)
            prediction_files[name] = common.file_sha(path)
        reports[name] = {common.digest(r): _new_score(panel, r, probs[common.digest(r)], panel.rows) for r in chosen}
    all_positive = [k for k in reports['morning'] if all(all(r[k]['delta'][m] < 0 for m in METRICS) for r in reports.values())]
    result = store.write_json('report.json', common.seal({
        'v4_release_sha': anchor['release_sha'], 'same_day_odds_used': False, 'registered_rules': len(rules),
        'frozen_rules': len(chosen), 'selection_sha': selected['selection_sha'], 'best_2023': first,
        'pass_all_periods': all_positive, 'reports': reports, 'prediction_files': prediction_files,
        'morning_v4_bit_exact': True, 'archived_v4_metrics_parity': True, 'morning_formal_sources': availabilities,
        'limitations': ['Archived current cards are reconstructed from signed JRDB originals; captured mornings are replayed at actual receipt cutoffs.',
                        'The saved 6 races and recent historical fields have been used in earlier model studies.',
                        'Fit years may overlap the released v4 fit, and selection is frozen from 2023 before the untouched-by-this-search outcome checks.',
                        'The signed earlier v4 analog requires older refits and is excluded from challenger confirmation.'],
    }, 'report_sha'))
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
