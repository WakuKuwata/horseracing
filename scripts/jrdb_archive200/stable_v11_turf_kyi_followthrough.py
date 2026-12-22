"""Validate cutoff-safe KYI preparation and vintage portability against turf v11."""
from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from horseracing_training.jrdb_feature_cycle179.store import ArtifactStore
from threadpoolctl import threadpool_limits

from . import stable_v10_turf_kyi_connections as old
from . import stable_v7_dirt_transfer_replay as vintage2022
from . import stable_v7_probability_candidates_older as vintage

p, common, keys, heads, metrics = old.p, old.common, old.keys, old.heads, old.metrics
root, live, history, serving = old.root, old.live, old.history, old.serving
CENTS = ('kyi_vs_v10', 'disagreement_by_rest', 'freshness_confirmation', 'recovery_and_class',
         'stamina_and_rhythm', 'signal_context', 'upper_head_differences', 'paired_robustness',
         'history_support', 'multisignal')
SCOPES = ('all', 'short', 'middle', 'long', 'sparse_form', 'full_kyi', 'open_win')
PENALTIES, SHARES = (.025, .10, .30), (.25, .50, .75)
YEARS = ('2024', '2025', '2026', 'morning')
OLDER = ('2020', '2021', '2022')
PARENT = p.ROOT / 'stable-v10-turf-kyi-connections-20261202-v1'
FIELDS = list(dict.fromkeys([*history.CARD, 'form_surface_starts', 'form_surface_top3_mean3', 'form_finish_frac_mean3']))


def _attach(panel, cards, indices):
    frame = panel.rows[keys].merge(cards, on=keys, validate='one_to_one', how='left')
    frame = frame.merge(indices.assign(available=True), on=keys, validate='one_to_one', how='left')
    common.require(frame.track_code.eq(1).all() and frame.available.notna().all(), 'V11_TURF_CARD_ALIGNMENT')
    np.testing.assert_array_equal(frame[keys].to_numpy(object), panel.rows[keys].to_numpy(object))
    return frame


def _kyi(year, pins):
    path = old.kyi.LONG
    manifest = live.publisher.rank._manifest(path, 'jrdb-long-dataset-v1')
    pins[str(path)] = common.file_sha(path)
    ref = manifest['years'][year]['files']['comparison']
    source = path.parent / ref['path']
    sha = common.file_sha(source)
    common.require(sha == ref['sha256'] and set(old.KYI).issubset(manifest['comparison_only']), 'V11_TURF_KYI_PIN')
    pins[str(source)] = sha
    return pd.read_parquet(source, columns=[*keys, *old.KYI])


def _challenger(panel, card):
    def raw(*cols):
        return card[list(cols)].to_numpy(float, na_value=np.nan)

    def scale(*values):
        return old.normalize(pd.DataFrame(np.column_stack(values)), panel)

    kyi = raw(*old.KYI)
    known = np.isfinite(kyi).all(axis=1)
    stable, train = scale(kyi).T
    workout = scale(raw('workout_relative_index', 'workout_relative_finish', 'workout_fresh_index'))
    recent = scale(raw('form_surface_top3_mean3', 'form_finish_frac_mean3'))
    experience = np.nan_to_num(raw('form_surface_starts')[:, 0], nan=0.)
    rest_days = np.nan_to_num(raw('previous_days_ago')[:, 0], nan=35.)
    rest = np.clip((rest_days - 28.) / 90., -.4, 1.8)
    fresh = (rest_days <= 35).astype(float)
    long_break = (rest_days >= 90).astype(float)
    young = raw('age')[:, 0] <= 3
    novice = card.joken_code.str.strip().isin(('A1', 'A2', 'A3')).to_numpy(bool)
    rating = scale(np.log(np.maximum(panel.p[:, :1], 1e-12)))[:, 0]
    stamina = scale(panel.p[:, 2] - panel.p[:, 1])[:, 0]
    second = scale(panel.p[:, 1] - panel.p[:, 0])[:, 0]
    share2 = scale(panel.p[:, 0] / np.maximum(panel.p[:, 1], 1e-12))[:, 0]
    support = experience / (experience + 4.)
    disagreement = stable - train
    base = scale(stable, train, disagreement, stable*rating, train*stamina, stable*recent[:, 1], train*recent[:, 0])
    interaction = scale(stable, train, disagreement*rest, train*long_break, stable*fresh,
                        workout[:, 0]*rest, train*workout[:, 0]*long_break)
    confirmation = scale(stable, train, train-workout[:, 0], train*workout[:, 0],
                         stable*workout[:, 2], train*workout[:, 1], (train-workout[:, 0])*rating)
    prep = scale(stable, train, disagreement*novice, train*long_break*novice, stable*long_break*~novice,
                 train*young, stable*rest*rating)
    rhythm = scale(stable, train, train*stamina*rest, stable*stamina*fresh, train*second*workout[:, 1],
                   stable*share2, disagreement*second)
    robust = scale(stable, train, np.abs(disagreement), stable*train, known, known*rating, known*rest)
    known_form = scale(stable, train, stable*support, train*support, train*(1-support)*rest,
                       disagreement*(1-support), train*recent[:, 0]*support)
    design = dict(zip(CENTS, (base, interaction, confirmation, prep, rhythm,
        scale(stable, train, disagreement*rating, train*rating*workout[:, 2], stable*recent[:, 1]*rating),
        scale(stable, train, stable*share2, train*share2, stable*second, train*stamina, train*second),
        robust, known_form, scale(base, interaction, confirmation, prep, rhythm, robust, known_form)), strict=True))
    distance = raw('distance')[panel.starts, 0]
    mid = (distance > 1400) & (distance <= 2000)
    gates = dict(zip(SCOPES, (np.ones(len(distance), bool), distance <= 1400, mid, distance > 2000,
        np.add.reduceat(experience < 3, panel.starts) >= .35*panel.sizes,
        np.add.reduceat(known, panel.starts) == panel.sizes,
        np.maximum.reduceat(panel.p[:, 0], panel.starts) < .28), strict=True))
    return design, gates, int(known.sum())


def _incumbent(panel, x, coef):
    values = panel.p + live.RECIPE['share'] * (panel._balanced(x @ coef) - panel.p)
    panel.check(values)
    return p.Panel(panel.rows.assign(**dict(zip(heads, values.T, strict=True))))


def _outcomes(panel, forecasts, gates, rule, name):
    scope = gates[rule['scope']]
    if not scope.any():
        return {'races': 0, 'delta': None}, {}
    return (old.bound({name: panel}, {name: forecasts}, rule, {name: gates}, by_morning=name == 'morning'),
            history._day_sums(panel, forecasts, scope))


def _locked(report):
    return {k: report['rules'][k] for k in report['pass_all_periods']}


@threadpool_limits.wrap(limits=1)
def run(output):
    store = ArtifactStore(output.resolve())
    pins = {str(Path(__file__)): common.file_sha(Path(__file__))}
    read = lambda path, name: old._sealed(path, name, pins)
    deploy = serving.artifact_root(root) / 'deployment/dirt-opponent-20261202-v1'
    receipt = read(deploy/'receipt.json', 'receipt_sha')
    flight = read(deploy/'preflight.json', 'preflight_sha')
    active = serving.release_for(root, date.fromisoformat(receipt['effective_date']), now=datetime.now(UTC))
    parent = read(live.release_path(root), 'release_sha')
    common.require(receipt['flat'] == active and active['model_version'] == serving.DIRT_OPPONENT_MODEL
                   and active['release_sha'] == flight['release_sha'] and flight['turf_exact_v10']
                   and active['turf_clock_release_sha'] == parent['release_sha'], 'V11_TURF_ROUTE')
    coef, metadata, archive = live.verify_release(root, parent)
    eval10 = read(live.release_path(root).with_name('evaluation.json'), 'evaluation_sha')
    report = read(PARENT/'report.json', 'report_sha')
    previous_selection = read(PARENT/'selection.json', 'selection_sha')
    common.require(report['selection_sha'] == previous_selection['selection_sha']
                   and report['production_release_sha'] == parent['release_sha']
                   and report['same_day_win_or_place_odds_used'] is False, 'V11_TURF_PRIOR_CONFIRMATION')
    recipe = _locked(report)
    historical = p.forecast.dirt.t.HISTORY
    payload = serving.artifact_root(root)/'release/form.parquet'
    file10 = live.release_path(root).with_name('morning-predictions.parquet')
    targets = p.forecast.c.REPLAY.with_name('morning-features.parquet')
    reg10 = read(p.ROOT/live.STUDY/'registration.json', 'registration_sha')
    for f, expected in ((historical, reg10['code_and_input_sha'][str(historical)]),
                         (targets, reg10['code_and_input_sha'][str(targets)]),
                         (payload, archive['files'][payload.name]), (file10, parent['files'][file10.name])):
        common.require(common.file_sha(f) == expected, 'V11_TURF_SOURCE_HASH')
        pins[str(f)] = expected
    cards, saved_cards = (pd.read_parquet(f, columns=[*keys, *FIELDS], filters=[('track_code','==',1)])
                          for f in (historical, targets))
    clocks = history._clock_facts(pd.read_parquet(payload, columns=[*keys,*history.RAW],
                                                 filters=[('track_code','==',1)]), metadata)
    flat = {period: panel for (s,period),panel in p._prepared() if s == 'turf'}
    raw_morning, morning_receipts = old._saved(flat['morning'], pins)
    saved = pd.read_parquet(file10)
    panels, sources, designs, masks, coverage = {}, {}, {}, {}, {}
    all_years = {yr: _kyi(yr, pins) for yr in (*OLDER, '2023', '2024', '2025', '2026')}
    for period, panel in flat.items():
        frame = _attach(panel, saved_cards if period=='morning' else cards,
                        raw_morning[[*keys,*old.KYI]] if period=='morning' else all_years[period])
        if period == 'morning':
            np.testing.assert_array_equal(panel.rows[keys].to_numpy(object),saved[keys].to_numpy(object))
            np.testing.assert_allclose(panel.p,saved[[f'baseline_{m}' for m in heads]],atol=1e-12,rtol=0)
            incumbent=p.Panel(panel.rows.assign(**{m:saved[f'candidate_{m}'].to_numpy() for m in heads}))
        else:
            incumbent=_incumbent(panel, history._design(panel,frame,clocks)[0][live.RECIPE['family']],coef)
        if period in old.PERIODS:
            expected=eval10['holdouts'][period]['candidate']
            for m in metrics:
                n,d=incumbent.base[m]
                common.require(abs(n.sum()/d.sum()-expected[m]) < 1e-12,'V11_TURF_PROBABILITY_PARITY')
        panels[period], sources[period] = incumbent, frame
        designs[period], masks[period], known = _challenger(incumbent,frame)
        coverage[period]={'races':len(incumbent.sizes),'runners':len(incumbent.p),'kyi_both':known}
    mutate = sources['morning'].assign(win_odds=999, place_odds=1.01, popularity=1, ref_win=100, ref_place=20)
    trial, gm, _ = _challenger(panels['morning'], mutate)
    for family in CENTS:
        np.testing.assert_array_equal(trial[family],designs['morning'][family])
    for scope in SCOPES:
        np.testing.assert_array_equal(gm[scope],masks['morning'][scope])
    rules = {common.digest([f,n,s,g]):{'family':f,'penalty':n,'share':s,'scope':g}
             for f,n,s,g in product(CENTS,PENALTIES,SHARES,SCOPES)}
    registration=common.seal({'active_v11_release_sha':active['release_sha'],'turf_numeric_v10_sha':parent['release_sha'],
        'source_sha':pins,'prior_2024_fixed':recipe,'fit':2023,'selection':2024,'rules':rules,
        'saved_kyi_sources':morning_receipts,'same_day_odds_used':False},'registration_sha')
    store.write_json('registration.json',registration)
    fits={(f,n):old.residual._fit(panels['2023'],designs['2023'][f],n) for f,n in product(CENTS,PENALTIES)}
    dev=panels['2024']
    board={}
    for k,q in old._forecast(dev,designs['2024'],masks['2024'],fits,rules):
        gate=masks['2024'][rules[k]['scope']]
        events=p.accuracy._events(dev.rows,q,dev.labels)
        board[k]=[float((events[m][0]-dev.base[m][0])[gate].sum()/dev.base[m][0][gate].sum()) for m in metrics]
    def order(key):
        return max(board[key]),sum(board[key]),key
    choose={k:min((i for i,r in rules.items() if r[label]==k),key=order)
            for label,opts in (('family',CENTS),('scope',SCOPES)) for k in opts}
    retained={k:rules[k] for k in sorted(set(choose.values()))}
    selection=common.seal({'registration_sha':registration['registration_sha'],'groups':choose,'relative':board,
                           'best':min(retained,key=order),'rules':retained},'selection_sha')
    store.write_json('selection.json',selection)
    store.write_json('coefficients.json',{f'{f}/{x}':m.tolist() for (f,x),m in fits.items()})
    print('Verified baseline; frozen',len(retained),'from',len(rules),flush=True)
    reports, paired, records = {}, {}, []
    for period in old.PERIODS:
        panel=panels[period]
        for k,q in old._forecast(panel,designs[period],masks[period],fits,retained):
            doc,pair=_outcomes(panel,q,masks[period],retained[k],period)
            reports.setdefault(k,{})[period]=doc
            paired.setdefault(k,{})[period]=pair
            if period=='morning':
                values={f'{tag}_{h}':x[:,i] for tag,x in (('v11',panel.p),('candidate',q)) for i,h in enumerate(heads)}
                records.append(panel.rows[keys].assign(candidate=k,applied=masks[period][retained[k]['scope']][panel.races],**values))
    pf=store.write_json('paired-days.json',paired)
    vf=store.write_parquet('morning-vectors.parquet',pd.concat(records,ignore_index=True))
    qualifies=[k for k,r in reports.items() if all(r[s]['delta'] is not None and max(r[s]['delta'].values())<0 for s in old.PERIODS)]
    _ = store.write_json('report.json',common.seal({'active_v11_release_sha':active['release_sha'],'selection_sha':selection['selection_sha'],
        'rules_screened':len(rules),'rules_fixed':len(retained),'rules':retained,'results':reports,'coverage':coverage,
        'passes_every_period':qualifies,'same_day_odds_used':False,'market_mutation_invariant':True,
        'paired_days_sha':common.file_sha(pf),'morning_vectors_sha':common.file_sha(vf)},'report_sha'))
    analog, details, days = _older(cards,clocks,all_years,recipe,pins)
    return store.write_json('older-2021-2022.json',common.seal({'results':details,'paired_days':days,'vintage':analog,
                'source_sha':pins,'current_release_sha':active['release_sha'],'fixed_prior_selection_sha':report['selection_sha'],
                'same_day_odds_used':False,'method':'Both the parent clock recipe and KYI correction are refit in each preceding year. Vintage v7 inputs; the current registered coefficients are never applied backwards.'},'report_sha'))


def _older(cards, clocks, all_years, recipe, pins):
    old_panel, reports, archive_sha = vintage._older_panels()
    p22 = vintage2022.VINTAGE
    manifest = old._sealed(p22/'report.json', 'report_sha', pins)
    vec = p.roi._pinned(p22, manifest, 'turf/forecasts.parquet')
    pins[str(vec)] = common.file_sha(vec)
    panels = {'2020':old_panel['turf','2020'],'2021':old_panel['turf','2021'],'2022':p.Panel(pd.read_parquet(vec))}
    fields = {y:_attach(x,cards,all_years[y]) for y,x in panels.items()}
    design = {y:history._design(x,fields[y],clocks)[0][live.RECIPE['family']] for y,x in panels.items()}
    details, days = {}, {}
    for learn, test in (('2020','2021'),('2021','2022')):
        p0,q0=panels[learn],panels[test]
        common.require((date.fromisoformat(q0.days.min())-date.fromisoformat(p0.days.max())).days>=8,'V11_TURF_OLDER_CUTOFF')
        base_fit=old.residual._fit(p0,design[learn],live.RECIPE['penalty'])
        before,after=_incumbent(p0,design[learn],base_fit),_incumbent(q0,design[test],base_fit)
        shape,_,_=_challenger(before,fields[learn]); x,gates,count=_challenger(after,fields[test])
        # The former consensus rule has its own fixed semantics.
        z=fields[test][list(old.KYI)].to_numpy(float,na_value=np.nan)
        centered=old.normalize(pd.DataFrame(z),after)
        gates['kyi_consensus']=np.add.reduceat(np.isfinite(z).all(axis=1) & (np.abs(centered[:,0]-centered[:,1])<=.6),after.starts)>=.75*after.sizes
        found=old.residual._fit(before,shape['kyi_vs_v10'],.025)
        details[test],days[test]={},{}
        for k,v in old._forecast(after,x,gates,{('kyi_vs_v10',.025):found},recipe):
            result,pair=_outcomes(after,v,gates,recipe[k],test)
            details[test][k]=result|{'rule':recipe[k],'fit_year':learn,'archive_races':len(after.sizes),'kyi_runners':count}
            days[test][k]=pair
        print('Older confirm',test,[(r['rule']['scope'],r['races'],r['delta']) for r in details[test].values()],flush=True)
    return {'older_forecast_reports':reports,'historical_sha':archive_sha,'older_2022_forecast_sha':manifest['report_sha']},details,days


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    print(run(parser.parse_args().output))
