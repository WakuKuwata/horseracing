"""Retrospective probability changes, fit on 2021–23 out-of-fold predictions only."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit

from horseracing_training.jrdb_feature_cycle179.records import identity_sha
from scripts.jrdb_feature_probe181.evaluate import FIELDS, ensemble, fields
from scripts.jrdb_feature_probe185.evaluate import compare, top1
from scripts.jrdb_loop_probe197 import evaluate as saved
from scripts.jrdb_loop_probe197.fit import out_dir
from scripts.jrdb_production187 import past_io as io

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FOCUS = {
    'parent_weight': 'Fixed weight of conditional S+K parent, bounded [0,1], fit by NLL.',
    'raw_logit': 'Raw horse probability sigmoid(a + b*logit(p)), a in [-0.25,0.25], b in [0.75,1.25], fit by horse Logloss.',
    'market_gap': 'Scale each race log(p/market) by 1+g, g in [-0.5,0.5], retain original race probability mass, fit by NLL.',
    'opp_mix': 'Fixed mix of stored S+K and OPP against S+K, OPP weight bounded [0,0.5], fit by NLL.',
}


def load_stage(stage):
    counts = saved.STAGES[stage]
    stages = []
    for year in counts['years']:
        ids = list(range(1, counts['seeds'] + 1))
        baseline, _, binary = saved.year_frames('S+K', year, len(ids))
        parent = ensemble([pd.read_parquet(out_dir('S+K', year, s) / 'predictions.parquet') for s in ids], ids)
        assert all(baseline[FIELDS].equals(frame[FIELDS]) for frame in (binary, parent))
        assert np.max(np.abs(baseline.p_raw - 0.5 * (binary.p_raw + parent.p_raw))) <= 1e-12
        stages.append(baseline.assign(p112=binary.p_raw, psk=parent.p_raw))
    frame = pd.concat(stages, ignore_index=True).sort_values(['race_id', 'horse_number']).reset_index(drop=True)
    path = ROOT / f'artifacts/jrdb-clr-probe192/training/evaluation/{stage}'
    quality = io.read(path / 'report.json')
    target = path / 'OPP-ensemble.parquet'
    assert quality['ensemble_files'][f'evaluation/{stage}/{target.name}'] == io.file_sha(target)
    opp = fields(pd.read_parquet(target))
    frame = frame.merge(opp[FIELDS + ['p_raw']].rename(columns={'p_raw': 'opp'}), on=FIELDS,
                        validate='one_to_one', how='left', sort=False)
    assert frame.opp.notna().all()
    return frame


class RaceBlock:
    def __init__(self, frame):
        rids = frame.race_id.to_numpy()
        self.first = np.r_[0, np.flatnonzero(rids[1:] != rids[:-1]) + 1]
        assert len(self.first) == frame.race_id.nunique()
        self.sizes = np.diff(np.r_[self.first, len(rids)])
        self.won = frame.won.to_numpy() == 1

    def sum(self, values):
        return np.add.reduceat(np.asarray(values, dtype=float), self.first)

    def nll(self, probability):
        return float((np.log(self.sum(probability)) - np.log(probability[self.won])).mean())

    def market_gap(self, probability, odds, exponent):
        p = np.asarray(probability, dtype=float)
        q = 1 / np.asarray(odds, dtype=float)
        log_value = (1 + exponent) * np.log(p) - exponent * np.log(q)
        h = np.exp(log_value - np.repeat(np.maximum.reduceat(log_value, self.first), self.sizes))
        scaled = h * np.repeat(self.sum(p) / self.sum(h), self.sizes)
        changed = np.maximum.reduceat(scaled, self.first) <= 1
        return np.where(np.repeat(changed, self.sizes), scaled, p), int((~changed).sum())


def select_parameters(frame):
    block = RaceBlock(frame)
    p, q = frame.p_raw.to_numpy(), frame.odds.to_numpy()
    y = block.won.astype(float)
    logits = logit(np.clip(p, 1e-15, 1 - 1e-15))
    raw = minimize(lambda z: float(np.mean(np.logaddexp(0, z[0] + z[1]*logits) - y * (z[0] + z[1]*logits))),
                   np.array([0., 1.]), bounds=[(-.25, .25), (.75, 1.25)], method='L-BFGS-B',
                   options={'ftol': 1e-13, 'gtol': 1e-9})
    assert raw.success

    def scalar(func, bounds):
        result = minimize_scalar(func, bounds=bounds, method='bounded', options={'xatol': 1e-10})
        assert result.success
        # The bounded optimizer reports a point just inside a boundary.
        return min((*bounds, float(result.x)), key=func)

    return {
        'parent_weight': [scalar(lambda t: block.nll((1-t)*frame.p112 + t*frame.psk), (0., 1.))],
        'raw_logit': raw.x.tolist(),
        'market_gap': [scalar(lambda g: block.nll(block.market_gap(p, q, g)[0]), (-.5, .5))],
        'opp_mix': [scalar(lambda t: block.nll((1-t)*p + t*frame.opp), (0., .5))],
    }


def outputs(frame, params):
    p = frame.p_raw.to_numpy()
    a, b = params['raw_logit']
    w, g, v = (params[key][0] for key in ('parent_weight', 'market_gap', 'opp_mix'))
    gap, fallback = RaceBlock(frame).market_gap(p, frame.odds, g)
    candidates = {
        'parent_weight': ((1-w)*frame.p112 + w*frame.psk, 0),
        'raw_logit': (expit(a + b*logit(np.clip(p, 1e-15, 1 - 1e-15))), 0),
        'market_gap': (gap, fallback),
    }
    if 'opp' in frame:
        candidates['opp_mix'] = ((1-v)*p + v*frame.opp, 0)
    return candidates


def scores(frame, params, *, bootstrap):
    reports = {}
    for name, (values, fallback) in outputs(frame, params).items():
        target = frame.assign(p_raw=values)
        result = compare(target, frame, bootstrap=bootstrap)
        reports[name] = {
            k: result[k] for k in ('candidate', 'control', 'delta_nll', 'ci_low', 'ci_high', 'raw_quality_pass')
        }
        reports[name].update(fallback_races=fallback, top1_candidate=top1(target)['correct'], top1_control=top1(frame)['correct'])
    return reports


def write_report(name, report):
    report['report_sha'] = identity_sha(report)
    return io.write(OUT / name, report, immutable=True)


def main():
    # Freeze the research recipe before any outcomes of this follow-up are inspected.
    write_report('registration.json', {
        'source': '197 and 192 archived out-of-fold ensembles', 'fit_period': '2021–2023',
        'test_periods': ['2024–2025', '2026 through 11/08'], 'candidates': FOCUS,
        'date_bootstrap': {'confidence': .99, 'resamples': 20000},
        'claim_requires': 'Both pooled CI upper bounds <0 and raw quality vs S+K in all 3 held-back years.',
        'evaluation_years_already_read_in_related_research': True,
    })
    fit = load_stage('screen')
    params = select_parameters(fit)
    result = {'observed_at': dt.datetime.now(dt.UTC).isoformat(), 'parameters': params,
              'fit_races': int(fit.race_id.nunique()), 'new_lightgbm_fits': 0, 'production_writes': 0,
              'historical_point_in_time_proven': False, 'uses_retrospective_final_odds': True,
              'multiplicity_adjusted': False, 'stages': {}}
    for stage in ('confirm', 'final'):
        frame = load_stage(stage)
        overall = scores(frame, params, bootstrap=True)
        baseline = io.read(ROOT / f'artifacts/jrdb-loop-probe197/evaluation/{stage}-S+K.json')['arms']['S+K']['pooled']
        got = next(iter(overall.values()))['control']
        assert abs(got['winner_nll'] - baseline['nll']) <= 1e-12
        yearly = {str(y): scores(part, params, bootstrap=False) for y, part in frame.groupby(frame.race_date.dt.year)}
        result['stages'][stage] = {'pooled': overall, 'yearly': yearly}
    result['supported'] = [name for name in FOCUS if all(
        item['pooled'][name]['ci_high'] < 0
        and all(values[name]['raw_quality_pass'] for values in item['yearly'].values())
        for item in result['stages'].values())]
    path = write_report('report.json', result)
    print(path, params, 'supported:', result['supported'])
    for stage, metrics in result['stages'].items():
        for key, values in metrics['pooled'].items():
            print(stage, key, *(round(values[k], 8) for k in ('delta_nll', 'ci_low', 'ci_high')), values['raw_quality_pass'])


if __name__ == '__main__':
    main()
