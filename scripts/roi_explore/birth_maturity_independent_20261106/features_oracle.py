"""Independent strict-prior DOB resolution and scalar within-birth-year maturity."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

KEYS = ['race_id', 'horse_id']
EXTRA = ['birth_exact_age_months', 'birth_peer_age_advantage_months']
LAST = 'birth_last_observation_date'
MONTH_DAYS = 30.4375
MAX_AGE_DAYS = 30 * 365.2425


def day(value):
    parsed = pd.Timestamp(value)
    assert not pd.isna(parsed) and parsed.tz is None and parsed == parsed.normalize()
    return parsed.date().toordinal()


def date_value(ordinal):
    return pd.NaT if ordinal is None else pd.Timestamp(date.fromordinal(int(ordinal)))


def event_index(events):
    columns = ['horse_id', 'birth_date', 'first_observed_date']
    assert set(columns).issubset(events)
    assert not events[columns].isna().any().any()
    assert not events.duplicated(['horse_id', 'birth_date']).any()
    result = {}
    for horse, birth, observed in events[columns].itertuples(index=False, name=None):
        assert isinstance(horse, str) and horse
        b, o = day(birth), day(observed)
        assert b < o
        result.setdefault(horse, []).append((o, b))
    for values in result.values():
        values.sort()
    return result


def resolve(values, target):
    eligible = [v for v in values if v[0] < target]
    if not eligible:
        return None, None, None, 'no_prior_valid_DOB'
    first_observed = min(o for o, _ in eligible)
    births = {b for _, b in eligible}
    if len(births) > 1:
        first_birth = min(eligible)[1]
        conflicting = min(o for o, b in eligible if b != first_birth)
        return None, first_observed, conflicting, 'conflicting_prior_DOB'
    birth = next(iter(births))
    if not 0 < target - birth < MAX_AGE_DAYS:
        return None, first_observed, None, 'age_out_of_range'
    return birth, first_observed, None, 'known_prior_DOB'


def build(events, targets):
    assert not targets.columns.duplicated().any() and not targets[KEYS].isna().any().any()
    assert not targets.duplicated(KEYS).any()
    assert all(isinstance(v, str) and v for c in KEYS for v in targets[c])
    index = event_index(events)
    days = [day(v) for v in targets.race_date]
    birth, observed, conflict, reason = [], [], [], []
    # Independent simple list traversal; per-horse inventory has few distinct DOBs.
    for horse, target in zip(targets.horse_id, days):
        b, o, c, r = resolve(index.get(horse, []), target)
        birth.append(b); observed.append(o); conflict.append(c); reason.append(r)
    groups = {}
    for i, race in enumerate(targets.race_id):
        groups.setdefault(race, []).append(i)
    peer_count = np.zeros(len(targets), dtype=np.int64)
    peer_mean = np.full(len(targets), np.nan)
    age = np.full(len(targets), np.nan)
    advantage = np.full(len(targets), np.nan)
    last = [None] * len(targets)
    peer_last = [None] * len(targets)
    for indices in groups.values():
        assert len({days[i] for i in indices}) == 1
        known = [i for i in indices if birth[i] is not None]
        for i in known:
            age[i] = (days[i] - birth[i]) / MONTH_DAYS
            peers = [j for j in known if j != i and date.fromordinal(birth[j]).year == date.fromordinal(birth[i]).year]
            peer_count[i] = len(peers)
            last[i] = observed[i]
            if peers:
                peer_mean[i] = sum(birth[j] - date(1970, 1, 1).toordinal() for j in peers) / len(peers)
                advantage[i] = sum(birth[j] - birth[i] for j in peers) / len(peers) / MONTH_DAYS
                peer_last[i] = max(observed[j] for j in peers)
                last[i] = max(observed[i], peer_last[i])
    graph = targets[KEYS + ['race_date']].reset_index(drop=True).copy()
    graph[EXTRA[0]], graph[EXTRA[1]] = age, advantage
    graph['birth_date'] = pd.to_datetime([date_value(b) for b in birth])
    graph['birth_first_observed_date'] = pd.to_datetime([date_value(o) for o in observed])
    graph['birth_conflict_observed_date'] = pd.to_datetime([date_value(c) for c in conflict])
    graph['birth_reason'] = reason
    graph['birth_peer_count'] = peer_count
    graph['birth_peer_mean_epoch_day'] = peer_mean
    graph['birth_peer_last_source_date'] = pd.to_datetime([date_value(o) for o in peer_last])
    graph[LAST] = pd.to_datetime([date_value(o) for o in last])
    assert all(last[i] is None or last[i] < days[i] for i in range(len(days)))
    return graph


def f32_diagnostic(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    known = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[known].astype(np.float32), b[known].astype(np.float32)
    return {'finite_values': int(known.sum()), 'float32_differing_values': int(np.sum(aa != bb)),
            'float32_maximum_absolute_difference': float(abs(aa - bb).max(initial=0.))}
