"""Independent training splits, target-free categorical tokens and native invariants."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / 'artifacts/catboost-runtime-20261107'
V = ROOT / 'artifacts/track-variant-20261104'
KEYS = ['race_id', 'horse_id']
YEARS, SEEDS = tuple(range(2019, 2027)), (1, 2, 3)
CB_SHA = '5b0fffd2f3fd9aa3f9bfbf3b1c7e28bd067c475dd8247adce5cfdc50be60b6ec'
LGB_SHA = '50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92'
PRED = ['race_id', 'horse_id', 'horse_number', 'race_date', 'year', 'odds', 'won', 'field_size']
PARAMS = {'iterations': 300, 'learning_rate': .05, 'depth': 6, 'l2_leaf_reg': 10.,
    'loss_function': 'Logloss', 'eval_metric': 'Logloss', 'grow_policy': 'SymmetricTree',
    'boosting_type': 'Plain', 'bootstrap_type': 'Bernoulli', 'subsample': .8, 'rsm': .8,
    'random_strength': 1., 'sampling_frequency': 'PerTreeLevel', 'sampling_unit': 'Object',
    'one_hot_max_size': 255, 'has_time': True, 'border_count': 254, 'nan_mode': 'Min',
    'leaf_estimation_method': 'Newton', 'leaf_estimation_iterations': 10,
    'score_function': 'Cosine', 'boost_from_average': False, 'thread_count': 1,
    'task_type': 'CPU', 'use_best_model': False, 'allow_writing_files': False, 'verbose': False}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def imports():
    doc = read(RUNTIME / 'runtime.json')
    assert doc['status'] == 'PASS' and doc['catboost'] == '1.2.10' and doc['native_sha256'] == CB_SHA
    assert doc['base_distributions_unchanged']
    assert sha(doc['native_path']) == CB_SHA
    sys.path.insert(0, str(RUNTIME / 'site'))
    import catboost
    import lightgbm
    assert catboost.__version__ == '1.2.10' and lightgbm.__version__ == '4.6.0'
    assert sha(lightgbm.basic._LIB._name) == LGB_SHA
    return catboost, lightgbm


def schema():
    reference = read(V / 'fits/year_2026/variant/seed_01/feature_spec.json')
    assert len(reference['features']) == 73 and len(reference['cats']) == 11
    return reference['features'], reference['cats']


def calendar(frame):
    values = pd.to_datetime(frame.race_date, errors='raise')
    assert values.notna().all() and values.dt.tz is None and values.eq(values.dt.normalize()).all()
    return values


def train_slice(frame, year):
    assert year in YEARS + (2018,)
    return frame.loc[calendar(frame).lt(pd.Timestamp(f'{year}-01-01'))].reset_index(drop=True)


def category_maps(train, columns):
    result = {}
    for c in columns:
        values = {}
        for v in train[c]:
            if not pd.isna(v) and str(v) not in values:
                values[str(v)] = len(values)
        assert len(values) + 1 <= 255
        result[c] = values
    return result


def matrix(frame, maps, numeric, categorical):
    result = pd.DataFrame(frame[numeric].to_numpy(np.float32, copy=True), columns=numeric)
    for c in categorical:
        encoded = []
        cache = {str(k): 'C' + str(v) for k, v in maps[c].items()}
        for value in frame[c]:
            encoded.append('M' if pd.isna(value) else cache.get(str(value), 'M'))
        result[c] = encoded
        assert result[c].map(type).eq(str).all()
    assert result.columns.tolist() == numeric + categorical
    return result


def lgb_matrix(frame, maps, numeric, categorical):
    values = [frame[numeric].to_numpy(np.float32, copy=True)]
    for c in categorical:
        encoded = [np.nan if pd.isna(v) else maps[c].get(str(v), np.nan) for v in frame[c]]
        values.append(np.asarray(encoded, np.float32))
    return np.column_stack(values)


def key_sha(frame):
    return hashlib.sha256(frame[KEYS].to_csv(index=False).encode()).hexdigest()


def weight_vector(train, oof):
    required = KEYS + ['p_oof', 'oof_train_through']
    assert not train.duplicated(KEYS).any() and not train[KEYS].isna().any().any()
    assert not oof.duplicated(KEYS).any() and not oof[KEYS].isna().any().any()
    merged = train[KEYS + ['year', 'odds']].merge(oof[required], on=KEYS, how='left', validate='one_to_one', sort=False)
    pd.testing.assert_frame_equal(merged[KEYS], train[KEYS].reset_index(drop=True), check_exact=True)
    available = merged.p_oof.notna()
    assert available.equals(merged.oof_train_through.notna())
    p = merged.loc[available, 'p_oof'].to_numpy(float)
    t = merged.loc[available, 'oof_train_through'].to_numpy(float)
    y = merged.loc[available, 'year'].to_numpy(int)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert np.isfinite(t).all() and (t == np.floor(t)).all() and (t < y).all()
    informative = available.groupby(merged.race_id, sort=False).transform('all').to_numpy(bool)
    weight = np.ones(len(train), dtype=np.float64)
    ev = merged.loc[informative, 'p_oof'].to_numpy(float)*merged.loc[informative, 'odds'].to_numpy(float)
    weight[informative] += np.exp(-.5*((ev-1.2)/.2)**2)
    raw_mean = float(weight[informative].mean()) if informative.any() else 1.
    weight[informative] /= raw_mean
    info = {'recipe': {'center': 1.2, 'width': .2, 'amplitude': 1., 'unavailable': 1.,
        'normalization': 'informative_complete_races_mean_one_neutral_exact_one'},
        'available': int(available.sum()), 'unavailable': int((~available).sum()),
        'informative_rows': int(informative.sum()), 'informative_races': int(merged.loc[informative, 'race_id'].nunique()),
        'neutral_rows': int((~informative).sum()), 'neutral_races': int(merged.loc[~informative, 'race_id'].nunique()),
        'raw_mean': raw_mean, 'mean': float(weight.mean()), 'minimum': float(weight.min()), 'maximum': float(weight.max()),
        'vector_sha256': hashlib.sha256(weight.tobytes()).hexdigest()}
    return weight, info


def predictive_payload(document):
    return {name: document[name] for name in ('oblivious_trees', 'features_info', 'scale_and_bias')}


def no_ctr(document, features, rounds=300):
    assert not document['features_info'].get('ctrs', [])
    assert len(document['oblivious_trees']) == rounds
    assert len(document['features_info'].get('categorical_features', [])) <= 11
    kinds = {}
    for tree in document['oblivious_trees']:
        splits = tree.get('splits') or []
        assert len(splits) <= 6
        for split in splits:
            kind = split['split_type']
            assert kind in ('FloatFeature', 'OneHotFeature'), kind
            kinds[kind] = kinds.get(kind, 0) + 1
    assert document['features_info']['float_features']
    ids = []
    for feature in document['features_info']['float_features'] + document['features_info']['categorical_features']:
        ids.append((feature['flat_feature_index'], feature['feature_id']))
    assert len({i for i, _ in ids}) == len(ids)
    assert all(features[i] == v for i, v in ids)
    return {'tree_count': rounds, 'actual_split_types': kinds, 'ctrs_empty': True}


def normalize(p, ids):
    p = np.asarray(p, float).copy()
    for ix in pd.Series(ids).groupby(np.asarray(ids), sort=False).indices.values():
        p[ix] /= sum(float(x) for x in p[ix])
    return p
