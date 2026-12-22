"""Independent synthetic-only checks: no native training or historical scoring."""
from common import OWN, ROOT, sha, write, sources
import copy
import numpy as np
import pandas as pd
from features_oracle import (category_maps, matrix, lgb_matrix, train_slice, weight_vector,
    predictive_payload, no_ctr, normalize, PARAMS)
from metrics_oracle import accuracy, policy_pair, CONTRASTS


def rejects(call):
    try:
        call()
    except (AssertionError, ValueError, TypeError):
        return
    raise AssertionError('Malformed input was not rejected')


def run():
    cases = []
    train = pd.DataFrame({'n': [1., -0., np.nan], 'c': ['B', None, 'A']})
    maps = category_maps(train, ['c'])
    assert maps == {'c': {'B': 0, 'A': 1}}
    cases.append('training_only_observed_category_order')
    target = pd.DataFrame({'n': [1., -0., np.nan], 'c': ['A', 'FUTURE', None]})
    x = matrix(target, maps, ['n'], ['c'])
    assert x.c.tolist() == ['C1', 'M', 'M']
    assert x.n.dtype == np.float32 and x.n.to_numpy().tobytes() == target.n.to_numpy(np.float32).tobytes()
    cases.append('known_Ccode_unknown_missing_M_and_exact_float32_bits')
    baseline = lgb_matrix(target, maps, ['n'], ['c'])
    assert baseline[0, 1] == 1 and np.isnan(baseline[1:, 1]).all()
    assert np.array_equal(x.c.eq('M').to_numpy(), np.isnan(baseline[:, 1]))
    cases.append('baseline_missing_semantics_map_to_M_without_extra_information')
    rejects(lambda: category_maps(pd.DataFrame({'c': [str(i) for i in range(255)]}), ['c']))
    cases.append('more_than_onehot_cardinality_guard_rejects')
    frame = pd.DataFrame({'race_id': ['a','a','b','b','c','c'], 'horse_id': list('abcdef'),
        'race_date': ['2018-12-31']*2+['2019-01-01']*2+['2020-01-01']*2,
        'year': [2018]*2+[2019]*2+[2020]*2, 'odds': [2.,3.]*3,
        'c': ['OLD']*4+['FUTURE']*2, 'won': [True,False]*3})
    past = train_slice(frame, 2020)
    assert len(past) == 4 and past.race_date.max() == '2019-01-01'
    altered = frame.copy()
    altered.loc[altered.year.eq(2020), ['c','won']] = ['CHANGED', False]
    pd.testing.assert_frame_equal(past, train_slice(altered, 2020), check_exact=True)
    cases.append('annual_cutoff_before_maps_future_labels_categories_do_not_change_train')
    oof = pd.DataFrame({'race_id': ['b','b'], 'horse_id': ['c','d'], 'p_oof': [.4,.3], 'oof_train_through': [2018,2018]})
    w, info = weight_vector(past, oof)
    assert (w[:2] == 1).all() and abs(w[2:].mean()-1)<1e-15
    assert info['neutral_rows'] == 2 and info['informative_rows'] == 2
    cases.append('same_recipe_complete_race_normalization_and_neutral_one')
    partial, partial_info = weight_vector(past, oof.iloc[:1])
    assert (partial == 1).all() and partial_info['informative_rows'] == 0
    cases.append('partial_OOF_race_all_neutral')
    rejects(lambda: weight_vector(past, oof.assign(oof_train_through=2019)))
    cases.append('sameyear_OOF_teacher_rejected')
    rejects(lambda: weight_vector(past, oof.assign(p_oof=2.)))
    cases.append('nonprobability_OOF_rejected')
    assert PARAMS['one_hot_max_size'] == 255 and PARAMS['boosting_type'] == 'Plain'
    assert PARAMS['grow_policy'] == 'SymmetricTree' and PARAMS['thread_count'] == 1
    assert PARAMS['iterations'] == 300 and PARAMS['use_best_model'] is False
    cases.append('fixed_target_free_plain_symmetric_300_no_earlystop_recipe')
    names = ['n'] + [f'c{i}' for i in range(11)]
    doc = {'oblivious_trees': [{'splits': [{'split_type':'FloatFeature'}]}],
        'features_info': {'float_features': [{'flat_feature_index':0,'feature_id':'n'}],
            'categorical_features': [{'flat_feature_index':i+1,'feature_id':c} for i,c in enumerate(names[1:])]},
        'scale_and_bias': [1., [0.]], 'model_info': {'timestamp':'FIRST'}}
    no_ctr(doc, names, 1)
    other = copy.deepcopy(doc); other['model_info']['timestamp'] = 'SECOND'
    assert predictive_payload(doc) == predictive_payload(other)
    other['features_info']['float_features'][0]['borders'] = [0.]
    assert predictive_payload(doc) != predictive_payload(other)
    cases.append('AA_predictive_payload_includes_quantization_not_metadata_time')
    bad = copy.deepcopy(doc); bad['features_info']['ctrs'] = [{}]
    rejects(lambda: no_ctr(bad, names, 1))
    bad = copy.deepcopy(doc); bad['oblivious_trees'][0]['splits'][0]['split_type'] = 'OnlineCtr'
    rejects(lambda: no_ctr(bad, names, 1))
    cases.append('actual_CTR_feature_or_split_rejected_but_metadata_names_not_scanned')
    a = np.array([[.8,.4], [.1,.2], [.3,.3]])
    b = np.array([[.6,.1], [.2,.2], [.2,.5]])
    p = .5*(a.mean(axis=0)+b.mean(axis=0))
    final = normalize(p, ['r','r'])
    assert abs(final.sum()-1)<1e-15
    assert not np.array_equal(final, .5*(normalize(a.mean(axis=0), ['r','r'])+normalize(b.mean(axis=0), ['r','r'])))
    cases.append('fixed_half_raw_probability_then_field_normalization')
    f = pd.DataFrame({'race_id':['a']*3+['b']*3,'horse_id':list('abcdef'),'horse_number':[1,2,3]*2,
        'race_date':pd.to_datetime(['2020-01-01']*3+['2020-01-02']*3),'year':[2020]*6,
        'odds':[3.,6.,10.]*2,'payout_yen':[300.,0.,0.]*2,'y_win':[1,0,0]*2,
        'y_top2':[1,1,0]*2,'y_top3':[1,1,1]*2,'complete_results':[True]*6})
    for arm, v in [('baseline',[.4,.3,.3]),('catboost',[.6,.25,.15]),('hybrid',[.5,.275,.225])]:
        f[arm+'_p'] = v*2
    acc = accuracy(f, 40)
    assert set(acc['contrasts']) == set(CONTRASTS)
    assert acc['contrasts']['hybrid_minus_baseline']['differences']['winner_nll'] < 0
    for policy in ('budget1000','flat100'):
        result, records = policy_pair(f, policy, 40)
        assert records['catboost'][1].sum()>0 and result['contrasts']['catboost_minus_baseline']['undefined_roi_replicates']==0
    assert accuracy(f.iloc[:3].reset_index(drop=True),40)['contrasts']['catboost_minus_baseline']['nll_difference_family95_ci'] is None
    cases.append('two_alternatives_fixed_daybootstrap_and_single_day_UNKNOWN')
    write(OWN/'selftest.json', {'status':'PASS','synthetic_cases':len(cases),'cases':cases,
        'new_fits':0,'historical_scores':0,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources()}})
    print(f'PASS independent synthetic {len(cases)} cases; native fits/historical scores0', flush=True)


if __name__ == '__main__':
    run()
