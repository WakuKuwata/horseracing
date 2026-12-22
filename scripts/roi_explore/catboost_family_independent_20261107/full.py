"""Independent48 native main bodies,preflight3 bodies and complete fixed-policy audit."""
from common import ROOT, OWN, OUT, OLD, sha, read, verify, begin, close, failure
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from features_oracle import (YEARS, SEEDS, KEYS, PRED, PARAMS, CB_SHA, LGB_SHA, RUNTIME,
    imports, schema, matrix, lgb_matrix, category_maps, train_slice, weight_vector, key_sha,
    predictive_payload, no_ctr, normalize)
from metrics_oracle import accuracy, policy_pair, compare, ARMS, CONTRASTS

LABELS=['y_win','y_top2','y_top3','complete_results']


def folder(arm,year,seed):
    return OLD/'fits'/f'year_{year}'/'variant'/f'seed_{seed:02}' if arm=='baseline' else OUT/'fits'/f'year_{year}'/'catboost'/f'seed_{seed:02}'


def verify_hashes():
    p=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'protocol-sha256.json')['sha256']
    verify(p['input_and_source_sha256']);verify(read(OWN/'source-sha256.json'))
    verify(read(OWN/'preflight/output-sha256.json'));assert read(OWN/'preflight.json')['status']=='PASS'
    fit=read(OUT/'fit-complete.json');assert fit['status']=='PASS' and fit['new_fits']==24 and fit['new_lightgbm_fits']==0
    assert set(fit['receipts'])=={f'fits/year_{y}/catboost/seed_{s:02}/receipt.json' for y in YEARS for s in SEEDS}
    verify(fit['receipts'],OUT)
    for n in ('long-output-sha256.json','replay-output-sha256.json'):verify(read(OUT/n),OUT)
    verify(read(RUNTIME/'site-sha256.json'))
    training=p['config']['training'];assert training['catboost_params']==PARAMS
    assert training['new_features']==0 and training['new_fits']==24 and training['total_new_booster_fits']==27
    assert training['arms']==list(ARMS) and training['seeds']==list(SEEDS)
    assert training['bootstrap']=={'b':4000,'seed':20261107,'nll_contrast_family':2,'roi_contrast_policy_family':4}
    assert not p['can_adopt'] and not p['eligible_for_verdict']
    return {'protocol_sha256':sha(OUT/'protocol.json'),'report_sha256':sha(OUT/'report.json'),
        'replay_sha256':sha(OUT/'replay-report.json'),'bindings':len(p['input_and_source_sha256']),
        'fit_receipts':24,'catboost_native_sha256':CB_SHA,'baseline_native_sha256':LGB_SHA}


def saved_prediction(target,member,name,raw,p):
    saved=pd.read_parquet(member/name)
    pd.testing.assert_frame_equal(saved[PRED],target[PRED].reset_index(drop=True),check_exact=True)
    np.testing.assert_array_equal(saved.raw_score.to_numpy(),raw)
    np.testing.assert_array_equal(saved.p.to_numpy(),p)


def native(target,member,arm,year,seed,maps,rounds=300):
    CB,LGB=imports();nums,cats=schema()
    spec,receipt=read(member/'feature_spec.json'),read(member/'receipt.json');verify(receipt['hashes'],member)
    assert spec['features']==nums and spec['cats']==cats and spec['feature_order']==nums+cats
    assert spec['cat_maps']==maps and spec['objective']=='binary'
    assert spec['trained_for_year']==year and spec['train_through']==year-1
    assert pd.Timestamp(spec['training_cutoff'])<pd.Timestamp(f'{year}-01-01')
    if arm=='baseline':
        model=LGB.Booster(model_file=str(member/'model.txt'))
        assert model.current_iteration()==model.num_trees()==300 and model.feature_name()==nums+cats
        assert model.dump_model(num_iteration=1)['objective'].startswith('binary')
        raw=model.predict(lgb_matrix(target,maps,nums,cats),raw_score=True,num_threads=1)
        audit={'no_target_ctr':'not applicable LightGBM baseline'}
    else:
        model=CB.CatBoostClassifier().load_model(str(member/'model.cbm'))
        assert model.tree_count_==rounds and model.feature_names_==nums+cats
        assert model.get_cat_feature_indices()==list(range(len(nums),len(nums+cats)))
        requested=dict(PARAMS,iterations=rounds,random_seed=seed)
        assert spec['params']==receipt['requested_params']==requested
        resolved=model.get_all_params()
        assert resolved==spec['resolved_params']==receipt['resolved_params']
        for k in ('iterations','depth','one_hot_max_size','boosting_type','grow_policy','has_time','nan_mode',
                  'bootstrap_type','leaf_estimation_method','leaf_estimation_iterations','random_seed'):
            assert resolved[k]==requested[k],(k,resolved.get(k),requested[k])
        for k in ('learning_rate','l2_leaf_reg','subsample','rsm','random_strength'):
            assert abs(resolved[k]-requested[k])<=1e-7,(k,resolved[k],requested[k])
        document=read(member/'model.json');audit=no_ctr(document,nums+cats,rounds)
        data=CB.Pool(matrix(target,maps,nums,cats),cat_features=cats,feature_names=nums+cats)
        raw=np.asarray(model.predict(data,prediction_type='RawFormulaVal',thread_count=1),float)
        native_p=np.asarray(model.predict(data,prediction_type='Probability',thread_count=1),float)[:,1]
        np.testing.assert_allclose(native_p,expit(raw),atol=1e-14,rtol=0)
        assert receipt['native_library_sha256']==CB_SHA and receipt['roundtrip_raw_bit_equal'] and receipt['roundtrip_p_bit_equal']
        assert receipt['native_probability_max_abs_difference']<=1e-14
    assert np.isfinite(raw).all()
    return raw,expit(raw),spec,receipt,audit


def main_member_contract(member,year,seed,train,target,maps,info):
    r=read(member/'receipt.json');s=read(member/'feature_spec.json')
    assert r['year']==year and r['seed']==seed and r['arm']=='catboost' and r['role']=='main'
    assert r['rounds']==300 and not r['smoke']
    assert r['train_rows']==len(train) and r['target_rows']==len(target)
    assert r['train_key_sha256']==key_sha(train) and r['target_key_sha256']==key_sha(target)
    assert r['weight_info']==info and s['weight_vector_sha256']==info['vector_sha256']
    assert r['training_cutoff']==s['training_cutoff']==str(train.race_date.max())
    assert r['protocol_sha256']==sha(OUT/'protocol.json')
    expected={str((folder('baseline',year,k)/'receipt.json').relative_to(ROOT)):sha(folder('baseline',year,k)/'receipt.json') for k in SEEDS}
    assert r['matched_baseline_receipts_sha256']==expected
    verify(expected)


def combine(target,base_vectors,cb_vectors):
    baseline=np.mean(np.vstack(base_vectors),axis=0);catboost=np.mean(np.vstack(cb_vectors),axis=0)
    frame=target.copy().reset_index(drop=True)
    for arm,p in [('baseline',baseline),('catboost',catboost),('hybrid',.5*(catboost+baseline))]:
        frame[arm+'_p_raw']=p;frame[arm+'_p']=normalize(p,frame.race_id)
    return frame


def native_long(prepared):
    prior=read(OWN/'preflight/result.json')['years'];records=[];frames=[]
    oof=pd.read_parquet(ROOT/'artifacts/143-existing-feature-roi/weights.parquet',columns=KEYS+['p_oof','oof_train_through'])
    nums,cats=schema();maximum=0.
    for year in YEARS:
        train=train_slice(prepared,year);target=prepared.loc[prepared.year.eq(year)].reset_index(drop=True)
        maps=category_maps(train,cats);_,info=weight_vector(train,oof)
        assert prior[str(year)]['maps']==maps and prior[str(year)]['weight_info']==info
        vectors={}
        for arm in ('baseline','catboost'):
            vectors[arm]=[]
            for seed in SEEDS:
                member=folder(arm,year,seed)
                raw,p,spec,receipt,audit=native(target,member,arm,year,seed,maps)
                saved_prediction(target,member,'predictions.parquet',raw,p)
                assert spec['training_cutoff']==str(train.race_date.max())
                assert receipt['train_rows']==len(train) and receipt['train_key_sha256']==key_sha(train) and receipt['weight_info']==info
                assert spec['weight_vector_sha256']==info['vector_sha256']
                if arm=='catboost':main_member_contract(member,year,seed,train,target,maps,info)
                vectors[arm].append(p)
                records.append({'arm':arm,'year':year,'seed':seed,'raw_and_p_bit_equal':True,'no_ctr_audit':audit})
        frames.append(combine(target[PRED+LABELS],vectors['baseline'],vectors['catboost']))
        print(f'independent_catboost_native year={year} models={len(records)}',flush=True)
    frame=pd.concat(frames,ignore_index=True);frame['payout_yen']=100*frame.odds*frame.y_win
    assert len(frame)==343883 and frame.race_id.nunique()==24855 and len(records)==48
    actual=pd.read_parquet(OUT/'long-ensemble.parquet')
    pd.testing.assert_frame_equal(frame[PRED+LABELS],actual[PRED+LABELS],check_exact=True)
    for arm in ARMS:
        for suffix in ('p_raw','p'):
            maximum=max(maximum,float(np.max(abs(frame[arm+'_'+suffix]-actual[arm+'_'+suffix]))))
            np.testing.assert_allclose(frame[arm+'_'+suffix],actual[arm+'_'+suffix],atol=1e-14,rtol=0)
    return frame,{'native_models':48,'saved_raw_models':48,'stored_margin_models_checked':48,
        'stored_sigmoid_models_checked':48,'maximum_ensemble_probability_difference':maximum,'models':records}


def native_replay(cohort,prepared):
    target=pd.read_parquet(OUT/f'replay-{cohort}.parquet');columns=target.columns.tolist()
    nums,cats=schema();maps=category_maps(train_slice(prepared,2026),cats);vectors={};maximum=0.
    for arm in ('baseline','catboost'):
        vectors[arm]=[]
        for seed in SEEDS:
            member=folder(arm,2026,seed)
            raw,p,_,_,_=native(target,member,arm,2026,seed,maps)
            cache=OUT/'replay-predictions'/cohort/arm/f'seed_{seed:02}.parquet'
            saved_prediction(target,cache.parent,cache.name,raw,p)
            vectors[arm].append(p)
    frame=combine(target,vectors['baseline'],vectors['catboost'])
    saved=pd.read_parquet(OUT/f'{cohort}-ensemble.parquet')
    pd.testing.assert_frame_equal(frame[columns],saved[columns],check_exact=True)
    for arm in ARMS:
        for suffix in ('p_raw','p'):
            maximum=max(maximum,float(np.max(abs(frame[arm+'_'+suffix]-saved[arm+'_'+suffix]))))
            np.testing.assert_allclose(frame[arm+'_'+suffix],saved[arm+'_'+suffix],atol=1e-14,rtol=0)
    return frame,{'rows':len(frame),'races':int(frame.race_id.nunique()),'native_models_replayed':6,
        'saved_raw_caches_checked':6,'hybrid_native_models':0,'maximum_difference':maximum}


def preflight_bodies(prepared):
    nums,cats=schema();oof=pd.read_parquet(ROOT/'artifacts/143-existing-feature-roi/weights.parquet',columns=KEYS+['p_oof','oof_train_through'])
    aa=read(OUT/'repeat-aa-report.json');smoke=read(OUT/'smoke-report.json')
    assert aa['status']==smoke['status']=='PASS' and aa['new_booster_fits']==2 and smoke['new_booster_fits']==1
    train=train_slice(prepared,2018);target=prepared.loc[prepared.year.eq(2018)].reset_index(drop=True)
    maps=category_maps(train,cats);weights,info=weight_vector(train,oof);assert (weights==1).all()
    payloads=[];predictions=[]
    for repeat in (1,2):
        member=OUT/'repeat-aa'/f'repeat_{repeat:02}'
        raw,p,spec,r,audit=native(target,member,'catboost',2018,1,maps)
        assert r['role']=='repeat-aa' and r['weight_info']==info and r['train_key_sha256']==key_sha(train)
        assert r['target_key_sha256']==key_sha(target) and r['train_rows']==len(train)
        saved_prediction(target,member,'predictions.parquet',raw,p)
        payloads.append(predictive_payload(read(member/'model.json')));predictions.append(pd.read_parquet(member/'predictions.parquet'))
    assert payloads[0]==payloads[1]
    pd.testing.assert_frame_equal(predictions[0],predictions[1],check_exact=True)
    digest=hashlib.sha256(json.dumps(payloads[0],sort_keys=True,separators=(',',':'),allow_nan=False,default=str).encode()).hexdigest()
    assert aa['predictive_payload_sha256']==digest and aa['predictive_payload_equal'] and aa['all_target_raw_and_p_bit_equal']
    train=train_slice(prepared,2026);target=prepared.loc[prepared.year.eq(2026)].reset_index(drop=True);maps=category_maps(train,cats)
    member=OUT/'smoke/year_2026/catboost/seed_01'
    raw,p,_,r,_=native(target,member,'catboost',2026,1,maps,3)
    assert r['smoke'] and r['role']=='smoke' and r['rounds']==3
    saved_prediction(target,member,'predictions.parquet',raw,p)
    assert len(list(OUT.rglob('model.cbm')))==27
    return {'native_models_audited_separately':3,'repeat_aa_fits':2,'repeat_aa_predictive_payload_exact':True,
        'repeat_aa_raw_and_p_exact':True,'smoke_fits':1,'AA_year':2018,'new_fits_by_audit':0}


def ledgers(prefix,frame,policy,records):
    for arm in ARMS:
        _,investment,returned,races,days=records[arm]
        saved=pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-bets.parquet')
        pd.testing.assert_frame_equal(saved[KEYS],frame[KEYS],check_exact=True)
        np.testing.assert_array_equal(saved.stake_yen.to_numpy(),investment)
        np.testing.assert_array_equal(saved.return_yen.to_numpy(),returned)
        np.testing.assert_array_equal(saved.profit_yen.to_numpy(),returned-investment)
        np.testing.assert_allclose(saved.p,frame[arm+'_p'],atol=1e-14,rtol=0)
        np.testing.assert_allclose(saved.ev,frame[arm+'_p']*frame.odds,atol=1e-12,rtol=0)
        pd.testing.assert_frame_equal(races,pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-races.parquet'),check_exact=True)
        pd.testing.assert_frame_equal(days.reset_index(),pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-days.parquet'),check_exact=True)


def score(prefix,frame,report,b=4000):
    acc=accuracy(frame,b);compare(acc,report['accuracy'],tol=1e-11)
    yearly={}
    if prefix=='long':
        for year,g in frame.groupby('year',sort=True):
            yearly[str(year)]=accuracy(g.reset_index(drop=True),b)
            compare(yearly[str(year)],report['accuracy_by_year'][str(year)],tol=1e-11)
    else:
        assert set(report['accuracy_by_year'])=={'2026'}
        compare(acc,report['accuracy_by_year']['2026'],tol=1e-11)
    policies={}
    for policy in ('budget1000','flat100'):
        policies[policy],records=policy_pair(frame,policy,b)
        compare(policies[policy],report['policies'][policy],tol=1e-6)
        ledgers(prefix,frame,policy,records)
    return {'accuracy':acc,'accuracy_by_year':yearly,'policies':policies}


def decision(long,judged):
    candidates={}
    def positive(ci):return ci is not None and ci[0] is not None and ci[0]>0
    for name,(_,candidate) in CONTRASTS.items():
        a=long['accuracy']['contrasts'][name];d=a['differences']
        p=long['policies']['budget1000']['contrasts'][name];j=judged['policies']['flat100']['contrasts'][name]
        guard=d['win_ece']<=.001 and d['implied_top2_logloss'] is not None and d['implied_top3_logloss'] is not None and d['implied_top2_logloss']<=.0005 and d['implied_top3_logloss']<=.0005
        conditions={'long_nll_negative':d['winner_nll']<0,'long_quality_guards':guard,
            'long_primary_roi_positive':p['roi_difference'] is not None and p['roi_difference']>0,
            'long_primary_profit_positive':p['profit_difference_yen']>0,
            'judged_nll_nonpositive':judged['accuracy']['contrasts'][name]['differences']['winner_nll']<=0,
            'judged_primary_profit_nonnegative':j['profit_difference_yen']>=0,
            'judged_candidate_nonzero_bets':judged['policies']['flat100']['arms'][candidate]['n_bets']>0,
            'independent_validation_pass':True}
        ci=a['nll_difference_family95_ci'];acc=conditions['long_nll_negative'] and guard and ci is not None and ci[1] is not None and ci[1]<0
        roi=positive(p['roi_difference_family95_ci']) and positive(p['profit_difference_per_race_family95_ci'])
        candidates[name]={'candidate_arm':candidate,'followup_conditions':conditions,'followup_eligible':all(conditions.values()),
            'accuracy_supported':bool(acc),'historical_roi_supported':bool(roi),'joint_accuracy_roi_supported':bool(acc and roi),
            'judged_roi_supported':positive(j['roi_difference_family95_ci']) and positive(j['profit_difference_per_race_family95_ci'])}
    return {'candidates':candidates,'eligible_any':any(v['followup_eligible'] for v in candidates.values()),
        'support_any':any(v['joint_accuracy_roi_supported'] for v in candidates.values()),
        'main_booster_fits':24,'smoke_booster_fits':1,'repeat_aa_booster_fits':2,'total_new_booster_fits':27,
        'new_calibrator_fits':0,'new_lightgbm_fits':0,'extension_fits_executed':0,'independent_validation_pass':True,
        'can_adopt':False,'eligible_for_verdict':False,'untouched_holdout':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',default='full');args=parser.parse_args()
    dest,bindings,started=begin(args.destination,[OUT/'protocol.json',OUT/'report.json',OUT/'replay-report.json',OWN/'preflight/result.json'])
    try:
        frozen=verify_hashes();prepared=pd.read_parquet(OUT/'prepared-input.parquet')
        extra=preflight_bodies(prepared)
        frame,nativeinfo=native_long(prepared);long=score('long',frame,read(OUT/'report.json'))
        replay=read(OUT/'replay-report.json');replays={};native_replays={}
        for cohort in ('judged389','nearpost21'):
            frame,native_replays[cohort]=native_replay(cohort,prepared)
            replays[cohort]=score(cohort,frame,replay['cohorts'][cohort])
            print(f'independent_catboost_replay cohort={cohort}',flush=True)
        verdict=decision(long,replays['judged389']);assert verify_hashes()==frozen
        return close(dest,bindings,started,{'frozen':frozen,'native_long':nativeinfo,'native_replay':native_replays,
            'preflight_native_bodies':extra,'native_unique_main_bodies':48,'saved_main_raw_bodies':48,
            'replay_native_inferences':12,'replay_2026_accuracy_equals_aggregate_verified':True,
            'preflight_result_sha256':sha(OWN/'preflight/result.json'),'long':long,'replays':replays,'decision':verdict,
            'purchase_ledgers_verified':18,'race_and_day_ledgers_verified':36,'database_calls':0,
            'limitations':['Previously read development periods; no untouched holdout.',
                'Fixed-seed conditional day bootstrap does not include retraining or historical search uncertainty.',
                'Closing-price payout proxy for long; reconstructed same-input diagnostic replay.',
                'Plain target-free symmetric-tree recipe bundle; not orderedCTR or pure tree-shape causal effect.',
                'Both alternatives and fixed50% raw-probability hybrid predeclared; no weight fitting.']})
    except BaseException as error:
        failure(dest,started,error)
        raise


if __name__=='__main__':
    main()
