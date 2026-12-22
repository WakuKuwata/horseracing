"""Independent117 native bodies and complete policy/metric reconstruction."""
from common import ROOT,OWN,OUT,OLD as STATIC_ROOT,sha,read,write,verify,begin,close,failure
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from features_oracle import MAIN,ANNUAL,JULY,STATIC,train_slice,target_slice,category_maps,weight_vector,key_sha,quarter_start
from metrics_oracle import accuracy,policy_pair,compare,ARMS,CONTRASTS
from preflight import design
OLD=ROOT/'artifacts/143-existing-feature-roi'
PRED=['race_id','horse_id','horse_number','race_date','year','odds','won','field_size']
LABELS=['y_win','y_top2','y_top3','complete_results'];YEARS=range(2019,2027);SEEDS=(1,2,3)
NATIVE_SHA='50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92'


def control(year,seed):return OLD/'weighted_models'/f'seed_{seed:02}'/f'year_{year}'/'weighted_baseline'


def verify_hashes():
    doc=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'protocol-sha256.json')['sha256']
    verify(doc['input_and_source_sha256'])
    cfg=doc['config'];t=cfg['training'];ref=read(control(2026,1)/'feature_spec.json')
    assert t['new_fits']==69 and t['main_new_fits']==66 and t['replay_new_fits']==3 and t['new_features']==0
    assert t['rounds']==300 and t['seeds']==[1,2,3] and t['extra_features']==[]
    assert t['features']['variant']==ref['features']+STATIC+ref['cats']
    assert cfg['total_new_booster_fits']==71 and cfg['new_calibrator_fits']==0
    assert not doc['can_adopt'] and not doc['eligible_for_verdict']
    assert lgb.__version__=='4.6.0' and sha(lgb.basic._LIB._name)==NATIVE_SHA
    verify(read(OWN/'preflight/output-sha256.json'));verify(read(OWN/'source-sha256.json'))
    assert read(OWN/'preflight.json')['status']==read(OWN/'preflight/result.json')['status']=='PASS'
    fit=read(OUT/'fit-complete.json');assert fit['status']=='PASS' and fit['new_fits']==69 and fit['main_new_fits']==66 and fit['replay_new_fits']==3 and fit['new_calibrator_fits']==0
    assert set(fit['receipts'])=={f'fits/cutoff_{c}/seed_{s:02}/receipt.json' for c in MAIN+(JULY,) for s in SEEDS}
    verify(fit['receipts'],OUT)
    for name in ('long-output-sha256.json','replay-output-sha256.json'):verify(read(OUT/name),OUT)
    return {'protocol_sha256':sha(OUT/'protocol.json'),'bindings':len(doc['input_and_source_sha256']),'fit_receipts':69,'native_sha256':NATIVE_SHA,'report_sha256':sha(OUT/'report.json'),'replay_sha256':sha(OUT/'replay-report.json')}


def native(target,folder,nums,cats,maps,cutoff):
    fs=read(folder/'feature_spec.json');r=read(folder/'receipt.json');verify(r['hashes'],folder)
    assert fs['features']==nums and fs['cats']==cats and fs['cat_maps']==maps
    assert fs['objective']=='binary' and pd.Timestamp(fs['training_cutoff'])<pd.Timestamp(cutoff)
    booster=lgb.Booster(model_file=str(folder/'model.txt'))
    assert booster.current_iteration()==booster.num_trees()==300 and booster.feature_name()==nums+cats
    assert booster.dump_model(num_iteration=1)['objective'].startswith('binary')
    raw=booster.predict(design(target,nums,cats,maps),raw_score=True,num_threads=1)
    return raw,expit(raw),fs,r


def stored(target,folder,name,raw,p):
    saved=pd.read_parquet(folder/name);pd.testing.assert_frame_equal(saved[PRED],target[PRED],check_exact=True)
    hasraw='raw_score' in saved
    if hasraw:np.testing.assert_array_equal(raw,saved.raw_score.to_numpy())
    np.testing.assert_array_equal(p,saved.p.to_numpy());return hasraw


def new_receipt(folder,cutoff,seed,train,maps,info,target,name):
    fs=read(folder/'feature_spec.json');r=read(folder/'receipt.json')
    assert r['cutoff']==fs['cutoff']==cutoff and r['seed']==seed and r['arm']=='variant' and not r['smoke']
    assert r['role']==('replay' if cutoff==JULY else 'main') and r['rounds']==300
    assert r['native_library_sha256']==NATIVE_SHA and r['protocol_sha256']==sha(OUT/'protocol.json')
    assert r['train_rows']==len(train) and r['train_key_sha256']==key_sha(train) and r['weight_info']==info
    assert fs['cat_maps']==maps and fs['weight_vector_sha256']==info['vector_sha256']
    assert r['training_cutoff']==fs['training_cutoff']==str(train.race_date.max())
    assert fs['train_through']==int(pd.to_datetime(train.race_date).dt.year.max())
    assert r['roundtrip_raw_bit_equal'] and r['roundtrip_max_abs_difference']==0
    t=r['targets'][name];assert t['rows']==len(target) and t['races']==target.race_id.nunique() and t['key_sha256']==key_sha(target)
    assert fs['params']==read(control(int(cutoff[:4]),seed)/'receipt.json')['recipe']['params']


def normalization(values,ids):
    answer=np.asarray(values,float).copy()
    for ix in pd.Series(ids).groupby(np.asarray(ids),sort=False).indices.values():answer[ix]/=sum(float(v) for v in answer[ix])
    return answer


def native_long(prepared):
    ref=read(control(2026,1)/'feature_spec.json');nums,cats=ref['features'],ref['cats'];assert len(nums+cats)==77
    oof=pd.read_parquet(OLD/'weights.parquet',columns=['race_id','horse_id','p_oof','oof_train_through'])
    prior=read(OWN/'preflight/result.json')['cutoffs'];results=[];records=[];n=nr=0;maxdelta=0.
    for year in YEARS:
        cutoff=f'{year}-01-01';train=train_slice(prepared,cutoff);target=prepared.loc[prepared.year.eq(year)].reset_index(drop=True)
        maps=category_maps(train,cats);_,info=weight_vector(train,oof)
        assert prior[cutoff]['maps']==maps and prior[cutoff]['weight_info']==info
        vectors={};frame=target[PRED+LABELS].copy()
        for arm in ('control','static'):
            vectors[arm]=[]
            for seed in SEEDS:
                folder=control(year,seed) if arm=='control' else STATIC_ROOT/'fits'/f'year_{year}'/'variant'/f'seed_{seed:02}'
                raw,p,fs,r=native(target,folder,nums+([] if arm=='control' else STATIC),cats,maps,cutoff)
                hasraw=stored(target,folder,'predictions.parquet',raw,p)
                assert fs['training_cutoff']==str(train.race_date.max())
                if arm=='control':assert r['recipe']['weights']['vector_sha256']==info['vector_sha256']
                else:
                    assert r['weight_info']==info and r['train_key_sha256']==key_sha(train)
                    assert r['native_library_sha256']==NATIVE_SHA and r['protocol_sha256']==sha(STATIC_ROOT/'protocol.json')
                vectors[arm].append(p);n+=1;nr+=hasraw
                records.append({'cutoff':cutoff,'seed':seed,'arm':arm,'model_sha256':sha(folder/'model.txt'),'stored_margin_check_available':hasraw,'target_rows':len(target)})
        vectors['variant']=[]
        for seed in SEEDS:
            p=np.full(len(target),np.nan);q1=pd.to_datetime(target.race_date).lt(pd.Timestamp(f'{year}-04-01')).to_numpy()
            p[q1]=vectors['static'][seed-1][q1]
            for cutoff in (c for c in MAIN if c.startswith(str(year))):
                tr=train_slice(prepared,cutoff);te=target_slice(prepared,cutoff);mp=category_maps(tr,cats);_,wi=weight_vector(tr,oof)
                assert prior[cutoff]['maps']==mp and prior[cutoff]['weight_info']==wi
                folder=OUT/'fits'/f'cutoff_{cutoff}'/f'seed_{seed:02}'
                raw,pr,fs,r=native(te,folder,nums+STATIC,cats,mp,cutoff);new_receipt(folder,cutoff,seed,tr,mp,wi,te,'main')
                assert stored(te,folder,'predictions.parquet',raw,pr)
                ix=np.flatnonzero(np.array([quarter_start(d)==cutoff for d in target.race_date]))
                pd.testing.assert_frame_equal(target.iloc[ix][PRED].reset_index(drop=True),te[PRED],check_exact=True)
                p[ix]=pr;n+=1;nr+=1;records.append({'cutoff':cutoff,'seed':seed,'arm':'variant','model_sha256':sha(folder/'model.txt'),'stored_margin_check_available':True,'target_rows':len(te)})
            assert np.isfinite(p).all();vectors['variant'].append(p)
        for arm in ARMS:
            avg=np.mean(np.vstack(vectors[arm]),axis=0);frame[f'{arm}_p_raw']=avg;frame[f'{arm}_p']=normalization(avg,frame.race_id)
        frame['payout_yen']=100*frame.odds*frame.y_win;results.append(frame)
        print(f'independent_quarterly_native year={year} unique_models={n}',flush=True)
    frame=pd.concat(results,ignore_index=True);saved=pd.read_parquet(OUT/'long-ensemble.parquet')
    pd.testing.assert_frame_equal(frame[PRED+LABELS],saved[PRED+LABELS],check_exact=True)
    assert len(frame)==343883 and frame.race_id.nunique()==24855 and n==114 and nr==90
    for arm in ARMS:
        for suffix in ('p_raw','p'):
            maxdelta=max(maxdelta,float(np.max(abs(frame[f'{arm}_{suffix}']-saved[f'{arm}_{suffix}']))))
            np.testing.assert_allclose(frame[f'{arm}_{suffix}'],saved[f'{arm}_{suffix}'],atol=1e-14,rtol=0)
    return frame,{'native_models':n,'saved_raw_models':nr,'stored_margin_models_checked':nr,'stored_sigmoid_models_checked':n,'maximum_differences':{'margin':0.,'probability':0.,'ensemble_probability':maxdelta},'models':records}


def native_replay(cohort,prepared):
    frame=pd.read_parquet(OUT/f'replay-{cohort}.parquet').reset_index(drop=True);columns=frame.columns.tolist()
    assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all() and frame.groupby('race_id').y_win.sum().eq(1).all()
    ref=read(control(2026,1)/'feature_spec.json');maxdelta=0.;july=[]
    oof=pd.read_parquet(OLD/'weights.parquet',columns=['race_id','horse_id','p_oof','oof_train_through'])
    for arm in ARMS:
        cutoff=JULY if arm=='variant' else '2026-01-01';train=train_slice(prepared,cutoff);maps=category_maps(train,ref['cats']);_,info=weight_vector(train,oof);vectors=[]
        for seed in SEEDS:
            folder=OUT/'fits'/f'cutoff_{JULY}'/f'seed_{seed:02}' if arm=='variant' else STATIC_ROOT/'fits/year_2026/variant'/f'seed_{seed:02}' if arm=='static' else control(2026,seed)
            raw,p,fs,r=native(frame,folder,ref['features']+([] if arm=='control' else STATIC),ref['cats'],maps,cutoff)
            if arm=='variant':
                new_receipt(folder,cutoff,seed,train,maps,info,frame,cohort);assert stored(frame,folder,f'predictions-{cohort}.parquet',raw,p);july.append(sha(folder/'model.txt'))
            cache=pd.read_parquet(OUT/'replay-predictions'/cohort/arm/f'seed_{seed:02}.parquet')
            pd.testing.assert_frame_equal(cache[PRED],frame[PRED],check_exact=True)
            np.testing.assert_array_equal(cache.raw_score.to_numpy(),raw);np.testing.assert_array_equal(cache.p.to_numpy(),p);vectors.append(p)
        avg=np.mean(np.vstack(vectors),axis=0);frame[f'{arm}_p_raw']=avg;frame[f'{arm}_p']=normalization(avg,frame.race_id)
    saved=pd.read_parquet(OUT/f'{cohort}-ensemble.parquet');pd.testing.assert_frame_equal(frame[columns],saved[columns],check_exact=True)
    for arm in ARMS:
        for suffix in ('p_raw','p'):
            maxdelta=max(maxdelta,float(np.max(abs(frame[f'{arm}_{suffix}']-saved[f'{arm}_{suffix}']))))
            np.testing.assert_allclose(frame[f'{arm}_{suffix}'],saved[f'{arm}_{suffix}'],atol=1e-14,rtol=0)
    return frame,{'native_models_replayed':9,'saved_raw_caches_checked':9,'new_unique_bodies':3,'July_body_sha256':july,'rows':len(frame),'races':int(frame.race_id.nunique()),'maximum_difference':maxdelta}

def ledgers(prefix,frame,policy,records):
    for arm in ARMS:
        point,investment,returned,races,days=records[arm]
        saved=pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-bets.parquet')
        pd.testing.assert_frame_equal(saved[['race_id','horse_id']],frame[['race_id','horse_id']],check_exact=True)
        np.testing.assert_array_equal(saved.stake_yen.to_numpy(),investment)
        np.testing.assert_array_equal(saved.return_yen.to_numpy(),returned)
        np.testing.assert_array_equal(saved.profit_yen.to_numpy(),returned-investment)
        np.testing.assert_allclose(saved.p,frame[f'{arm}_p'],atol=1e-14,rtol=0)
        np.testing.assert_allclose(saved.ev,frame[f'{arm}_p']*frame.odds,atol=1e-12,rtol=0)
        pd.testing.assert_frame_equal(races,pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-races.parquet'),check_exact=True)
        pd.testing.assert_frame_equal(days.reset_index(),pd.read_parquet(OUT/f'{prefix}-{policy}-{arm}-days.parquet'),check_exact=True)

def score(prefix,frame,report,b):
    acc=accuracy(frame,b);compare(acc,report['accuracy'],tol=1e-11)
    if prefix!='long':
        assert sorted(frame.year.unique().tolist())==[2026]
        assert set(report['accuracy_by_year'])=={'2026'}
        compare(acc,report['accuracy_by_year']['2026'],tol=1e-11)
    yearly={}
    if prefix=='long':
        for year,g in frame.groupby('year',sort=True):
            yearly[str(year)]=accuracy(g.reset_index(drop=True),b)
            compare(yearly[str(year)],report['accuracy_by_year'][str(year)],tol=1e-11)
    policies={}
    for policy in ('budget1000','flat100'):
        policies[policy],records=policy_pair(frame,policy,b)
        compare(policies[policy],report['policies'][policy],tol=1e-6)
        ledgers(prefix,frame,policy,records)
    return {'accuracy':acc,'accuracy_by_year':yearly,'policies':policies}

def decision(long,judged):
    contrasts={}
    for name in CONTRASTS:
        acc=long['accuracy']['contrasts'][name];d=acc['differences']
        primary=long['policies']['budget1000']['contrasts'][name]
        recent=judged['accuracy']['contrasts'][name]['differences'];jr=judged['policies']['flat100']['contrasts'][name]
        guard=d['win_ece']<=.001 and d['implied_top2_logloss'] is not None and d['implied_top3_logloss'] is not None and d['implied_top2_logloss']<=.0005 and d['implied_top3_logloss']<=.0005
        conditions={'long_nll_negative':d['winner_nll']<0,'long_quality_guards':guard,
            'long_primary_roi_positive':primary['roi_difference'] is not None and primary['roi_difference']>0,
            'long_primary_profit_positive':primary['profit_difference_yen']>0,
            'judged_nll_nonpositive':recent['winner_nll']<=0,'judged_primary_profit_nonnegative':jr['profit_difference_yen']>=0,
            'judged_variant_nonzero_bets':judged['policies']['flat100']['arms']['variant']['n_bets']>0,'independent_validation_pass':True}
        def positive(interval):return interval is not None and interval[0]>0
        interval=acc['nll_difference_family95_ci']
        accsupport=conditions['long_nll_negative'] and guard and interval is not None and interval[1]<0
        roi=positive(primary['roi_difference_family95_ci']) and positive(primary['profit_difference_per_race_family95_ci'])
        contrasts[name]={'followup_conditions':conditions,'followup_eligible':all(conditions.values()),
            'accuracy_supported':accsupport,'historical_roi_supported':roi,'joint_accuracy_roi_supported':accsupport and roi,
            'judged_roi_supported':positive(jr['roi_difference_family95_ci']) and positive(jr['profit_difference_per_race_family95_ci'])}
    return {'contrasts':contrasts,'followup_eligible':all(x['followup_eligible'] for x in contrasts.values()),
        'joint_accuracy_roi_supported':all(x['joint_accuracy_roi_supported'] for x in contrasts.values()),
        'main_booster_fits':66,'fixed_replay_booster_fits':3,'smoke_booster_fits':1,'neutral_aa_booster_fits':1,'total_new_booster_fits':71,
        'new_calibrator_fits':0,'extension_fits_executed':0,'independent_validation_pass':True,
        'can_adopt':False,'eligible_for_verdict':False,'untouched_holdout':False}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',default='full');parser.add_argument('--workers',type=int,choices=(1,),default=1);args=parser.parse_args()
    paths=[OUT/'protocol.json',OUT/'report.json',OUT/'replay-report.json',OWN/'preflight/result.json']
    dest,bindings,started=begin(args.destination,paths)
    try:
        frozen=verify_hashes();prepared=pd.read_parquet(OUT/'prepared-input.parquet')
        frame,nativeinfo=native_long(prepared);long=score('long',frame,read(OUT/'report.json'),4000)
        replay=read(OUT/'replay-report.json');replays={};replaymodels={}
        for cohort in ('judged389','nearpost21'):
            frame,replaymodels[cohort]=native_replay(cohort,prepared)
            replays[cohort]=score(cohort,frame,replay['cohorts'][cohort],4000)
            print(f'independent_quarterly_replay cohort={cohort}',flush=True)
        assert replaymodels['judged389']['July_body_sha256']==replaymodels['nearpost21']['July_body_sha256']
        verdict=decision(long,replays['judged389']);assert verify_hashes()==frozen
        return close(dest,bindings,started,{'frozen':frozen,'native_long':nativeinfo,'native_replay':replaymodels,'native_unique_bodies':117,
            'replay_2026_accuracy_equals_aggregate_verified':True,'preflight_result_sha256':sha(OWN/'preflight/result.json'),
            'long':long,'replays':replays,'decision':verdict,'database_calls':0,'purchase_ledgers_verified':18,'race_and_day_ledgers_verified':36,
            'limitations':['Previously read development data; saved-seed conditional day bootstrap.','Historical settlement uses closing prices; replay static conditions reconstructed.','Variant minus annual V84 primary; control77 comparison includes V7.','July frozen replay actual training endJune21; October refresh unverified.','This tests quarterly expanding refresh, not monthly retraining.']})
    except BaseException as error:
        failure(dest,started,error);raise

if __name__=='__main__':main()
