"""Independent all-72-model replay and track-variant accounting. No author imports."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit
from features_oracle import EXTRA as CONDITIONAL
STATIC=["variant_spdfig_"+v for v in ("avg","best","recent3","last","count","sample_sd","age_days")]
EXTRA=STATIC+CONDITIONAL
from metrics_oracle import quality,accuracy,policy_pair,compare,ARMS,CONTRASTS

SRC=Path(__file__).resolve().parent;ROOT=SRC.parents[2];OWN=ROOT/'artifacts/opposition-clock-independent-20261106'
OUT=ROOT/'artifacts/opposition-clock-20261106';STATIC_ROOT=ROOT/'artifacts/track-variant-20261104';OLD=ROOT/'artifacts/143-existing-feature-roi'
PRED=['race_id','horse_id','horse_number','race_date','year','odds','won','field_size']
LABELS=['y_win','y_top2','y_top3','complete_results'];YEARS=range(2019,2027);SEEDS=(1,2,3)
NATIVE_SHA='50f62eef76a25c7dbd5b79c998d59a5dff4874c595f7fb8d197826c2bfbd8a92'

def sha(p):
    with Path(p).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text())

def write(p,v):
    with Path(p).open('x') as h:json.dump(v,h,indent=2,ensure_ascii=False,allow_nan=False)

def control(year,seed):return OLD/'weighted_models'/f'seed_{seed:02}'/f'year_{year}'/'weighted_baseline'

def verify_hashes():
    doc=read(OUT/'protocol.json');assert sha(OUT/'protocol.json')==read(OUT/'protocol-sha256.json')['sha256']
    for name,digest in doc['input_and_source_sha256'].items():assert sha(ROOT/name)==digest,name
    train=doc['config']['training']
    assert train['new_fits']==24 and train['seeds']==[1,2,3] and train['rounds']==300
    assert train['extra_features']==CONDITIONAL and train['features']['variant']==read(control(2026,1)/'feature_spec.json')['features']+EXTRA+read(control(2026,1)/'feature_spec.json')['cats']
    assert not doc['can_adopt'] and not doc['eligible_for_verdict']
    assert lgb.__version__=='4.6.0' and sha(Path(lgb.basic._LIB._name))==NATIVE_SHA
    for name,digest in read(OWN/'preflight/output-sha256.json').items():assert sha(ROOT/name)==digest
    assert read(OWN/'preflight.json')['status']==read(OWN/'preflight/result.json')['status']=='PASS'
    for name,digest in read(OWN/'source-sha256.json').items():assert sha(ROOT/name)==digest
    complete=read(OUT/'fit-complete.json');assert complete['status']=='PASS' and complete['new_fits']==24 and len(complete['receipts'])==24
    assert set(complete['receipts'])=={f'fits/year_{y}/variant/seed_{s:02}/receipt.json' for y in YEARS for s in SEEDS}
    for name,digest in complete['receipts'].items():assert sha(OUT/name)==digest
    for manifest in ('long-output-sha256.json','replay-output-sha256.json'):
        for name,digest in read(OUT/manifest).items():assert sha(OUT/name)==digest
    return {'protocol_sha256':sha(OUT/'protocol.json'),'bindings':len(doc['input_and_source_sha256']),
            'fit_receipts':len(complete['receipts']),'native_sha256':NATIVE_SHA,
            'report_sha256':sha(OUT/'report.json'),'replay_sha256':sha(OUT/'replay-report.json')}

def weights(train,oof):
    merged=train[['race_id','horse_id','year','odds']].merge(oof,on=['race_id','horse_id'],how='left',sort=False,validate='one_to_one')
    assert merged[['race_id','horse_id']].equals(train[['race_id','horse_id']])
    present=merged.p_oof.notna();assert present.equals(merged.oof_train_through.notna())
    assert merged.loc[present,'oof_train_through'].lt(merged.loc[present,'year']).all()
    assert (merged.loc[present,'oof_train_through']%1).eq(0).all()
    use=present.groupby(merged.race_id).transform('all').to_numpy(bool)
    answer=np.ones(len(train),dtype=np.float64)
    ev=merged.loc[use,'p_oof'].to_numpy(float)*merged.loc[use,'odds'].to_numpy(float)
    answer[use]+=np.exp(-.5*((ev-1.2)/.2)**2)
    answer[use]/=answer[use].mean() if use.any() else 1.
    return hashlib.sha256(answer.tobytes()).hexdigest()

def design(data,numeric,categorical,maps):
    values=[data[numeric].to_numpy(np.float32,copy=True)]
    values.extend(data[c].astype('string').map(maps[c]).to_numpy(np.float32,na_value=np.nan) for c in categorical)
    return np.column_stack(values)

def raw_model(data,folder,numeric,categorical,maps,expected_year):
    fs=read(folder/'feature_spec.json');receipt=read(folder/'receipt.json')
    for name,digest in receipt['hashes'].items():assert sha(folder/name)==digest
    assert fs['features']==numeric and fs['cats']==categorical and fs['cat_maps']==maps
    assert fs['objective']=='binary' and fs['training_cutoff']<f'{expected_year}-01-01'
    booster=lgb.Booster(model_file=str(folder/'model.txt'))
    assert booster.current_iteration()==booster.num_trees()==300
    assert booster.dump_model(num_iteration=1)['objective'].startswith('binary')
    assert booster.feature_name()==numeric+categorical
    margin=booster.predict(design(data,numeric,categorical,maps),raw_score=True,num_threads=1)
    probability=expit(margin)
    return margin,probability,fs,receipt

def normalization(values,ids):
    out=np.asarray(values,float).copy()
    for ix in pd.Series(ids).groupby(np.asarray(ids),sort=False).indices.values():
        out[ix]/=sum(float(v) for v in out[ix])
    return out

def native_long(prepared):
    reference=read(control(2026,1)/'feature_spec.json');nums,cats=reference['features'],reference['cats']
    assert len(nums+cats)==77
    oof=pd.read_parquet(OLD/'weights.parquet',columns=['race_id','horse_id','p_oof','oof_train_through'])
    assert not oof.duplicated(['race_id','horse_id']).any()
    result=[];receipts=[];models=0;maximum={'margin':0.,'probability':0.,'ensemble_probability':0.}
    for year in YEARS:
        train=prepared[prepared.year.lt(year)].reset_index(drop=True);target=prepared[prepared.year.eq(year)].reset_index(drop=True)
        assert train.race_date.max()<target.race_date.min()
        maps={c:{str(v):i for i,v in enumerate(train[c].dropna().astype(str).unique())} for c in cats}
        weightsha=weights(train,oof);frame=target[PRED+LABELS].copy()
        for arm in ARMS:
            vectors=[]
            for seed in SEEDS:
                old=control(year,seed);ofs=read(old/'feature_spec.json');oreceipt=read(old/'receipt.json')
                assert ofs['features']==nums and ofs['cats']==cats and ofs['cat_maps']==maps
                assert oreceipt['recipe']['weights']['vector_sha256']==weightsha
                folder=(OUT if arm=='variant' else STATIC_ROOT)/'fits'/f'year_{year}'/('variant' if arm=='static' else arm)/f'seed_{seed:02}' if arm!='control' else old
                numerical=nums+(STATIC if arm=='static' else EXTRA if arm=='variant' else [])
                margin,probability,fs,receipt=raw_model(target,folder,numerical,cats,maps,year)
                pred=pd.read_parquet(folder/'predictions.parquet')
                pd.testing.assert_frame_equal(pred[PRED],target[PRED],check_exact=True)
                has_margin='raw_score' in pred
                dm=float(np.max(abs(margin-pred.raw_score.to_numpy()))) if has_margin else 0.
                dp=float(np.max(abs(probability-pred.p.to_numpy())))
                maximum['margin']=max(maximum['margin'],dm);maximum['probability']=max(maximum['probability'],dp)
                if has_margin:np.testing.assert_array_equal(margin,pred.raw_score.to_numpy())
                np.testing.assert_array_equal(probability,pred.p.to_numpy())
                if arm!='control':
                    assert receipt['year']==year and receipt['seed']==seed and receipt['arm']==('variant' if arm=='static' else arm) and not receipt['smoke']
                    assert receipt['protocol_sha256']==sha((OUT if arm=='variant' else STATIC_ROOT)/'protocol.json') and receipt['native_library_sha256']==NATIVE_SHA
                    assert receipt['weight_info']['vector_sha256']==weightsha and receipt['roundtrip_raw_bit_equal']
                    assert receipt['train_rows']==len(train) and receipt['target_rows']==len(target) and receipt['rounds']==300
                    assert receipt['train_key_sha256']==hashlib.sha256(train[['race_id','horse_id']].to_csv(index=False).encode()).hexdigest()
                    assert fs['feature_order']==numerical+cats and fs['train_through']==year-1
                    assert fs['params']==oreceipt['recipe']['params'] and fs['weight_vector_sha256']==weightsha
                assert fs['training_cutoff']==str(train.race_date.max())
                receipts.append({'year':year,'seed':seed,'arm':arm,'train_rows':len(train),'target_rows':len(target),
                    'training_cutoff':fs['training_cutoff'],'weight_sha256':weightsha,'model_sha256':sha(folder/'model.txt'),
                    'stored_margin_check_available':has_margin,'native_stored_sigmoid_bit_equal':True})
                models+=1;vectors.append(probability)
            raw=np.mean(np.vstack(vectors),axis=0)
            frame[f'{arm}_p_raw']=raw;frame[f'{arm}_p']=normalization(raw,frame.race_id)
        frame['payout_yen']=100*frame.odds*frame.y_win
        result.append(frame)
        print(f'opposition_clock_independent_native year={year} models={models}',flush=True)
    frame=pd.concat(result,ignore_index=True);saved=pd.read_parquet(OUT/'long-ensemble.parquet')
    pd.testing.assert_frame_equal(frame[PRED+LABELS],saved[PRED+LABELS],check_exact=True)
    assert len(frame)==343883 and frame.race_id.nunique()==24855
    for a in ARMS:
        for suffix in ('p_raw','p'):
            delta=float(np.max(abs(frame[f'{a}_{suffix}']-saved[f'{a}_{suffix}'])))
            maximum['ensemble_probability']=max(maximum['ensemble_probability'],delta)
            np.testing.assert_allclose(frame[f'{a}_{suffix}'],saved[f'{a}_{suffix}'],atol=1e-14,rtol=0)
    return frame,{'native_models':models,'stored_margin_models_checked':sum(r['stored_margin_check_available'] for r in receipts),'stored_sigmoid_models_checked':models,'maximum_differences':maximum,'models':receipts}

def native_replay(cohort):
    frame=pd.read_parquet(OUT/f'replay-{cohort}.parquet').reset_index(drop=True)
    source_columns=frame.columns.tolist()
    assert frame.y_win.eq(frame.payout_yen.gt(0).astype(int)).all()
    assert frame.groupby('race_id').y_win.sum().eq(1).all()
    ref=read(control(2026,1)/'feature_spec.json');maximum=0.
    for arm in ARMS:
        probabilities=[]
        for seed in SEEDS:
            folder=(OUT if arm=='variant' else STATIC_ROOT)/'fits/year_2026'/('variant' if arm=='static' else arm)/f'seed_{seed:02}' if arm!='control' else control(2026,seed)
            numeric=ref['features']+(STATIC if arm=='static' else EXTRA if arm=='variant' else [])
            _,p,_,_=raw_model(frame,folder,numeric,ref['cats'],ref['cat_maps'],2026)
            probabilities.append(p)
        raw=np.mean(np.vstack(probabilities),axis=0)
        frame[f'{arm}_p_raw']=raw;frame[f'{arm}_p']=normalization(raw,frame.race_id)
    original=pd.read_parquet(OUT/f'{cohort}-ensemble.parquet')
    pd.testing.assert_frame_equal(frame[source_columns],original[source_columns],check_exact=True)
    for arm in ARMS:
        for suffix in ('p_raw','p'):
            difference=float(np.max(abs(frame[f'{arm}_{suffix}']-original[f'{arm}_{suffix}'])))
            maximum=max(maximum,difference)
            np.testing.assert_allclose(frame[f'{arm}_{suffix}'],original[f'{arm}_{suffix}'],atol=1e-14,rtol=0)
    return frame,{'native_models_replayed':9,'rows':len(frame),'races':int(frame.race_id.nunique()),'maximum_difference':maximum}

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
        'main_booster_fits':24,'smoke_booster_fits':1,'neutral_aa_booster_fits':1,'total_new_booster_fits':26,
        'new_calibrator_fits':0,'extension_fits_executed':0,'independent_validation_pass':True,
        'can_adopt':False,'eligible_for_verdict':False,'untouched_holdout':False}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--destination',default='full');parser.add_argument('--workers',type=int,choices=(1,),default=1);args=parser.parse_args()
    destination=OWN/args.destination;destination.mkdir(exist_ok=False);started=time.monotonic()
    sources=list(SRC.glob('*.py'))+[ROOT/'artifacts/first3f-scarcity-recheck-independent-20261103/math_oracle.py']
    write(destination/'oracle-source-sha256.json',{str(p.relative_to(SRC)):sha(p) for p in sources if p.is_relative_to(SRC)})
    write(destination/'audit-protocol.json',{'new_fits':0,'database_calls':0,'threads':1,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},'author_protocol_sha256':sha(OUT/'protocol.json')})
    try:
        frozen=verify_hashes();prepared=pd.read_parquet(OUT/'prepared-input.parquet')
        frame,native=native_long(prepared);del prepared
        long=score('long',frame,read(OUT/'report.json'),4000)
        replay=read(OUT/'replay-report.json');replays={};replaymodels={}
        for cohort in ('judged389','nearpost21'):
            frame,replaymodels[cohort]=native_replay(cohort)
            replays[cohort]=score(cohort,frame,replay['cohorts'][cohort],4000)
            print(f'opposition_clock_independent_replay cohort={cohort}',flush=True)
        verdict=decision(long,replays['judged389']);assert verify_hashes()==frozen
        for name,digest in read(destination/'audit-protocol.json')['source_sha256'].items():assert sha(ROOT/name)==digest,name
        result={'status':'PASS','frozen':frozen,'native_long':native,'native_replay':replaymodels,
            'replay_2026_accuracy_equals_aggregate_verified':True,'preflight_result_sha256':sha(OWN/'preflight/result.json'),'long':long,'replays':replays,'decision':verdict,'new_fits':0,'database_calls':0,
            'purchase_ledgers_verified':18,'race_and_day_ledgers_verified':36,'elapsed_seconds':time.monotonic()-started,
            'limitations':['Previously read development data; saved-seed conditional day bootstrap.',"Opponent residuals combine common clock conditions, opponents form and prior-ability measurement error; a physical pace effect is not identified.",'Historical settlement uses closing prices; replay reconstructed static conditions are not certified as captured at O_J.','Variant minus static V84 is primary; variant minus control77 includes historical speed information.','Four fixed summaries tested as one bundle with original observation pool unchanged.','Opponent prior ability uses only same-flat-surface corrected observations before the focal past race; target summaries retain the original all-surface pool. Near-post Top2/3 labels remain unknown.']}
        write(destination/'result.json',result);write(destination/'output-sha256.json',{p.name:sha(p) for p in destination.iterdir() if p.is_file()})
        print(json.dumps({'status':'PASS','elapsed_seconds':result['elapsed_seconds'],'decision':verdict}),flush=True)
    except BaseException as error:
        import traceback
        write(destination/'failure.json',{'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc(),'elapsed_seconds':time.monotonic()-started});raise

if __name__=='__main__':main()
