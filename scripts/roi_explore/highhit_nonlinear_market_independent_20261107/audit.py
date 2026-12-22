"""Independent frozen-file audit; no primary source import, optimization, DB or HTTP."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/highhit-nonlinear-market-independent-20261107'
spec=importlib.util.spec_from_file_location('independent_nonlinear_numerics',Path(__file__).with_name('numerics.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ORDER=['race_date','race_id','horse_number']
KEYS=['race_id','horse_id']
RAW_NAMES=['a','c','c_squared','a_times_c','a_squared']
INPUT=['race_id','horse_id','race_date','horse_number','year','field_size','won','odds','q','p_pred_preweight']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False);handle.write('\n')


def close(actual,expected,path=''):
    if isinstance(expected,dict):
        for key,value in expected.items():close(actual[key],value,path+'.'+key)
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected),(path,len(actual),len(expected))
        for i,(x,y) in enumerate(zip(actual,expected,strict=True)):close(x,y,path+f'[{i}]')
    elif isinstance(expected,(float,np.floating)):
        assert actual is not None and np.isclose(actual,expected,rtol=0,atol=1e-9),(path,actual,expected)
    elif expected is None:
        assert actual is None,(path,actual)
    else:
        assert actual==expected,(path,actual,expected)


def align_exact(a,b,columns,keys=KEYS):
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    x=a.sort_values(keys,kind='stable').reset_index(drop=True)[columns]
    y=b.sort_values(keys,kind='stable').reset_index(drop=True)[columns]
    pd.testing.assert_frame_equal(x,y,check_exact=True,check_dtype=False)


def source_frame():
    original=pd.read_parquet(ROOT/'artifacts/151-roi-prediction-ablation/comparison/predictions.parquet',columns=INPUT)
    original.race_date=pd.to_datetime(original.race_date).dt.strftime('%Y-%m-%d')
    return original


def quality(frame,col):
    own=m.quality(frame,col,'y_win')
    own['ece20']=own.pop('ece_20_equal_width')
    return {key:own[key] for key in ['n','races','days','winner_nll','binary_logloss','brier','ece20']}


def verify_prepared(prepared):
    source=source_frame().sort_values(ORDER,kind='stable').reset_index(drop=True)
    assert not source.duplicated(KEYS).any()
    expected=source.rename(columns={'field_size':'n','won':'y_win','odds':'closing_win_odds','p_pred_preweight':'p_ability'})
    expected.y_win=expected.y_win.astype(int)
    align_exact(expected,prepared,list(expected.columns))
    raw=pd.read_parquet(ROOT/'artifacts/market_ev/rows_2007.parquet',columns=[*KEYS,'race_date','horse_number','year','field_size','won','odds','race_ok','dead_heat'])
    raw=raw.loc[raw.race_id.isin(source.race_id)].copy()
    raw.race_date=pd.to_datetime(raw.race_date).dt.strftime('%Y-%m-%d')
    assert raw.race_ok.all() and not raw.dead_heat.any()
    align_exact(source,raw,[*KEYS,'race_date','horse_number','year','field_size','won','odds'])
    assert prepared.groupby('race_id').size().eq(prepared.groupby('race_id').n.first()).all()
    assert prepared.groupby('race_id').y_win.sum().eq(1).all()
    assert not prepared.duplicated(['race_id','horse_number']).any()
    codes,n=m.group_codes(prepared.race_id)
    inv=1/prepared.closing_win_odds.to_numpy(float)
    over=np.bincount(codes,weights=inv,minlength=n)[codes]
    np.testing.assert_allclose(prepared.market_overround,over,rtol=0,atol=1e-12)
    np.testing.assert_allclose(prepared.q,inv/over,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(prepared.price_consistent,over>=1)
    rawfeatures=m.features(prepared.q,prepared.p_ability)
    np.testing.assert_allclose(prepared[RAW_NAMES],rawfeatures,rtol=0,atol=1e-12)
    np.testing.assert_allclose(prepared.win_return_yen,np.rint(prepared.closing_win_odds*100)*prepared.y_win,rtol=0,atol=0)
    return {'original_rows':len(prepared),'original_races':int(prepared.race_id.nunique()),
            'price_excluded_races':int(prepared.loc[~prepared.price_consistent,'race_id'].nunique())}


def verify_models(score,prepared,predictions):
    valid=prepared.loc[prepared.price_consistent].sort_values(ORDER,kind='stable').reset_index(drop=True)
    expected_eval=valid.loc[valid.year.isin([2024,2025,2026])]
    align_exact(expected_eval,predictions,list(prepared.columns))
    records=[];maxerror=0.
    for year in [2024,2025,2026]:
        train=valid.loc[valid.year.between(2022,year-1)].copy()
        test=predictions.loc[predictions.year.eq(year)].copy()
        assert sorted(train.year.unique())==list(range(2022,year))
        assert train.race_date.max()<f'{year}-01-01'<=test.race_date.min()
        raw=m.features(train.q,train.p_ability);mean=raw.mean(0);sd=raw.std(0,ddof=0);zero=sd==0;sd[zero]=1
        saved={}
        for model,k in [('linear',2),('nonlinear',5)]:
            record=read(score/'models'/f'year_{year}'/f'{model}.json');saved[model]=record
            close(record,{'model':model,'year':year,'feature_order':RAW_NAMES[:k],'mean':mean[:k].tolist(),
                          'std':sd[:k].tolist(),'zero_std':zero[:k].tolist(),'ddof':0,'offset':'fixed log(q)',
                          'l2':.01,'initial':[0.]*k,'bounds':[[-5.,5.]]*k,
                          'options':{'maxiter':500,'ftol':1e-12,'gtol':1e-8},
                          'train_from':train.race_date.min(),'train_through':train.race_date.max(),
                          'train_rows':len(train),'train_races':int(train.race_id.nunique()),
                          'apply_from':test.race_date.min(),'apply_through':test.race_date.max(),
                          'apply_rows':len(test),'apply_races':int(test.race_id.nunique())})
            for key,cols in [('train_identity_sha256',[*KEYS,'race_date']),('train_feature_and_teacher_sha256',[*KEYS,'q','p_ability','y_win'])]:
                payload=train[cols].to_json(orient='split',index=False,double_precision=15)
                assert record[key]==hashlib.sha256(payload.encode()).hexdigest()
            theta=np.asarray(record['theta'],float);assert theta.shape==(k,) and (abs(theta)<=5).all()
            fun,gradient,kkt,_=m.objective_gradient(train,'q','p_ability','y_win',theta,record['mean'],record['std'])
            projected=theta-np.clip(theta-gradient,-5,5)
            optimizer=record['optimizer'];assert optimizer['success'] is True
            assert 0<=optimizer['iterations']<=500 and optimizer['evaluations']>=1
            assert np.isfinite(optimizer['elapsed_seconds']) and optimizer['elapsed_seconds']>=0
            close(optimizer,{'objective':fun,'gradient':gradient.tolist(),'projected_gradient':projected.tolist(),
                             'projected_gradient_inf':float(abs(projected).max()),'at_lower_bound':(theta==-5).tolist(),
                             'at_upper_bound':(theta==5).tolist()})
            probability,_,_,_=m.reconstruct(test,'q','p_ability',theta,record['mean'],record['std'])
            error=float(abs(probability-test['p_'+model].to_numpy(float)).max());assert error<=1e-12
            maxerror=max(maxerror,error)
            records.append({'year':year,'model':model,'objective':fun,'gradient_inf':float(abs(gradient).max()),
                            'projected_gradient_inf':float(abs(projected).max()),'KKT_inf':float(abs(kkt).max()),
                            'all_probabilities_reconstructed':True})
        assert saved['linear']['mean']==saved['nonlinear']['mean'][:2]
        assert saved['linear']['std']==saved['nonlinear']['std'][:2]
    close(read(score/'fit-ledger.json'),{'main_small_calibrator_fits':6,'new_booster_fits':0})
    return records,maxerror


def expected_gate(full,recent):
    def points(row):
        return {'roi_point_gt_one':row['roi'] is not None and row['roi']>1,'n_at_least_300':row['n']>=300,
                'purchase_days_at_least_50':row['days']>=50,'race_coverage_at_least_10pct':row['race_coverage']>=.1,
                'observed_hit_rate_at_least_20pct':row['hit_rate'] is not None and row['hit_rate']>=.2}
    whole=points(full);later=points(recent);ci=full['intervals']['roi']['ci']
    whole['multiplicity_roi_lower_gt_one']=ci is not None and ci[0]>1
    return {'all_period':whole,'recent_period':later,'historical_candidate':all(whole.values()) and all(later.values()),
            'can_adopt':False,'eligible_for_verdict':False}


def verify_metrics(score,frame):
    summary=read(score/'summary.json');periods=read(score/'periods.json');annual=read(score/'annual.json');decision=read(score/'decision.json')
    actual_bets=pd.read_parquet(score/'policy-bets.parquet');actual_days=pd.read_parquet(score/'policy-days.parquet')
    close(summary,{'cohort':{'rows':len(frame),'races':int(frame.race_id.nunique()),'days':int(frame.race_date.nunique()),
                             'from':frame.race_date.min(),'through':frame.race_date.max()},
                   'bootstrap':{'b':40000,'seed':20261107,'alpha':.05/55},'p_mev_used_as_feature':False,
                   'can_adopt':False,'new_booster_fits':0,'main_small_calibrator_fits':6})
    assert len(summary['policies'])==18 and len(periods)==54 and len(annual)==54 and len(decision['cells'])==18
    for model in ['linear','nonlinear']:close(summary['model_quality'][model],quality(frame,'p_'+model))
    for name,col in [('q','q'),('raw_ability','p_ability')]:close(summary['references'][name],quality(frame,col))
    for year in [2024,2025,2026]:
        part=frame.loc[frame.year.eq(year)];row=next(r for r in summary['annual_quality'] if r['year']==year)
        for model in ['linear','nonlinear']:close(row['models'][model],quality(part,'p_'+model))
        for name,col in [('q','q'),('raw_ability','p_ability')]:close(row['references'][name],quality(part,col))
    recent_frame=frame.loc[frame.year.ge(2025)]
    for model in ['linear','nonlinear']:close(summary['recent_quality']['models'][model],quality(recent_frame,'p_'+model))
    for name,col in [('q','q'),('raw_ability','p_ability')]:close(summary['recent_quality']['references'][name],quality(recent_frame,col))
    days=sorted(frame.race_date.unique());weights=np.random.default_rng(20261107).multinomial(len(days),np.full(len(days),1/len(days)),size=40000)
    all_bets=[];all_days=[];gates=[]
    universe=frame.assign(odds=frame.closing_win_odds)
    for model in ['linear','nonlinear']:
        for probability in [.2,.3,.4]:
            for ev in [1.,1.1,1.2]:
                name=f'{model}__win_ge_{round(probability*100):03d}__ev_ge_{round(ev*100):03d}'
                selected=m.select(universe,'p_'+model,probability,ev,'y_win')
                selected['return_yen']=np.rint(selected.odds*100)*selected.hit
                row=next(r for r in summary['policies'] if r['policy']==name)
                account=m.accounting(selected,frame);close(row,account)
                matrix=m.day_matrix(selected,days);intervals=m.policy_intervals(weights,matrix);close(row['intervals'],intervals)
                numeric_cols=['race_date','race_id','horse_number','horse_id','n','closing_win_odds']
                ledger=selected[numeric_cols].copy()
                ledger['policy']=name;ledger['model']=model;ledger['probability_threshold']=probability;ledger['ev_threshold']=ev
                ledger['p']=selected.p;ledger['ev']=selected.p*selected.odds;ledger['hit']=selected.hit.astype(int)
                ledger['return_yen']=selected.return_yen;ledger['stake_yen']=100;all_bets.append(ledger)
                for day,values in zip(days,matrix,strict=True):
                    all_days.append(dict(policy=name,model=model,race_date=day,**dict(zip(['count','hit','p_sum','gap_sum','return_yen'],values.tolist(),strict=True))))
                recent=None
                for period,mask in [('all',np.ones(len(frame),bool)),('early_2024',frame.year.eq(2024)),('recent_2025_2026',frame.year.ge(2025))]:
                    data=frame.loc[mask];part=selected.loc[selected.race_id.isin(data.race_id)]
                    expected=m.accounting(part,data);actual=next(r for r in periods if r['policy']==name and r['period']==period);close(actual,expected)
                    if period=='recent_2025_2026':recent=expected
                for year in [2024,2025,2026]:
                    data=frame.loc[frame.year.eq(year)];part=selected.loc[selected.race_id.isin(data.race_id)]
                    actual=next(r for r in annual if r['policy']==name and r['year']==year);close(actual,m.accounting(part,data))
                full={**account,'intervals':intervals};gate=expected_gate(full,recent);gates.append((model,gate))
                close(next(r for r in decision['cells'] if r['policy']==name),gate)
    ledger=pd.concat(all_bets,ignore_index=True).sort_values(['policy',*ORDER],kind='stable').reset_index(drop=True)
    pd.testing.assert_frame_equal(actual_bets[ledger.columns],ledger,check_exact=True,check_dtype=False)
    daily=pd.DataFrame(all_days)
    pd.testing.assert_frame_equal(actual_days[daily.columns],daily,check_exact=False,rtol=0,atol=1e-10,check_dtype=False)
    nll=m.paired_days(frame,'p_linear','p_nonlinear','y_win',days)
    nd=pd.read_parquet(score/'nll-days.parquet')
    assert nd.race_date.tolist()==days
    np.testing.assert_allclose(nd[['loss_difference','race_count']],nll,rtol=0,atol=1e-12)
    bootstrap=weights@nll;interval=m.ratio_interval(bootstrap[:,0],bootstrap[:,1]);difference=float(nll[:,0].sum()/nll[:,1].sum())
    accuracy=bool(difference<0 and interval['ci'] is not None and interval['ci'][1]<0)
    close(summary['paired_nll'],{'difference_nonlinear_minus_linear':difference,'interval':interval,'nonlinear_accuracy_supported':accuracy})
    any_candidate=any(g['historical_candidate'] for _,g in gates)
    joint=accuracy and any(model=='nonlinear' and g['historical_candidate'] for model,g in gates)
    close(decision,{'nonlinear_accuracy_supported':accuracy,'any_historical_candidate':any_candidate,
                    'nonlinear_joint_target_supported':joint,'can_adopt':False,'eligible_for_verdict':False})
    return {'policies':18,'periods':54,'annual':54,'bet_rows':len(ledger),'daily_rows':len(daily),'bootstrap_replicates':40000,
            'family':55,'paired_nll_difference':difference,'nonlinear_accuracy_supported':accuracy,
            'historical_candidates':sum(g['historical_candidate'] for _,g in gates),'nonlinear_joint_target_supported':joint}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','audit']);parser.add_argument('--score',type=Path,required=True);parser.add_argument('--primary-protocol',type=Path,required=True);args=parser.parse_args()
    score=args.score.resolve();parent=read(args.primary_protocol)
    paths={Path(__file__).resolve(),Path(__file__).with_name('numerics.py'),Path(__file__).with_name('test_math.py'),args.primary_protocol.resolve(),*[p for p in score.rglob('*') if p.is_file()]}
    for name,expected in parent['inputs_and_source_sha256'].items():
        file=Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(file)==expected,('primary_binding',name);paths.add(file.resolve())
    OUT.mkdir(exist_ok=True)
    if args.action=='freeze':
        write(OUT/'protocol.json',{'inputs_and_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},'new_fits':0,'DB_calls':0,'HTTP_calls':0});return
    own=read(OUT/'protocol.json')
    for name,expected in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==expected,('before',name)
    for name,expected in read(score/'files-sha256.json').items():assert sha(score/name)==expected
    prepared=pd.read_parquet(score/'prepared.parquet');predictions=pd.read_parquet(score/'predictions.parquet')
    preparation=verify_prepared(prepared);models,error=verify_models(score,prepared,predictions);metrics=verify_metrics(score,predictions)
    close(read(score/'summary.json'),preparation)
    for name,expected in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==expected,('after',name)
    result={'status':'PASS','prepared':preparation,'models':models,'maximum_probability_error':error,**metrics,
            'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(OUT/'protocol.json'),'bindings':len(own['inputs_and_source_sha256']),
            'pre_post_bindings_equal':True,'new_fits':0,'DB_calls':0,'HTTP_calls':0,'primary_source_imported':False,
            'base_cutoff_audit_inherited':'artifacts/highhit-nonlinear-market-inventory-20261107/input-period-review.json',
            'original_native_body_bytes_replayed':False,'can_adopt':False}
    write(OUT/'audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
