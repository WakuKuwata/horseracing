"""Independent frozen-file return screen audit: no primary imports or optimization."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse
import datetime as dt
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'artifacts/highhit-place-return-independent-20261107'


def module(name):
    spec=importlib.util.spec_from_file_location('independent_mean_'+name,Path(__file__).with_name(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

m=module('numerics');acc=module('accounting')
KEYS=['race_id','horse_id'];ORDER=['race_date','race_id','horse_number'];MODELS={'market_mean':['a','b'],'ability_mean':['a','b','c']}
SAFE=ORDER+['horse_id','n','k','year','closing_win_odds','q','r0','p_original','a','c','p_plus_ability','p_win','price_consistent','capped_quote']
ORIGIN=ROOT/'artifacts/highhit-place-subset-20261107/score/predictions.parquet'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def close(actual,expected,path=''):
    if isinstance(expected,dict):
        for k,v in expected.items():close(actual[k],v,path+'.'+k)
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected),(path,len(actual),len(expected))
        for i,(x,y) in enumerate(zip(actual,expected,strict=True)):close(x,y,path+f'[{i}]')
    elif isinstance(expected,(float,np.floating)):
        assert actual is not None and np.isclose(actual,expected,rtol=0,atol=1e-9),(path,actual,expected)
    else:assert actual==expected,(path,actual,expected)


def align(a,b,cols,keys=KEYS):
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    a=a.sort_values(keys,kind='stable').reset_index(drop=True)[cols];b=b.sort_values(keys,kind='stable').reset_index(drop=True)[cols]
    pd.testing.assert_frame_equal(a,b,check_exact=True,check_dtype=False)


def official_verify(frame,year):
    original=pd.read_parquet(ROOT/'artifacts/highhit-win-place-20261107/place_official.parquet',filters=[('race_date','>=',f'{year}-01-01'),('race_date','<=',f'{year}-12-31')])
    assert len(frame)==len(original)
    align(original,frame,[*KEYS,'race_date','horse_number','n','y_place','y_win','place_return_yen','win_return_yen'])
    labels=pd.read_parquet(ORIGIN,columns=[*KEYS,'race_date','horse_number','y_place','y_win'],filters=[('year','==',year)])
    labels=labels.loc[labels.race_id.isin(frame.race_id)]
    align(labels,frame,labels.columns.tolist())
    raw=pd.read_parquet(ROOT/'artifacts/highhit-inventory-20261107/official-place.parquet',filters=[('race_id','>=',f'{year}00000000'),('race_id','<=',f'{year}99999999')])
    for rid,g in frame.groupby('race_id',sort=False):
        paid=raw.loc[raw.race_id.eq(rid)];winners=set(g.loc[g.y_place.eq(1),'horse_number'])
        assert len(paid)==len(winners) and set(paid.horse_number)==winners and not paid.horse_number.duplicated().any()
        lookup={int(r.horse_number):Decimal(str(r.odds))*100 for r in paid.itertuples()}
        assert all(v.is_finite() and v>=100 and v==v.to_integral_value() for v in lookup.values())
        np.testing.assert_array_equal(g.place_return_yen,[float(lookup.get(int(n),0)) for n in g.horse_number])
        np.testing.assert_array_equal(g.win_return_yen,np.rint(g.closing_win_odds*100)*g.y_win)
    assert frame.groupby('race_id').size().eq(frame.groupby('race_id').n.first()).all()
    assert frame.groupby('race_id').y_place.sum().eq(frame.groupby('race_id').k.first()).all()


def preparation_models(score):
    prepared=pd.read_parquet(score/'prepared-forecast-inputs.parquet');source=pd.read_parquet(ORIGIN,columns=SAFE)
    align(source,prepared,SAFE);assert set(prepared.columns)==set(SAFE+['b'])
    np.testing.assert_array_equal(prepared.b,np.log(prepared.n/prepared.k))
    assert len(prepared)==77310 and prepared.race_id.nunique()==5607
    train=pd.read_parquet(score/'training-official-universe.parquet');future=pd.read_parquet(score/'predictions.parquet');training_prediction=pd.read_parquet(score/'training-predictions.parquet')
    assert train.year.eq(2025).all() and future.year.eq(2026).all()
    assert len(train)==11189 and train.race_id.nunique()==797 and train.race_date.nunique()==109
    assert len(future)==31079 and future.race_id.nunique()==2251 and future.race_date.nunique()==70
    align(prepared.loc[prepared.race_id.isin(train.race_id)],train,prepared.columns.tolist())
    align(prepared.loc[prepared.year.eq(2026)],future,prepared.columns.tolist())
    align(train,training_prediction,train.columns.tolist());official_verify(train,2025)
    raw=train[['a','b','c']].to_numpy(float);means=raw.mean(0);std=raw.std(0);zero=std==0;std[zero]=1
    records=[];mu_error=0.;saved={}
    for model,names in MODELS.items():
        k=len(names);record=read(score/'models'/f'{model}.json');saved[model]=record
        close(record,{'model':model,'feature_order':['intercept',*names],'mean':means[:k].tolist(),'std':std[:k].tolist(),'zero_std':zero[:k].tolist(),'ddof':0,
                      'l2_slopes_only':.01,'intercept_penalty':0.,'bounds':[[-5.,5.]]*(k+1),'initial':[0.]*(k+1),'options':{'maxiter':500,'ftol':1e-12,'gtol':1e-8},
                      'train_year':2025,'apply_year':2026,'train_from':train.race_date.min(),'train_through':train.race_date.max(),'train_rows':len(train),
                      'train_races':797,'train_days':109,'apply_from':future.race_date.min(),'apply_through':future.race_date.max(),'apply_rows':len(future),'apply_races':2251})
        assert record['train_through']<'2026-01-01'<=record['apply_from']
        teacher=train.place_return_yen.to_numpy(float)/100
        for key,frame,cols in [('train_identity_sha256',train,ORDER+['horse_id']),('train_features_teacher_sha256',train.assign(gross_teacher=teacher),ORDER+['horse_id','a','b','c','gross_teacher'])]:
            digest=hashlib.sha256(frame[cols].to_json(orient='split',index=False,double_precision=15).encode()).hexdigest();assert record[key]==digest,key
        theta=np.asarray(record['theta'],float);assert len(theta)==k+1 and (abs(theta)<=5).all()
        objective,gradient,projected,train_mu=m.objective(train[names],teacher,train.race_id,theta,record['mean'],record['std'])
        optimizer=record['optimizer'];assert optimizer['success'] is True and 0<=optimizer['iterations']<=500 and optimizer['evaluations']>=1
        close(optimizer,{'objective':objective,'gradient':gradient.tolist(),'projected_gradient':projected.tolist(),'projected_gradient_inf':float(abs(projected).max())})
        mu,_,_=m.predict(future[names],theta,record['mean'],record['std']);assert np.isfinite(mu).all() and (mu>0).all()
        error=max(float(abs(train_mu-training_prediction['mu_'+model].to_numpy()).max()),float(abs(mu-future['mu_'+model].to_numpy()).max()))
        assert error<=1e-10;mu_error=max(mu_error,error)
        records.append({'model':model,'objective':objective,'projected_gradient_inf':float(abs(projected).max())})
    for key in ['mean','std','zero_std']:assert saved['market_mean'][key]==saved['ability_mean'][key][:2]
    close(read(score/'fit-ledger.json'),{'real_small_mean_fits':2,'new_probability_fits':0,'new_booster_fits':0})
    return prepared,training_prediction,future,{'records':records,'maximum_mu_error':mu_error}


def selection_settlement(score,future):
    selections=pd.read_parquet(score/'selection-keys.parquet');parts=[]
    for model in MODELS:
        for threshold in [.5,.6,.7]:
            for gross in [1.,1.1,1.2]:
                name=f'{model}__place_ge_{round(threshold*100):03d}__gross_ge_{round(gross*100):03d}'
                chosen=future.loc[(future.p_plus_ability>=threshold)&(future['mu_'+model]>=gross)]
                part=chosen[ORDER+['horse_id','n','k']].copy();part['policy']=name;part['model']=model
                part['probability_threshold']=threshold;part['gross_threshold']=gross;part['p']=chosen.p_plus_ability;part['mu']=chosen['mu_'+model];part['stake_yen']=100;parts.append(part)
    expected=pd.concat(parts,ignore_index=True).sort_values(['policy',*ORDER],kind='stable').reset_index(drop=True)
    pd.testing.assert_frame_equal(selections,expected,check_exact=True,check_dtype=False)
    assert not any(c.startswith('y_') or 'return' in c or 'official' in c for c in selections.columns)
    receipt=read(score/'selection-before-settlement.json')
    close(receipt,{'predictions_sha256':sha(score/'predictions.parquet'),'selection_sha256':sha(score/'selection-keys.parquet'),
                   'evaluation2026_settlement_values_read_before_receipt':False,'historical_outcomes_previously_inspected':True})
    assert dt.datetime.fromisoformat(receipt['created_at_utc']).tzinfo is not None
    universe=pd.read_parquet(score/'official-universe.parquet');bets=pd.read_parquet(score/'policy-bets.parquet');status=pd.read_parquet(score/'selection-settlement-status.parquet')
    assert len(universe)==30353 and universe.race_id.nunique()==2198 and universe.race_date.nunique()==70
    align(future.loc[future.race_id.isin(universe.race_id)],universe,future.columns.tolist());official_verify(universe,2026)
    outcomes=universe[KEYS+['y_place','y_win','p_win','place_return_yen','win_return_yen']]
    expected=selections.merge(outcomes,on=KEYS,how='left',validate='many_to_one',indicator=True)
    expected['settlement_status']=np.where(expected['_merge'].eq('both'),'official_complete','not_in_frozen_official_cohort')
    pd.testing.assert_frame_equal(status,expected.drop(columns='_merge'),check_exact=True,check_dtype=False)
    assert status.loc[status.settlement_status.ne('official_complete'),['y_place','place_return_yen','win_return_yen']].isna().all().all()
    expected=expected.loc[expected['_merge'].eq('both')].drop(columns='_merge').reset_index(drop=True)
    expected['hit']=expected.y_place.astype(int);expected['return_yen']=expected.place_return_yen
    pd.testing.assert_frame_equal(bets,expected,check_exact=True,check_dtype=False)
    return selections,universe,bets,status


def mean_diagnostic(frame,model):
    mu=frame['mu_'+model].to_numpy(float);target=frame.place_return_yen.to_numpy(float)/100
    bins=[];bounds=[0.,.5,.75,1.,1.1,1.2,1.5,2.,np.inf]
    for lo,hi in zip(bounds[:-1],bounds[1:],strict=True):
        mask=(mu>=lo)&(mu<hi);bins.append({'lower':lo,'upper':None if np.isinf(hi) else hi,'n':int(mask.sum()),
                                        'mean_realized_gross':float(target[mask].mean()) if mask.any() else None,'mean_mu':float(mu[mask].mean()) if mask.any() else None})
    loss=mu-target*np.log(mu)
    return {'n':len(frame),'races':int(frame.race_id.nunique()),'mean_realized_gross':float(target.mean()),'mean_mu':float(mu.mean()),
            'race_mean_quasi_loss':float(pd.Series(loss).groupby(frame.race_id.to_numpy()).mean().mean()),'bins':bins}


def criteria(row):
    ci=row['intervals']['roi']['ci']
    checks={'roi_gt_one':row['roi'] is not None and row['roi']>1,'corrected_roi_lower_gt_one':ci is not None and ci[0]>1,
            'n_at_least_300':row['n']>=300,'purchase_days_at_least_50':row['days']>=50,'hit_rate_at_least_50pct':row['hit_rate'] is not None and row['hit_rate']>=.5,
            'official_race_coverage_at_least_10pct':row['race_coverage'] is not None and row['race_coverage']>=.1}
    return {'checks':checks,'single_year_diagnostic_pass':all(checks.values()),'multi_period_condition_met':False,'joint_candidate':False,'can_adopt':False}


def metrics(score,training,future,selections,universe,bets,status):
    summary=read(score/'summary.json');months=read(score/'months.json');decision=read(score/'decision.json')
    close(summary,{'cohort':{'forecast_rows':31079,'forecast_races':2251,'forecast_days':70,'official_rows':30353,'official_races':2198,'official_days':70},
                   'bootstrap':{'b':40000,'seed':20261107,'alpha':.05/54,'common_all_forecast_days':70},'mean_fit_count':2,'new_probability_fits':0,'new_booster_fits':0,
                   'multi_period_condition_met':False,'joint_candidate':False,'can_adopt':False,
                   'training_scope':{'year':2025,'rows':11189,'races':797,'days':109,'from':training.race_date.min(),'through':training.race_date.max()}})
    assert len(summary['policies'])==len(decision['cells'])==18
    for scope,data in [('training2025',training),('evaluation2026',universe)]:
        for model in MODELS:close(summary['mean_diagnostics'][scope][model],mean_diagnostic(data,model))
    days=sorted(future.race_date.unique());weights=np.random.default_rng(20261107).multinomial(len(days),np.full(len(days),1/len(days)),size=40000)
    month_keys=sorted(universe.race_date.str[:7].unique());assert len(month_keys)==8 and len(months)==18*8
    policy_names={f'{model}__place_ge_{p:03d}__gross_ge_{gross:03d}' for model in MODELS for p in [50,60,70] for gross in [100,110,120]}
    assert {x['policy'] for x in summary['policies']}==policy_names
    days_rows=[];passed=0
    for row in summary['policies']:
        name=row['policy'];chosen=bets.loc[bets.policy.eq(name)];full=acc.account(chosen,universe)
        mean_mu=float(chosen.mu.mean()) if len(chosen) else None
        close(row,{**full,'mean_mu':mean_mu,'predicted_minus_realized_gross':float((chosen.mu-chosen.return_yen/100).mean()) if len(chosen) else None})
        matrix=np.zeros((len(days),6));lookup={d:i for i,d in enumerate(days)}
        for day,g in chosen.groupby('race_date'):
            matrix[lookup[day]]=[len(g),g.hit.sum(),g.p.sum(),g.mu.sum(),(g.mu-g.return_yen/100).sum(),g.return_yen.sum()]
        count,hit,_,_,gross_error,returns=(weights@matrix).T
        intervals={'roi':m.interval(returns,count*100),'hit_rate':m.interval(hit,count),'predicted_minus_realized_gross':m.interval(gross_error,count)}
        close(row['intervals'],intervals)
        for day,values in zip(days,matrix,strict=True):days_rows.append(dict(policy=name,model=row['model'],race_date=day,**dict(zip(['count','hit','p_sum','mu_sum','gross_error_sum','return_yen'],values.tolist(),strict=True))))
        for month in month_keys:
            population=universe.loc[universe.race_date.str.startswith(month)];part=chosen.loc[chosen.race_date.str.startswith(month)]
            close(next(r for r in months if r['policy']==name and r['month']==month),{**acc.account(part,population),'mean_mu':float(part.mu.mean()) if len(part) else None})
        all_selected=selections.loc[selections.policy.eq(name)]
        close(next(r for r in summary['selection_coverage'] if r['policy']==name),{'all_forecast_selected_n':len(all_selected),'all_forecast_selected_races':int(all_selected.race_id.nunique()),
              'all_forecast_selected_days':int(all_selected.race_date.nunique()),'all_forecast_race_coverage':all_selected.race_id.nunique()/2251,
              'all_forecast_day_coverage':all_selected.race_date.nunique()/70,'official_selected_n':len(chosen),'unsettled_n':len(all_selected)-len(chosen)})
        win=chosen.copy();win['hit']=win.y_win;win['return_yen']=win.win_return_yen;win['p']=win.p_win
        close(next(r for r in summary['same_horse_win_proxy_diagnostic'] if r['policy']==name),acc.account(win,universe))
        gate=criteria({**full,'intervals':intervals});passed+=gate['single_year_diagnostic_pass'];close(next(r for r in decision['cells'] if r['policy']==name),gate)
    expected=pd.DataFrame(days_rows);actual=pd.read_parquet(score/'policy-days.parquet')
    pd.testing.assert_frame_equal(actual[expected.columns],expected,check_exact=False,rtol=0,atol=1e-10,check_dtype=False)
    close(decision,{'any_single_year_diagnostic_pass':passed>0,'multi_period_condition_met':False,'joint_candidate':False,'can_adopt':False,'eligible_for_verdict':False})
    return {'policies':18,'months':144,'daily_rows':len(expected),'selection_rows':len(selections),'official_bet_rows':len(bets),
            'unsettled_rows':int(status.settlement_status.ne('official_complete').sum()),'bootstrap_replicates':40000,'family':54,'single_year_diagnostic_passes':passed,
            'multi_period_condition_met':False,'joint_candidate':False,'can_adopt':False}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','audit']);parser.add_argument('--score',type=Path,required=True);parser.add_argument('--primary-protocol',type=Path,required=True);args=parser.parse_args()
    score=args.score.resolve();primary=read(args.primary_protocol)
    paths={Path(__file__).resolve(),args.primary_protocol.resolve(),*[p for p in Path(__file__).parent.glob('*.py')],*[p for p in score.rglob('*') if p.is_file()],OUT/'numerics-tests-first.json'}
    for name,digest in primary['inputs_and_source_sha256'].items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name;assert sha(path)==digest,('primary_binding',name);paths.add(path.resolve())
    if args.action=='freeze':write(OUT/'protocol.json',{'inputs_and_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},'new_fits':0,'DB_calls':0,'HTTP_calls':0});return
    own=read(OUT/'protocol.json')
    for name,digest in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==digest,('before',name)
    for name,digest in read(score/'files-sha256.json').items():assert sha(score/name)==digest
    _,training,future,models=preparation_models(score);selections,universe,bets,status=selection_settlement(score,future)
    result=metrics(score,training,future,selections,universe,bets,status)
    for name,digest in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==digest,('after',name)
    result.update(status='PASS',models=models,source_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'protocol.json'),bindings=len(own['inputs_and_source_sha256']),
                  pre_post_bindings_equal=True,primary_source_imported=False,new_fits=0,DB_calls=0,HTTP_calls=0)
    write(OUT/'audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
