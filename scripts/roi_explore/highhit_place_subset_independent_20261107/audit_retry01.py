"""Frozen-file subset screen audit: exhaustive combinations, no DP import or fit."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_key]='1'
import argparse
import datetime as dt
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'artifacts/highhit-place-subset-independent-20261107'


def local(name):
    spec=importlib.util.spec_from_file_location('independent_subset_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

m=local('numerics');acc=local('accounting')
KEYS=['race_id','horse_id'];ORDER=['race_date','race_id','horse_number']
SOURCE_COLS=ORDER+['horse_id','n']+[f'{prefix}_{head}' for prefix in ['p','y'] for head in ['win','top2','top3','place']]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def close(actual,expected,path=''):
    if isinstance(expected,dict):
        for key,value in expected.items():close(actual[key],value,path+'.'+key)
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected),(path,len(actual),len(expected))
        for i,(x,y) in enumerate(zip(actual,expected,strict=True)):close(x,y,path+f'[{i}]')
    elif isinstance(expected,(float,np.floating)):
        assert actual is not None and np.isclose(actual,expected,rtol=0,atol=1e-9),(path,actual,expected)
    else:assert actual==expected,(path,actual,expected)


def aligned(a,b,cols,keys=KEYS):
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    x=a.sort_values(keys,kind='stable').reset_index(drop=True)[cols];y=b.sort_values(keys,kind='stable').reset_index(drop=True)[cols]
    pd.testing.assert_frame_equal(x,y,check_exact=True,check_dtype=False)


def verify_prepared(score):
    source=pd.read_parquet(ROOT/'artifacts/highhit-win-place-20261107/win_proxy.parquet',columns=SOURCE_COLS)
    source.race_date=pd.to_datetime(source.race_date).dt.strftime('%Y-%m-%d')
    raw=pd.read_parquet(score/'raw-forecast-inputs.parquet');aligned(source,raw,SOURCE_COLS)
    frame=pd.read_parquet(score/'prepared.parquet')
    renamed=source.rename(columns={'p_place':'p_original'})
    aligned(renamed,frame,list(renamed.columns))
    prices=pd.read_parquet(score/'raw-started-prices.parquet');assert prices.entry_status.eq('started').all()
    original=pd.read_parquet(ROOT/'artifacts/highhit-inventory-20261107/db-results.parquet',columns=prices.columns.tolist())
    original=original.loc[original.entry_status.eq('started') & original.race_id.isin(source.race_id)].copy()
    aligned(prices,original,prices.columns.tolist())
    prices.race_date=pd.to_datetime(prices.race_date).dt.strftime('%Y-%m-%d')
    joined=frame.merge(prices,on=KEYS,validate='one_to_one',suffixes=('','_raw'))
    assert len(joined)==len(frame)==261443 and frame.race_id.nunique()==19106
    assert np.array_equal(joined.race_date,joined.race_date_raw) and np.array_equal(joined.horse_number,joined.horse_number_raw)
    assert np.array_equal(joined.n,joined.n_started)
    assert np.array_equal(joined.closing_win_odds.to_numpy(float),joined.closing_win_odds_raw.to_numpy(float))
    for head,k in [('win',1),('top2',2),('top3',3)]:
        expected=(joined.result_status.eq('finished') & joined.finish_order.le(k)).astype(int)
        np.testing.assert_array_equal(joined['y_'+head],expected)
    assert not frame.duplicated(['race_id','horse_number']).any()
    assert frame.groupby('race_id').size().eq(frame.groupby('race_id').n.first()).all()
    assert frame.groupby('race_id').y_place.sum().eq(frame.groupby('race_id').k.first()).all()
    assert np.array_equal(frame.k,np.where(frame.n<=7,2,3))
    assert np.array_equal(frame.capped_quote,frame.closing_win_odds.eq(999.9))
    assert int(frame.capped_quote.sum())==5 and frame.loc[frame.capped_quote].race_id.nunique()==5
    codes,_=pd.factorize(frame.race_id,sort=True);inv=1/frame.closing_win_odds.to_numpy(float)
    over=np.bincount(codes,weights=inv)[codes]
    np.testing.assert_allclose(frame.market_overround,over,rtol=0,atol=1e-12)
    np.testing.assert_allclose(frame.q,inv/over,rtol=0,atol=1e-12)
    np.testing.assert_array_equal(frame.price_consistent,over>=1)
    assert frame.loc[~frame.price_consistent].race_id.nunique()==25
    np.testing.assert_array_equal(frame.price_exclusion_reason,np.where(frame.price_consistent,'','inverse_odds_sum_below_one'))
    reference_error=0.;logz_error=0.;raw_features=np.empty((len(frame),2));r0=np.empty(len(frame))
    clipped=np.zeros((len(frame),2),bool)
    for _,g in frame.groupby('race_id',sort=False):
        positions=g.index.to_numpy();k=int(g.k.iloc[0])
        features,p,z,counts=m.features(g.q,g.p_original,k)
        raw_features[positions]=features;r0[positions]=p
        reference_error=max(reference_error,float(abs(g.r0.to_numpy()-p).max()))
        logz_error=max(logz_error,float(abs(g.logz_r0.to_numpy()-z).max()))
        np.testing.assert_allclose(g.score_r0,np.log(g.q),rtol=0,atol=1e-12)
        clipped[positions,0]=np.clip(g.p_original,1e-12,1-1e-12).to_numpy()!=g.p_original.to_numpy()
        clipped[positions,1]=np.clip(p,1e-12,1-1e-12)!=p
        assert counts['original_logit_clipped']==int(g.original_logit_clipped.sum())
        assert counts['reference_logit_clipped']==int(g.r0_logit_clipped.sum())
    assert reference_error<=1e-12 and logz_error<=1e-11
    np.testing.assert_allclose(frame[['a','c']],raw_features,rtol=0,atol=1e-10)
    frame['oracle_a']=raw_features[:,0];frame['oracle_c']=raw_features[:,1]
    return frame,{'rows':len(frame),'races':19106,'price_excluded_races':25,'cap_rows':5,
                  'maximum_reference_probability_error':reference_error,'maximum_reference_logz_error':logz_error}


def verify_models(score,frame):
    predictions=pd.read_parquet(score/'predictions.parquet');valid=frame.loc[frame.price_consistent]
    expected=valid.loc[valid.year.isin([2025,2026])]
    aligned(expected,predictions,[c for c in frame.columns if not c.startswith('oracle_')])
    assert len(predictions)==77310 and predictions.race_id.nunique()==5607
    outputs=[];p_error=z_error=s_error=0.
    for year in [2025,2026]:
        train=valid.loc[valid.year.between(2021,year-1)].sort_values(ORDER,kind='stable')
        test=predictions.loc[predictions.year.eq(year)]
        assert sorted(train.year.unique())==list(range(2021,year))
        assert train.race_date.max()<f'{year}-01-01'<=test.race_date.min()
        # The saved a,c bytes are independently checked against exhaustive r0 above.
        raw=train[['a','c']].to_numpy(float);mean=raw.mean(0);sd=raw.std(0,ddof=0);zero=sd==0;sd[zero]=1
        race_inputs=[(np.log(g.q.to_numpy(float)),g[['a','c']].to_numpy(float),g.y_place.to_numpy(float),int(g.k.iloc[0])) for _,g in train.groupby('race_id',sort=False)]
        records={}
        for model,k in [('market',1),('plus_ability',2)]:
            record=read(score/'models'/f'year_{year}'/f'{model}.json');records[model]=record
            close(record,{'model':model,'year':year,'feature_order':['a','c'][:k],'mean':mean[:k].tolist(),'std':sd[:k].tolist(),
                          'zero_std':zero[:k].tolist(),'ddof':0,'offset':'fixed log(q)','logit_eps_features_only':1e-12,'l2':.01,
                          'initial':[0.]*k,'bounds':[[-5.,5.]]*k,'options':{'maxiter':500,'ftol':1e-12,'gtol':1e-8},
                          'train_from':train.race_date.min(),'train_through':train.race_date.max(),'train_rows':len(train),
                          'train_races':int(train.race_id.nunique()),'train_days':int(train.race_date.nunique()),
                          'apply_from':test.race_date.min(),'apply_through':test.race_date.max(),'apply_rows':len(test),
                          'apply_races':int(test.race_id.nunique())})
            for scope,data in [('train',train),('apply',test)]:
                close(record[scope+'_clip_counts'],{c:int(data[c].sum()) for c in ['original_logit_clipped','r0_logit_clipped']})
            for key,cols in [('train_identity_sha256',ORDER+['horse_id']),('train_feature_and_teacher_sha256',ORDER+['horse_id','q','p_original','r0','a','c','y_place'])]:
                assert record[key]==hashlib.sha256((train.assign(y_place=train.y_place.astype(float)) if key=='train_feature_and_teacher_sha256' else train)[cols].to_json(orient='split',index=False,double_precision=15).encode()).hexdigest()
            theta=np.asarray(record['theta']);assert len(theta)==k and np.isfinite(theta).all() and (abs(theta)<=5).all()
            objective,gradient,projected,_=m.objective(race_inputs,theta,record['mean'],record['std'])
            optimizer=record['optimizer'];assert optimizer['success'] is True
            assert 0<=optimizer['iterations']<=500 and optimizer['evaluations']>=1
            close(optimizer,{'objective':objective,'gradient':gradient.tolist(),'projected_gradient':projected.tolist(),'projected_gradient_inf':float(abs(projected).max())})
            for _,g in test.groupby('race_id',sort=False):
                z,p,_,scores=m.model(np.log(g.q.to_numpy(float)),g[['a','c']].to_numpy(float),theta,record['mean'],record['std'],int(g.k.iloc[0]))
                p_error=max(p_error,float(abs(g['p_'+model].to_numpy()-p).max()))
                z_error=max(z_error,float(abs(g['logz_'+model].to_numpy()-z).max()))
                s_error=max(s_error,float(abs(g['score_'+model].to_numpy()-scores).max()))
            outputs.append({'year':year,'model':model,'objective':objective,'projected_gradient_inf':float(abs(projected).max())})
        for key in ['mean','std','zero_std']:assert records['market'][key]==records['plus_ability'][key][:1]
    assert p_error<=1e-12 and z_error<=1e-10 and s_error<=1e-12
    close(read(score/'fit-ledger.json'),{'main_small_calibrator_fits':4,'new_booster_fits':0})
    return predictions,{'records':outputs,'maximum_inclusion_error':p_error,'maximum_logz_error':z_error,'maximum_score_error':s_error}


def verify_selection(score,predictions):
    selections=pd.read_parquet(score/'selection-keys.parquet');expected=[]
    assert not any(c.startswith('y_') or 'return' in c or 'official' in c for c in selections.columns)
    for model in ['market','plus_ability']:
        for threshold in [.5,.6,.7]:
            for gap in [0.,.05,.10]:
                name=f'{model}__place_ge_{round(threshold*100):03d}__gap_ge_{round(gap*100):03d}'
                p=predictions['p_'+model]
                chosen=predictions.loc[(p>=threshold)&((p-predictions.r0)>=gap)]
                part=chosen[ORDER+['horse_id','n','k','r0']].copy()
                part['policy']=name;part['model']=model;part['probability_threshold']=threshold;part['inclusion_gap_threshold']=gap
                part['p']=chosen['p_'+model];part['inclusion_gap']=part.p-part.r0;part['stake_yen']=100;expected.append(part)
    expected=pd.concat(expected,ignore_index=True).sort_values(['policy',*ORDER],kind='stable').reset_index(drop=True)
    pd.testing.assert_frame_equal(selections,expected,check_exact=True,check_dtype=False)
    receipt=read(score/'selection-before-settlement.json')
    close(receipt,{'prediction_sha256':sha(score/'predictions.parquet'),'selection_sha256':sha(score/'selection-keys.parquet'),
                   'official_value_parse_before_this_receipt':False})
    assert dt.datetime.fromisoformat(receipt['created_at_utc']).tzinfo is not None
    return selections


def verify_official(score,predictions,selections):
    official=pd.read_parquet(ROOT/'artifacts/highhit-win-place-20261107/place_official.parquet')
    universe=pd.read_parquet(score/'official-universe.parquet');bets=pd.read_parquet(score/'policy-bets.parquet');status=pd.read_parquet(score/'selection-settlement-status.parquet')
    assert len(official)==len(universe)==41542 and universe.race_id.nunique()==2995
    aligned(official,universe,[*KEYS,'race_date','horse_number','n','y_place','y_win','place_return_yen','win_return_yen'])
    aligned(predictions.loc[predictions.race_id.isin(universe.race_id)],universe,predictions.columns.tolist())
    raw=pd.read_parquet(ROOT/'artifacts/highhit-inventory-20261107/official-place.parquet')
    for rid,g in universe.groupby('race_id',sort=False):
        values=raw.loc[raw.race_id.eq(rid)];winners=set(g.loc[g.y_place.eq(1),'horse_number'])
        assert len(values)==len(winners) and set(values.horse_number)==winners and not values.horse_number.duplicated().any()
        paid={int(r.horse_number):Decimal(str(r.odds))*100 for r in values.itertuples()}
        assert all(v.is_finite() and v>=100 and v==v.to_integral_value() for v in paid.values())
        np.testing.assert_array_equal(g.place_return_yen,[float(paid.get(int(n),0)) for n in g.horse_number])
        np.testing.assert_array_equal(g.win_return_yen,np.rint(g.closing_win_odds*100)*g.y_win)
    expected=selections.merge(universe[KEYS+['y_place','y_win','p_win','place_return_yen','win_return_yen']],on=KEYS,how='left',validate='many_to_one',indicator=True)
    expected['settlement_status']=np.where(expected['_merge'].eq('both'),'official_complete','not_in_frozen_official_cohort')
    pd.testing.assert_frame_equal(status,expected.drop(columns='_merge'),check_exact=True,check_dtype=False)
    assert status.loc[status.settlement_status.ne('official_complete'),['y_place','y_win','place_return_yen','win_return_yen']].isna().all().all()
    expected=expected.loc[expected['_merge'].eq('both')].drop(columns='_merge').copy().reset_index(drop=True)
    expected['hit']=expected.y_place.astype(int);expected['return_yen']=expected.place_return_yen
    pd.testing.assert_frame_equal(bets,expected,check_exact=True,check_dtype=False)
    return universe,bets,status


def quality(frame,pcol,score=None,logz=None):
    p=frame[pcol].to_numpy(float);y=frame.y_place.to_numpy(float);c=np.clip(p,1e-15,1-1e-15)
    loss=-(y*np.log(c)+(1-y)*np.log1p(-c));race_bce=pd.Series(loss).groupby(frame.race_id.to_numpy()).mean()
    bins=np.minimum((p*20).astype(int),19)
    set_nll=None
    if score is not None:
        losses=[float(g[logz].iloc[0]-g[score].to_numpy(float)@g.y_place.to_numpy(float)) for _,g in frame.groupby('race_id',sort=False)]
        set_nll=float(np.mean(losses))
    return {'n':len(frame),'races':int(frame.race_id.nunique()),'days':int(frame.race_date.nunique()),
            'micro_bce':float(loss.mean()),'race_mean_bce':float(race_bce.mean()),'brier':float(((p-y)**2).mean()),
            'ece20':float(sum(abs(float((y-p)[bins==b].sum())) for b in range(20))/len(p)),
            'mean_p':float(p.mean()),'hit_rate':float(y.mean()),'set_nll':set_nll}


def quality_table(frame):
    return {'models':{model:quality(frame,'p_'+model,'score_'+model,'logz_'+model) for model in ['market','plus_ability']},
            'references':{'r0':quality(frame,'r0','score_r0','logz_r0'),'original':quality(frame,'p_original')}}


def gate(full,recent):
    def points(r):
        return {'roi_gt_one':r['roi'] is not None and r['roi']>1,'n_at_least_300':r['n']>=300,'days_at_least_50':r['days']>=50,
                'race_coverage_at_least_10pct':r['race_coverage'] is not None and r['race_coverage']>=.1,
                'hit_rate_at_least_50pct':r['hit_rate'] is not None and r['hit_rate']>=.5}
    whole=points(full);later=points(recent);ci=full['intervals']['roi']['ci']
    whole['corrected_roi_lower_gt_one']=ci is not None and ci[0]>1
    return {'full':whole,'recent_2026':later,'historical_candidate':all(whole.values()) and all(later.values()),'can_adopt':False}


def metrics(score,predictions,selections,universe,bets,status):
    summary=read(score/'summary.json');periods=read(score/'periods.json');annual=read(score/'annual.json');decision=read(score/'decision.json')
    assert len(summary['policies'])==18 and len(periods)==54 and len(annual)==36 and len(decision['cells'])==18
    close(summary,{'cohort':{'quality_rows':len(predictions),'quality_races':5607,'quality_days':179,'official_rows':41542,'official_races':2995,'official_days':179},
                   'quality':{'all_label':quality_table(predictions),'official_diagnostic':quality_table(universe)},
                   'bootstrap':{'b':40000,'seed':20261107,'alpha':.05/55,'common_days':179},
                   'selection_gap_is_ev':False,'can_adopt':False,'new_booster_fits':0,'main_small_calibrator_fits':4})
    for year in [2025,2026]:
        row=next(r for r in summary['quality']['annual'] if r['year']==year)
        close(row,{'all_label':quality_table(predictions.loc[predictions.year.eq(year)]),
                   'official_diagnostic':quality_table(universe.loc[universe.year.eq(year)])})
    days=sorted(predictions.race_date.unique());weights=np.random.default_rng(20261107).multinomial(len(days),np.full(len(days),1/len(days)),size=40000)
    daily_rows=[];gates=[]
    for row in summary['policies']:
        name=row['policy'];chosen=bets.loc[bets.policy.eq(name)];full=acc.account(chosen,universe);close(row,full)
        matrix=acc.daily(chosen,days);count,hit,_,gap,returns=(weights@matrix).T
        intervals={'roi':m.ratio_interval(returns,count*100),'hit_rate':m.ratio_interval(hit,count),'gap':m.ratio_interval(gap,count)}
        close(row['intervals'],intervals)
        for day,value in zip(days,matrix,strict=True):daily_rows.append(dict(policy=name,model=row['model'],race_date=day,**dict(zip(['count','hit','p_sum','gap_sum','return_yen'],value.tolist(),strict=True))))
        recent=None
        for period,year in [('all',None),('2025',2025),('recent_2026',2026)]:
            population=universe if year is None else universe.loc[universe.year.eq(year)]
            part=chosen.loc[chosen.race_id.isin(population.race_id)];account=acc.account(part,population)
            close(next(r for r in periods if r['policy']==name and r['period']==period),account)
            if year is not None:close(next(r for r in annual if r['policy']==name and r['year']==year),account)
            if year==2026:recent=account
        selected=selections.loc[selections.policy.eq(name)]
        close(next(r for r in summary['selection_coverage'] if r['policy']==name),{'all_label':{'n':len(selected),'races':int(selected.race_id.nunique()),'days':int(selected.race_date.nunique()),
              'race_coverage':selected.race_id.nunique()/5607,'day_coverage':selected.race_date.nunique()/179},'official_selected_n':len(chosen),'unsettled_n':len(selected)-len(chosen)})
        win=chosen.copy();win['hit']=win.y_win;win['return_yen']=win.win_return_yen;win['p']=win.p_win
        close(next(r for r in summary['same_horse_win_proxy_diagnostic'] if r['policy']==name),acc.account(win,universe))
        criterion=gate({**full,'intervals':intervals},recent);gates.append((row['model'],criterion));close(next(r for r in decision['cells'] if r['policy']==name),criterion)
    actual=pd.read_parquet(score/'policy-days.parquet');expected=pd.DataFrame(daily_rows)
    pd.testing.assert_frame_equal(actual[expected.columns],expected,check_exact=False,rtol=0,atol=1e-10,check_dtype=False)
    losses=[]
    for model in ['market','plus_ability']:
        p=np.clip(predictions['p_'+model].to_numpy(float),1e-15,1-1e-15);y=predictions.y_place.to_numpy(float)
        losses.append(-(y*np.log(p)+(1-y)*np.log1p(-p)))
    race=predictions[KEYS[:1]+['race_date']].copy();race['difference']=losses[1]-losses[0]
    race=race.groupby(['race_id','race_date'],sort=False).difference.mean().reset_index();race['race_count']=1
    daily=race.groupby('race_date').agg(loss_difference=('difference','sum'),race_count=('race_count','sum')).reindex(days)
    bce=pd.read_parquet(score/'bce-days.parquet');assert bce.race_date.tolist()==days
    np.testing.assert_allclose(bce[['loss_difference','race_count']],daily.to_numpy(),rtol=0,atol=1e-12)
    reps=weights@daily.to_numpy();ci=m.ratio_interval(reps[:,0],reps[:,1]);difference=float(race.difference.mean())
    supported=bool(difference<0 and ci['ci'] is not None and ci['ci'][1]<0)
    close(summary['primary_bce'],{'difference_plus_ability_minus_market':difference,'interval':ci,'accuracy_supported':supported})
    any_candidate=any(g['historical_candidate'] for _,g in gates);joint=supported and any(model=='plus_ability' and g['historical_candidate'] for model,g in gates)
    close(decision,{'accuracy_supported':supported,'any_historical_candidate':any_candidate,'ability_joint_target_supported':joint,'can_adopt':False,'eligible_for_verdict':False})
    return {'policies':18,'periods':54,'annual':36,'all_selection_rows':len(selections),'official_bet_rows':len(bets),'unsettled_rows':int(status.settlement_status.ne('official_complete').sum()),
            'bootstrap_replicates':40000,'family':55,'paired_race_BCE_difference':difference,'accuracy_supported':supported,
            'historical_candidates':sum(g['historical_candidate'] for _,g in gates),'ability_joint_target_supported':joint}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','audit']);parser.add_argument('--score',type=Path,required=True);parser.add_argument('--primary-protocol',type=Path,required=True);args=parser.parse_args()
    score=args.score.resolve();primary=read(args.primary_protocol)
    paths={Path(__file__).resolve(),args.primary_protocol.resolve(),*[p for p in Path(__file__).parent.glob('*.py')],*[p for p in score.rglob('*') if p.is_file()],OUT/'numerics-tests-first.json'}
    for name,expected in primary['inputs_and_source_sha256'].items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name;assert sha(path)==expected,('primary',name);paths.add(path.resolve())
    paths.update({Path(__file__).with_name('audit.py'),OUT/'protocol.json',OUT/'execution.json',OUT/'execution.log',OUT/'digest-label-type-diagnosis.json',OUT/'retry01-source-proof.json'})
    if args.action=='freeze':
        write(OUT/'protocol-retry01.json',{'inputs_and_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},'new_fits':0,'DB_calls':0,'HTTP_calls':0});return
    own=read(OUT/'protocol-retry01.json')
    for name,expected in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==expected,('before',name)
    for name,expected in read(score/'files-sha256.json').items():assert sha(score/name)==expected
    frame,preparation=verify_prepared(score);predictions,models=verify_models(score,frame);selections=verify_selection(score,predictions)
    universe,bets,status=verify_official(score,predictions,selections);evaluation=metrics(score,predictions,selections,universe,bets,status)
    for name,expected in own['inputs_and_source_sha256'].items():assert sha(ROOT/name)==expected,('after',name)
    result={'status':'PASS','prepared':preparation,'models':models,**evaluation,'protocol_sha256':sha(OUT/'protocol-retry01.json'),
            'source_sha256':sha(Path(__file__)),'bindings':len(own['inputs_and_source_sha256']),'pre_post_bindings_equal':True,'digest_label_serialization_retry':True,'original_failed_execution':'execution.json',
            'primary_DP_imported':False,'new_fits':0,'DB_calls':0,'HTTP_calls':0,'can_adopt':False,
            'base_cutoff_audit_inherited':'artifacts/highhit-place-subset-inventory-20261107/independent-input-period-review.json'}
    write(OUT/'audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
