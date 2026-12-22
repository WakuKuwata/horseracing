"""Synthetic-only quarter boundaries, prior maps/weights and accounting checks."""
from common import OWN, ROOT, sha, write, sources
import numpy as np
import pandas as pd
from features_oracle import (MAIN, ANNUAL, JULY, train_slice, target_slice,
    quarter_start, next_quarter, category_maps, weight_vector, input_signature, route)
from metrics_oracle import accuracy, policy_pair


def fixture():
    days = ['2018-12-31','2019-01-01','2019-03-31','2019-04-01','2019-06-30','2019-07-01','2019-09-30','2019-10-01','2020-01-01','2026-01-01','2026-06-21']
    rows = [(str(i),str(h),pd.Timestamp(d),int(d[:4]),2.+h,'A' if i<3 else 'B',h==0) for i,d in enumerate(days) for h in range(3)]
    frame = pd.DataFrame(rows, columns=['race_id','horse_id','race_date','year','odds','cat','won'])
    oof = frame.loc[frame.year.between(2019,2025), ['race_id','horse_id','year']].copy()
    oof['p_oof'] = .4
    oof['oof_train_through'] = oof.pop('year')-1
    return frame, oof


def rejects(call):
    try: call()
    except (AssertionError, ValueError, TypeError): return
    raise AssertionError('Invalid input not rejected')


def run():
    cases=[]; frame,oof=fixture()
    assert len(MAIN)==22 and len(ANNUAL)==8 and JULY=='2026-07-01'
    assert len(set(MAIN+ANNUAL+(JULY,)))==31
    cases.append('fixed22main8annual1Julycutoffs')
    assert quarter_start('2019-03-31')=='2019-01-01' and quarter_start('2019-04-01')=='2019-04-01'
    assert next_quarter('2019-10-01')=='2020-01-01'
    cases.append('quarter_and_year_boundaries')
    train=train_slice(frame,'2019-04-01'); target=target_slice(frame,'2019-04-01')
    assert train.race_date.max()==pd.Timestamp('2019-03-31') and target.race_date.min()==pd.Timestamp('2019-04-01') and target.race_date.max()==pd.Timestamp('2019-06-30')
    assert not set(train.race_id)&set(target.race_id)
    cases.append('strict_before_cutoff_halfopen_target')
    shuffled=frame.iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(train_slice(shuffled,'2019-04-01'),train.iloc[::-1].reset_index(drop=True),check_exact=True)
    cases.append('original_row_order_not_chronologically_resorted')
    assert category_maps(train,['cat'])=={'cat':{'A':0}}
    assert category_maps(train_slice(frame,'2019-07-01'),['cat'])=={'cat':{'A':0,'B':1}}
    cases.append('maps_refit_prior_observed_order_only')
    changed=frame.copy();future=changed.race_date.ge(pd.Timestamp('2019-04-01'))
    changed.loc[future,'cat']='FUTURE';changed.loc[future,'won']=False;changed.loc[future,'odds']=np.nan
    bad_oof=oof.copy();bad_oof.loc[bad_oof.race_id.isin(frame.loc[future,'race_id']),'oof_train_through']=9999
    assert input_signature(frame,oof,'2019-04-01',['cat'])==input_signature(changed,bad_oof,'2019-04-01',['cat'])
    cases.append('future_labels_categories_odds_OOF_cannot_change_earlier_train_inputs')
    w,info=weight_vector(train,oof)
    assert w[:3].tobytes()==np.ones(3).tobytes() and abs(w[3:].mean()-1)<1e-15
    assert info['neutral_rows']==3 and info['informative_rows']==6
    cases.append('OOF_complete_race_informative_mean1_missing_neutral1')
    partial=oof.iloc[1:].copy();pw,pi=weight_vector(train,partial)
    assert (pw[3:6]==1).all() and pi['neutral_rows']==6
    cases.append('partial_OOF_race_all_neutral')
    july=train_slice(frame,JULY);jw,_=weight_vector(july,oof)
    assert (jw[july.year.eq(2026)]==1).all()
    cases.append('2026_no_registered_OOF_exact_neutral1')
    bad=oof.copy();bad.loc[bad.index[0],'oof_train_through']=2019
    rejects(lambda:weight_vector(train,bad));cases.append('sameyear_OOF_teacher_rejected')
    bad=oof.copy();bad.loc[bad.index[0],'p_oof']=2
    rejects(lambda:weight_vector(train,bad));cases.append('invalid_probability_rejected')
    rejects(lambda:weight_vector(train,pd.concat([oof,oof.iloc[:1]],ignore_index=True)))
    cases.append('selected_duplicate_OOF_keys_rejected')
    rejects(lambda:train_slice(frame,'2026-10-01'));cases.append('unregistered_Oct2026_refresh_rejected')
    invalid=frame.copy();invalid.loc[0,'race_date']=pd.NaT
    rejects(lambda:train_slice(invalid,'2019-04-01'));cases.append('missing_calendar_date_rejected')
    for year in range(2019,2027):
        pd.testing.assert_frame_equal(train_slice(frame,f'{year}-01-01'),frame.loc[frame.year.lt(year)].reset_index(drop=True),check_exact=True)
    cases.append('all8Jan_date_year_filter_equivalence')
    rt=route(frame.loc[frame.year.eq(2019)].reset_index(drop=True))
    assert rt.reuse_annual.tolist()==[True]*6+[False]*15
    cases.append('Q1_annual_reuse_vs_quarterly_routing')
    rp=route(frame.tail(3).assign(race_date=pd.Timestamp('2026-10-31')),replay=True)
    assert rp.model_cutoff.eq(JULY).all() and rp.schedule_role.eq('frozen_july_diagnostic').all()
    cases.append('October_replay_fixed_July_model_not_annual_or_Octupdate')
    f=pd.DataFrame({'race_id':['a']*3+['b']*3,'horse_id':['a1','a2','a3','b1','b2','b3'],'horse_number':[1,2,3]*2,'race_date':pd.to_datetime(['2020-01-01']*3+['2020-01-02']*3),'year':[2020]*6,'odds':[3.,6.,10.]*2,'payout_yen':[300.,0.,0.]*2,'y_win':[1,0,0]*2,'y_top2':[1,1,0]*2,'y_top3':[1,1,1]*2,'complete_results':[True]*6})
    for arm,p in [('control',[.4,.3,.3]),('static',[.5,.3,.2]),('variant',[.6,.25,.15])]: f[arm+'_p']=p*2
    assert accuracy(f,40)['contrasts']['variant_minus_static']['differences']['winner_nll']<0
    for policy in ('budget1000','flat100'):
        stats,records=policy_pair(f,policy,40);assert records['variant'][1].sum()>0 and stats['contrasts']['variant_minus_static']['undefined_roi_replicates']==0
    assert accuracy(f.iloc[:3].reset_index(drop=True),40)['contrasts']['variant_minus_static']['nll_difference_family95_ci'] is None
    cases.append('independent_purchase_and_daybootstrap_single_day_unknown')
    write(OWN/'selftest.json',{'status':'PASS','synthetic_cases':len(cases),'cases':cases,'new_fits':0,'historical_scores':0,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources()}})
    print(f'PASS independent synthetic {len(cases)} cases; historical scores0/fits0',flush=True)

if __name__=='__main__': run()
