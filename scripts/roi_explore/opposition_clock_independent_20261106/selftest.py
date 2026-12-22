"""Synthetic-only temporal graph, leave-self-out clock and accounting checks."""
from common import OWN,ROOT,sha,write,sources
import numpy as np
import pandas as pd
from features_oracle import annotate,build,canon_surface,EXTRA,LAST,f32_diagnostic
from metrics_oracle import accuracy,policy_pair


def fixture(prior=(0.,0.,0.),current=(.1,.2,.3),focal_prior=None,focal_z=.2,kind='芝'):
    rows=[];meta=[];names=[f'o{i}' for i in range(len(prior))]
    assert len(prior)==len(current)
    for j in (1,2,3):
        rid=f's{j}';day=pd.Timestamp(2020,1,j)
        meta.append((rid,day,kind,1600.))
        for h,v in zip(names,prior):rows.append((rid,h,day,v))
        if focal_prior is not None:rows.append((rid,'h',day,focal_prior))
    meta.append(('r',pd.Timestamp('2020-01-10'),kind,1600.))
    rows.append(('r','h',pd.Timestamp('2020-01-10'),focal_z))
    rows += [('r',h,pd.Timestamp('2020-01-10'),v) for h,v in zip(names,current)]
    original=pd.DataFrame(rows,columns=['race_id','horse_id','race_date','spdfig_z'])
    metadata=pd.DataFrame(meta,columns=['race_id','race_date','track_type','distance'])
    return original,metadata


def target(day='2020-01-11',horse='h'):
    return pd.DataFrame({'race_id':['t'],'horse_id':[horse],'race_date':pd.to_datetime([day]),'track_type':['ダ'],'distance':[2400.],'going':['不'],'odds':[99.]})


def focal(graph,horse='h',race='r'):
    return graph.loc[graph.race_id.eq(race)&graph.horse_id.eq(horse)].iloc[0]


def run():
    cases=[]
    assert canon_surface(' ｔｕｒｆ ')==canon_surface('芝')=='turf' and canon_surface('ダート')=='dirt'
    assert canon_surface('障') is None and canon_surface(None) is None and canon_surface('TURF') is None
    cases.append('exact_canonical_surface_and_unknown')
    original,metadata=fixture();graph,counts=annotate(original,metadata)
    a=focal(graph)
    assert a.oc_peer_count==3 and a.oc_eligible and abs(a.oc_correction-.1)<1e-15 and abs(a.oc_revalued_z-.1)<1e-15
    assert a.oc_peer_prior_last_date==pd.Timestamp('2020-01-03')
    cases.append('positive_residual_slowdown_adjustment_sign')
    source_b,meta_b=fixture(prior=(1.,1.,1.));graph_b,_=annotate(source_b,meta_b);b=focal(graph_b)
    assert abs(b.oc_correction+.4)<1e-15 and abs(b.oc_revalued_z-.6)<1e-15
    np.testing.assert_array_equal(original.loc[original.horse_id.eq('h'),'spdfig_z'],source_b.loc[source_b.horse_id.eq('h'),'spdfig_z'])
    np.testing.assert_array_equal(original.loc[original.race_id.eq('r'),'spdfig_z'],source_b.loc[source_b.race_id.eq('r'),'spdfig_z'])
    assert build(graph,target())[0].loc[0,EXTRA[0]]!=build(graph_b,target())[0].loc[0,EXTRA[0]]
    cases.append('novelty_same_focal_history_and_R_clocks_different_opponent_preR_levels')
    have_h,meta_h=fixture(focal_prior=0.);with_h,_=annotate(have_h,meta_h)
    changed_h=have_h.copy();changed_h.loc[changed_h.horse_id.eq('h')&changed_h.race_id.ne('r'),'spdfig_z']=5.
    with_h_changed,_=annotate(changed_h,meta_h)
    assert focal(with_h).oc_correction==focal(with_h_changed).oc_correction
    assert (with_h.loc[with_h.race_id.eq('r')&with_h.horse_id.ne('h'),'oc_correction'].to_numpy()!=with_h_changed.loc[with_h_changed.race_id.eq('r')&with_h_changed.horse_id.ne('h'),'oc_correction'].to_numpy()).any()
    cases.append('self_prior_excluded_but_may_affect_other_focals')
    changed_r=have_h.copy();changed_r.loc[changed_r.horse_id.eq('h')&changed_r.race_id.eq('r'),'spdfig_z']=5.
    with_r,_=annotate(changed_r,meta_h)
    assert focal(with_r).oc_prior3_mean==focal(with_h).oc_prior3_mean
    assert focal(with_r).oc_correction==focal(with_h).oc_correction
    cases.append('same_R_own_z_not_used_in_own_ability_or_correction')
    assert focal(with_h).oc_prior1_race_id=='s3' and focal(with_h).oc_prior3_race_id=='s1'
    assert focal(with_h).oc_prior1_date==pd.Timestamp('2020-01-03') and focal(with_h).oc_prior_count==3
    partial=focal(with_h,'o0','s2')
    assert partial.oc_prior_count==1 and partial.oc_prior1_race_id=='s1' and pd.isna(partial.oc_prior3_mean) and pd.isna(partial.oc_prior2_race_id)
    cases.append('source_slots_latest_first_and_partial_history_not_partial_ability')
    mixed=metadata.copy();mixed.loc[mixed.race_id.eq('s2'),'track_type']='ダ'
    switched,_=annotate(original,mixed)
    assert pd.isna(focal(switched,'o0').oc_prior3_mean) and focal(switched).oc_peer_count==0
    cases.append('opponent_ability_same_flat_surface_only')
    low,lowmeta=fixture(prior=(0.,0.),current=(.1,.2));lowgraph,_=annotate(low,lowmeta);l=focal(lowgraph)
    assert l.oc_peer_count==2 and not l.oc_eligible and abs(l.oc_peer_residual_median-.15)<1e-15
    assert l.oc_correction==0 and l.oc_peer_prior_last_date==pd.Timestamp('2020-01-03')
    assert l.oc_revalued_z==l.spdfig_z
    cases.append('n1_or_2_retained_but_exact_zero_correction')
    zero,zm=fixture(current=(-1.,0.,1.));zg,_=annotate(zero,zm)
    assert focal(zg).oc_eligible and focal(zg).oc_correction==0
    assert build(zg,target())[0].loc[0,EXTRA[2]]==1 and build(lowgraph,target())[0].loc[0,EXTRA[2]]==0
    cases.append('observed_zero_median_distinct_from_low_support')
    even,em=fixture(prior=(0.,)*4,current=(-1.,0.,1.,2.));eg,_=annotate(even,em)
    assert focal(eg).oc_peer_count==4 and focal(eg).oc_peer_residual_median==.5 and abs(focal(eg).oc_correction-2/7)<1e-15
    cases.append('even_donor_median_averages_middle_two')
    extreme,xm=fixture(prior=(5.,)*3,current=(-5.,)*3,focal_z=5.);xg,_=annotate(extreme,xm)
    assert focal(xg).oc_peer_residual_median==-10 and focal(xg).oc_correction==-1 and focal(xg).oc_revalued_z==6
    inverse,im=fixture(prior=(-5.,)*3,current=(5.,)*3,focal_z=-5.);ig,_=annotate(inverse,im)
    assert focal(ig).oc_correction==1 and focal(ig).oc_revalued_z==-6
    cases.append('residual_clip_before_shrink_no_final_zstar_clip')
    negative_zero,nm=fixture(current=(-0.,)*3,focal_z=-0.);ng,_=annotate(negative_zero,nm)
    assert focal(ng).oc_correction==0 and np.signbit(focal(ng).oc_revalued_z)
    assert np.signbit(build(ng,target())[0].loc[0,EXTRA[1]])
    cases.append('signed_zero_source_last_and_fallback_bitcopy')
    unsupported,um=fixture(kind='障',focal_z=-0.);ug,_=annotate(unsupported,um)
    assert ug.oc_peer_count.eq(0).all() and ug.oc_correction.eq(0).all() and ug.oc_prior_count.eq(0).all()
    assert ug.oc_revalued_z.to_numpy(float).tobytes()==unsupported.spdfig_z.to_numpy(float).tobytes()
    cases.append('nonflat_retained_all_rows_no_donors_no_adjustment')
    future=original.copy();fmeta=metadata.copy()
    future=pd.concat([future,pd.DataFrame([('future',h,pd.Timestamp('2020-01-20'),4.) for h in ['h','o0','o1','o2']],columns=original.columns)],ignore_index=True)
    fmeta=pd.concat([fmeta,pd.DataFrame([('future',pd.Timestamp('2020-01-20'),'芝',1600.)],columns=metadata.columns)],ignore_index=True)
    fg,_=annotate(future,fmeta)
    pd.testing.assert_frame_equal(build(fg,target())[0],build(graph,target())[0],check_exact=True)
    for h in ('o0','o1','o2'):assert focal(fg,h).oc_prior3_mean==focal(graph,h).oc_prior3_mean
    cases.append('future_observations_never_change_prior_R_or_preT_features')
    on_day=target('2020-01-10');day_values=build(graph,on_day)[0]
    assert day_values[EXTRA[:2]].isna().all().all() and day_values[EXTRA[2:]].eq(0).all().all()
    assert pd.isna(day_values.loc[0,LAST])
    cases.append('whole_target_calendar_day_excluded')
    missing=build(graph,target(horse=' h'))[0]
    assert missing[EXTRA[:2]].isna().all().all() and missing[EXTRA[2:]].eq(0).all().all()
    cases.append('exact_horse_ID_and_no_history_unknown')
    allpool=pd.concat([original,pd.DataFrame([('u','h',pd.Timestamp('2020-01-11'),.7),('b','h',pd.Timestamp('2019-12-31'),.4),('c','h',pd.Timestamp('2019-12-30'),5.)],columns=original.columns)],ignore_index=True)
    allmeta=pd.concat([metadata,pd.DataFrame([('u',pd.Timestamp('2020-01-11'),'障',1600.),('b',pd.Timestamp('2019-12-31'),'ダ',1600.),('c',pd.Timestamp('2019-12-30'),'芝',1600.)],columns=metadata.columns)],ignore_index=True)
    ag,_=annotate(allpool,allmeta);alltarget=target('2020-01-12');av=build(ag,alltarget)[0]
    np.testing.assert_allclose(av.loc[0,EXTRA].to_numpy(float),[.4,.7,1/3,1.],rtol=0,atol=1e-14)
    assert av.loc[0,LAST]==pd.Timestamp('2020-01-11')
    cases.append('target_latest3_all_surfaces_with_nonflat_fallback_and_oldest_exclusion')
    meta_changed=alltarget.assign(track_type='芝',distance=0,going='良',odds=-99,finish_order=99)
    pd.testing.assert_frame_equal(build(ag,meta_changed)[0],av,check_exact=True)
    cases.append('target_surface_distance_going_prices_results_unused')
    shuffled,_=annotate(allpool.sample(frac=1,random_state=3).reset_index(drop=True),allmeta.sample(frac=1,random_state=4).reset_index(drop=True))
    pd.testing.assert_frame_equal(build(shuffled,alltarget)[0],av,check_exact=True)
    cases.append('source_and_metadata_permutation_invariant')
    multipletarget=pd.concat([target(horse='h'),target(horse='o0').assign(race_id='t2')],ignore_index=True)
    result=build(graph,multipletarget)[0]
    reverse=build(graph,multipletarget.iloc[::-1].reset_index(drop=True))[0].iloc[::-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(result,reverse,check_exact=True)
    cases.append('target_order_preserved')
    for bad in ('duplicate','bad_date','out_of_range'):
        source=original.copy();meta=metadata.copy()
        if bad=='duplicate':source=pd.concat([source,source.iloc[:1]],ignore_index=True)
        elif bad=='bad_date':meta.loc[meta.race_id.eq('r'),'race_date']=pd.Timestamp('2020-02-01')
        else:source.loc[0,'spdfig_z']=6.
        try:annotate(source,meta)
        except AssertionError:pass
        else:raise AssertionError(bad+' not rejected')
    cases.append('invalid_identity_date_and_original_clipping_rejected')
    # Artificial accounting fixture uses no stored historical result rows.
    frame=pd.DataFrame({'race_id':['a']*3+['b']*3,'horse_id':['a1','a2','a3','b1','b2','b3'],'horse_number':[1,2,3]*2,
        'race_date':pd.to_datetime(['2020-01-01']*3+['2020-01-02']*3),'year':[2020]*6,'odds':[3.,6.,10.]*2,'payout_yen':[300.,0.,0.]*2,
        'y_win':[1,0,0]*2,'y_top2':[1,1,0]*2,'y_top3':[1,1,1]*2,'complete_results':[True]*6})
    for arm,p in [('control',[.4,.3,.3]),('static',[.5,.3,.2]),('variant',[.6,.25,.15])]:frame[arm+'_p']=p*2
    assert accuracy(frame,40)['contrasts']['variant_minus_static']['differences']['winner_nll']<0
    for policy in ('budget1000','flat100'):
        stats,records=policy_pair(frame,policy,40)
        assert records['variant'][1].sum()>0 and len(records['variant'][4])==2
        assert stats['contrasts']['variant_minus_static']['undefined_roi_replicates']==0
    assert accuracy(frame.iloc[:3].reset_index(drop=True),40)['contrasts']['variant_minus_static']['nll_difference_family95_ci'] is None
    assert f32_diagnostic([0.,-0.,1.,np.nan],[0.,0.,np.nextafter(np.float32(1),np.float32(2)),np.nan])['maximum_ulp_distance']==1
    cases.append('independent_artificial_purchase_CI_single_day_and_cast_diagnostics')
    write(OWN/'selftest.json',{'status':'PASS','synthetic_cases':len(cases),'cases':cases,'new_fits':0,'historical_scores':0,
        'novelty_fixture':{'caseA_correction':float(a.oc_correction),'caseA_revalued_z':float(a.oc_revalued_z),'caseB_correction':float(b.oc_correction),'caseB_revalued_z':float(b.oc_revalued_z),'same_focal_original_and_R_clocks':True},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources()}})
    print(f'PASS independent synthetic {len(cases)} cases; historical scores0/fits0',flush=True)

if __name__=='__main__':run()
