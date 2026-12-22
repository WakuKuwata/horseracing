"""Synthetic independent oracle fixtures only; no historical scores or fits."""
from common import OWN,ROOT,sha,write,sources
import math
import numpy as np
import pandas as pd
from features_oracle import canon_surface,summarize,build,EXTRA,LAST,f32_diagnostic
from metrics_oracle import accuracy,policy_pair


def run():
    assert canon_surface(' ｔｕｒｆ ')==canon_surface('芝')=='turf'
    assert canon_surface('ダート')=='dirt' and canon_surface('TURF') is None
    assert canon_surface('障') is None and canon_surface(None) is None
    # Analytic two-observation fixture: time coordinate constant, two ridge axes diagonal.
    result=summarize([-1.,1.],[1600,2400],[1.,1.],2800)
    expected=2*math.exp(-1/365)/(2*math.exp(-1/365)+5)
    np.testing.assert_allclose(result,[expected,2*expected,4/(2*math.exp(-1/365)+5),2.],rtol=0,atol=1e-15)
    # Novelty against all target-distance Gaussian summaries, with exact same z/date tuples.
    ages=np.array([30.,60.,90.,120.]);z=np.array([1.,-1.,.5,0.])
    da=np.array([1600.,2400.,2800.,2000.]);db=np.array([2400.,1600.,2800.,2000.])
    a,ainfo=summarize(z,da,ages,2000.,True);b,binfo=summarize(z,db,ages,2000.,True)
    wa=np.exp(-ages/365-.5*((da-2000)/400)**2)
    wb=np.exp(-ages/365-.5*((db-2000)/400)**2)
    np.testing.assert_array_equal(wa,wb)
    assert a[0]<0<b[0] and a[1]>0>b[1] and a[3]==b[3]
    assert ainfo['zbar']==binfo['zbar']
    # Adding time nuisance changes response in time/distance confounded histories.
    w=np.exp(-ages/365);x=da/400;xm=np.dot(w,x)/w.sum();zm=np.dot(w,z)/w.sum()
    univariate=float(np.dot(w*(x-xm),z-zm)/(np.dot(w,(x-xm)**2)+5))
    assert abs(a[0]-univariate)>1e-7
    # Weights must keep their absolute scale for ridge even though n_eff is shift invariant.
    older=summarize(z,da,ages+365,2000.)
    assert abs(older[0])<abs(a[0]) and older[2]>a[2]
    assert abs(older[3]-a[3])<1e-14
    constant=summarize([1.,-2.,3.],[1600.]*3,[1.,2.,3.],2000.)
    assert constant[0:2]==[0.,0.] and constant[2]>0 and not np.signbit(constant[:2]).any()
    single=summarize([2.],[1600.],[1.],2000.)
    assert single==[0.,0.,.2,1.]
    under,info=summarize([2.,-2.],[1600.,2400.],[300000.,300001.],2000.,True)
    assert info['true_weights_all_underflow'] and under[0:2]==[0.,0.] and under[2]>0 and under[3]>1
    tiny=summarize([1e-14,-1e-14],[1600,2400],[1.,2.],2000.)
    assert tiny[:2]==[0.,0.] and not np.signbit(tiny[:2]).any()
    source=pd.DataFrame({'race_id':['r1','r2','r3','r4'],'horse_id':['001']*4,
        'race_date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-03','2020-01-04']),
        'track_type':['芝','ダ','芝','芝'],'distance':[1600]*4,'spdfig_z':[2.,-5.,4.,-4.],
        'going':['良']*4,'odds':[1.1,2.,3.,4.],'finish_order':[1,2,3,4]})
    targets=pd.DataFrame({'race_id':['t1','t2','t3','t4','t5'],'horse_id':['001','1','001','001','001'],
        'race_date':pd.to_datetime(['2020-01-03']*5),'track_type':['芝','芝','障','芝','芝'],
        'distance':[2000,1600,1600,0,1600],'going':['良']*5})
    built,counts=build(source,targets)
    assert built.loc[0,EXTRA].to_numpy(float).tolist()==[0.,0.,.2,1.]
    assert built.loc[0,LAST]==pd.Timestamp('2020-01-01')
    assert built.loc[1,EXTRA[:3]].isna().all() and built.loc[1,EXTRA[3]]==0
    assert built.loc[2:3,EXTRA].isna().all().all()
    assert built.loc[4,EXTRA].to_numpy(float).tolist()==[0.,0.,0.,1.]
    assert counts['used_observation_pairs']==2 and counts['unsupported_target_rows']==2
    changed=source.copy();changed.loc[changed.race_date.ge('2020-01-03'),'spdfig_z']=99.
    changed['going']='不';changed['odds']=999.;changed['finish_order']=99
    modified=targets.copy();modified['going']='不'
    pd.testing.assert_frame_equal(build(changed,modified)[0],built,check_exact=True)
    pd.testing.assert_frame_equal(build(source.sample(frac=1,random_state=3),targets)[0],built,check_exact=True)
    perm=targets.sample(frac=1,random_state=4)
    pd.testing.assert_frame_equal(build(source,perm)[0].sort_values('race_id').reset_index(drop=True),built.sort_values('race_id').reset_index(drop=True),check_exact=True)
    # Independent accounting smoke uses artificial two-day data, never repository result rows.
    frame=pd.DataFrame({'race_id':['a']*3+['b']*3,'horse_id':['a1','a2','a3','b1','b2','b3'],
        'horse_number':[1,2,3]*2,'race_date':pd.to_datetime(['2020-01-01']*3+['2020-01-02']*3),
        'year':[2020]*6,'odds':[3.,6.,10.]*2,'payout_yen':[300.,0.,0.]*2,
        'y_win':[1,0,0]*2,'y_top2':[1,1,0]*2,'y_top3':[1,1,1]*2,'complete_results':[True]*6})
    for arm,p in [('control',[.4,.3,.3]),('static',[.5,.3,.2]),('variant',[.6,.25,.15])]:frame[arm+'_p']=p*2
    assert accuracy(frame,40)['contrasts']['variant_minus_static']['differences']['winner_nll']<0
    for policy in ('budget1000','flat100'):
        stats,records=policy_pair(frame,policy,40)
        assert records['variant'][1].sum()>0 and len(records['variant'][4])==2
        assert stats['contrasts']['variant_minus_static']['undefined_roi_replicates']==0
    assert accuracy(frame.iloc[:3].reset_index(drop=True),40)['contrasts']['variant_minus_static']['nll_difference_family95_ci'] is None
    assert f32_diagnostic([0.,-0.,1.,np.nan],[0.,0.,np.nextafter(np.float32(1),np.float32(2)),np.nan])['maximum_ulp_distance']==1
    write(OWN/'selftest.json',{'status':'PASS','synthetic_cases':21,'new_fits':0,'historical_scores':0,
        'novelty_fixture':{'response_A':a,'response_B':b,'same_z_dates_going_gaussian_weights':True,
            'same_joint4':True,'univariate_slope_A':univariate},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources()}})
    print('PASS independent synthetic fixtures; historical scores0/fits0',flush=True)

if __name__=='__main__':run()
