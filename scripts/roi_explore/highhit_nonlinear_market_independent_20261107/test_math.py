import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('independent_math',Path(__file__).with_name('numerics.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def fixture():
    return pd.DataFrame({'race_id':['a','a','b','b','b'],'race_date':['2024-01-01']*2+['2024-01-02']*3,
                         'q':[.4,.6,.2,.3,.5],'p':[.3,.7,.25,.45,.3],'y':[0,1,1,0,0]})


def test_gradient_matches_finite_difference_without_fit():
    f=fixture();raw=m.features(f.q,f.p);mean=raw.mean(0);std=raw.std(0);theta=np.array([.1,-.2,.04,.03,-.06])
    loss,grad,_,p=m.objective_gradient(f,'q','p','y',theta,mean,std)
    numerical=[]
    for k in range(5):
        d=np.zeros(5);d[k]=1e-6
        hi=m.objective_gradient(f,'q','p','y',theta+d,mean,std)[0]
        lo=m.objective_gradient(f,'q','p','y',theta-d,mean,std)[0]
        numerical.append((hi-lo)/2e-6)
    np.testing.assert_allclose(grad,numerical,rtol=0,atol=1e-8)
    assert np.isfinite(loss) and np.all(p>0)


def test_zero_theta_is_offset_q():
    f=fixture();raw=m.features(f.q,f.p)
    p,_,_,_=m.reconstruct(f,'q','p',np.zeros(5),raw.mean(0),raw.std(0))
    np.testing.assert_allclose(p,f.q,rtol=0,atol=1e-15)


def test_softmax_race_constant_invariance():
    codes=np.array([0,0,1,1,1]);s=np.array([2.,-1.,3.,4.,5.])
    np.testing.assert_allclose(m.softmax(s,codes,2),m.softmax(s+np.array([50.,50.,-30.,-30.,-30.]),codes,2),atol=1e-15)


def test_zero_denominator_does_not_manufacture_interval():
    assert m.ratio_interval(np.array([1.,2.]),np.array([1.,0.]))['ci'] is None


def test_paired_nll_day_aggregation_is_race_weighted():
    f=fixture();matrix=m.paired_days(f,'q','p','y',['2024-01-01','2024-01-02','2024-01-03'])
    np.testing.assert_allclose(matrix[:2,0],np.log([.6,.2])-np.log([.7,.25]),atol=1e-15)
    np.testing.assert_array_equal(matrix[:,1],[1,1,0])
