import importlib.util
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location('return_independent_numerics',Path(__file__).with_name('numerics.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def data():
    raw=np.array([[-2.,.8,-.2],[-1.,.8,.3],[-3.,1.1,-.4],[-1.5,1.1,.1],[-1.,1.1,.5]])
    return raw,np.array([0.,1.7,0.,0.,2.8]),np.array(['a','a','b','b','b'])


def test_analytic_gradient_without_fitting():
    raw,y,races=data();mean=raw.mean(0);sd=raw.std(0);theta=np.array([-.1,.04,-.05,.03])
    _,gradient,_,_=m.objective(raw,y,races,theta,mean,sd)
    finite=[]
    for i in range(4):
        d=np.zeros(4);d[i]=1e-6
        finite.append((m.objective(raw,y,races,theta+d,mean,sd)[0]-m.objective(raw,y,races,theta-d,mean,sd)[0])/2e-6)
    np.testing.assert_allclose(gradient,finite,rtol=0,atol=1e-9)


def test_intercept_has_no_penalty_and_races_equal_weight():
    raw,y,races=data();theta=np.array([.3,0.,0.,0.]);mean=raw.mean(0);sd=raw.std(0)
    loss,gradient,_,mu=m.objective(raw,y,races,theta,mean,sd)
    target_race_mean=(y[:2].mean()+y[2:].mean())/2
    assert abs(loss-(np.exp(.3)-target_race_mean*.3))<1e-14
    assert abs(gradient[0]-(np.exp(.3)-target_race_mean))<1e-14
    np.testing.assert_array_equal(mu,np.full(5,np.exp(.3)))


def test_zero_initial_is_unclipped_unit_gross():
    raw,y,races=data();_,_,_,mu=m.objective(raw,y,races,np.zeros(4),raw.mean(0),raw.std(0))
    np.testing.assert_array_equal(mu,np.ones(5))


def test_lower_bound_zero_target_projected_gradient():
    raw,y,races=data();theta=np.array([-5.,0.,0.,0.])
    _,gradient,projected,_=m.objective(raw,np.zeros(5),races,theta,raw.mean(0),raw.std(0))
    assert gradient[0]>0 and projected[0]==0


def test_empty_bootstrap_purchase_is_null():
    assert m.interval(np.ones(2),np.array([1.,0.]))['ci'] is None
