import importlib.util
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location('subset_oracle',Path(__file__).with_name('numerics.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_uniform_k2_and_k3():
    for n,k in [(5,2),(7,2),(8,3),(16,3),(18,3)]:
        z,p=m.distribution(np.zeros(n),k)
        np.testing.assert_allclose(p,k/n,rtol=0,atol=1e-14)
        assert abs(z-np.log(len(m.membership(n,k)[0])))<1e-14


def test_constant_shift_and_probability_sum():
    for n,k in [(6,2),(11,3)]:
        x=np.linspace(-4.,2.,n);z,p=m.distribution(x,k);zz,pp=m.distribution(x+37.,k)
        np.testing.assert_allclose(pp,p,rtol=0,atol=1e-14)
        assert abs(zz-z-k*37)<1e-13


def test_gradient_without_fitting():
    races=[];raws=[]
    for n,k in [(6,2),(8,3)]:
        q=np.arange(1,n+1,dtype=float);q/=q.sum();place=np.linspace(.1,.8,n)
        raw,_,_,_=m.features(q,place,k);raws.append(raw)
        y=np.zeros(n);y[:k]=1;races.append((np.log(q),raw,y,k))
    all_raw=np.concatenate(raws);mean=all_raw.mean(0);sd=all_raw.std(0);theta=np.array([.1,-.2])
    _,g,_,_=m.objective(races,theta,mean,sd);numeric=[]
    for i in range(2):
        delta=np.zeros(2);delta[i]=1e-6
        numeric.append((m.objective(races,theta+delta,mean,sd)[0]-m.objective(races,theta-delta,mean,sd)[0])/2e-6)
    np.testing.assert_allclose(g,numeric,rtol=0,atol=1e-8)


def test_zero_theta_is_fixed_reference_with_no_output_clipping():
    q=np.array([.01,.04,.1,.15,.2,.5]);raw,r0,_,_=m.features(q,np.linspace(.1,.9,6),2)
    _,p,_,_=m.model(np.log(q),raw,[0.,0.],raw.mean(0),raw.std(0),2)
    np.testing.assert_array_equal(p,r0)


def test_logit_endpoint_clipping_is_counted_only_in_features():
    q=np.full(5,.2);original=np.array([0.,1.,.2,.4,.6]);raw,r0,_,counts=m.features(q,original,2)
    assert counts=={'original_logit_clipped':2,'reference_logit_clipped':0}
    assert np.isfinite(raw).all();np.testing.assert_allclose(r0,.4,atol=1e-14)


def test_zero_denominator_null_interval():
    assert m.ratio_interval(np.array([1.,0.]),np.array([1.,0.]))['ci'] is None
