"""Independent exhaustive subset oracle, not the primary elementary-symmetric DP."""
from functools import lru_cache
from itertools import combinations

import numpy as np

EPS=1e-12


@lru_cache(maxsize=None)
def membership(n,k):
    assert 5<=n<=18 and k==(2 if n<=7 else 3)
    subsets=np.array(list(combinations(range(n),k)),dtype=int)
    matrix=np.zeros((len(subsets),n))
    matrix[np.repeat(np.arange(len(subsets)),k),subsets.reshape(-1)]=1.
    return subsets,matrix


def distribution(scores,k):
    scores=np.asarray(scores,float)
    assert np.isfinite(scores).all()
    subsets,matrix=membership(len(scores),k)
    totals=scores[subsets].sum(axis=1)
    maximum=float(totals.max())
    mass=np.exp(totals-maximum)
    denominator=float(mass.sum())
    probabilities=mass/denominator
    inclusion=probabilities@matrix
    logz=maximum+np.log(denominator)
    assert (inclusion>=0).all() and (inclusion<=1+1e-14).all()
    np.testing.assert_allclose(inclusion.sum(),k,rtol=0,atol=1e-12)
    return logz,inclusion


def features(q,original_place,k):
    q=np.asarray(q,float);original=np.asarray(original_place,float)
    assert np.isfinite(q).all() and (q>0).all()
    assert np.isfinite(original).all() and (original>=0).all() and (original<=1).all()
    logz,r0=distribution(np.log(q),k)
    clip_original=np.clip(original,EPS,1-EPS)
    clip_reference=np.clip(r0,EPS,1-EPS)
    logit=lambda p:np.log(p)-np.log1p(-p)
    a=np.log(q);c=logit(clip_original)-logit(clip_reference)
    counts={'original_logit_clipped':int(np.count_nonzero(clip_original!=original)),
            'reference_logit_clipped':int(np.count_nonzero(clip_reference!=r0))}
    return np.column_stack([a,c]),r0,logz,counts


def model(scores_offset,raw_features,theta,mean,std,k):
    theta=np.asarray(theta,float)
    z=(np.asarray(raw_features,float)[:,:len(theta)]-np.asarray(mean,float))/np.asarray(std,float)
    scores=np.asarray(scores_offset,float)+z@theta
    logz,p=distribution(scores,k)
    return logz,p,z,scores


def objective(races,theta,mean,std):
    """races are (logq, rawfeatures, y_place, k), with no payout/availability."""
    theta=np.asarray(theta,float)
    loss=0.;gradient=np.zeros(len(theta));predictions=[]
    for offset,raw,y,k in races:
        y=np.asarray(y,float)
        assert set(np.unique(y))<={0.,1.} and y.sum()==k
        logz,p,z,scores=model(offset,raw,theta,mean,std,k)
        loss+=logz-float(scores@y)
        gradient+=z.T@(p-y)
        predictions.append((logz,p))
    n=len(races);assert n
    loss=loss/n+.005*float(theta@theta)
    gradient=gradient/n+.01*theta
    projected=theta-np.clip(theta-gradient,-5,5)
    return float(loss),gradient,projected,predictions


def probability_quality(races):
    """races are (inclusion,y,setNLL), retained separately for race weighting."""
    ps=[];ys=[];bces=[];set_nll=[]
    for p,y,nll in races:
        p=np.asarray(p,float);y=np.asarray(y,float)
        assert np.isfinite(p).all() and (p>=0).all() and (p<=1+1e-14).all()
        # Only the logarithm argument is clipped for finite diagnostic logloss.
        clipped=np.clip(p,1e-15,1-1e-15)
        bce=-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))
        ps.extend(p);ys.extend(y);bces.append(float(bce.mean()));set_nll.append(float(nll))
    p=np.asarray(ps);y=np.asarray(ys);clipped=np.clip(p,1e-15,1-1e-15)
    bins=np.minimum((p*20).astype(int),19)
    return {'n':len(p),'races':len(races),'micro_bce':float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
            'race_mean_bce':float(np.mean(bces)),'brier':float(np.mean((p-y)**2)),
            'ece20':float(sum(abs(float((y-p)[bins==b].sum())) for b in range(20))/len(p)),
            'set_nll':float(np.mean(set_nll))},np.asarray(bces)


def ratio_interval(numerator,denominator,alpha=.05/55):
    invalid=int(np.count_nonzero(denominator<=0))
    return {'ci':None if invalid else np.quantile(numerator/denominator,[alpha/2,1-alpha/2]).tolist(),
            'undefined_replicates':invalid,'alpha':alpha}
