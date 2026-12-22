"""Independent gross-mean equations. No optimizer/fit or primary imports."""
import numpy as np


def predict(raw,theta,mean,std):
    raw=np.asarray(raw,float);theta=np.asarray(theta,float)
    z=(raw-np.asarray(mean,float))/np.asarray(std,float)
    eta=theta[0]+z@theta[1:]
    return np.exp(eta),eta,z


def objective(raw,target,races,theta,mean,std):
    mu,eta,z=predict(raw,theta,mean,std)
    theta=np.asarray(theta,float);target=np.asarray(target,float)
    groups={}
    for i,rid in enumerate(races):groups.setdefault(rid,[]).append(i)
    loss=0.;gradient=np.zeros(len(theta))
    for indices in groups.values():
        idx=np.asarray(indices);residual=mu[idx]-target[idx]
        loss+=float(np.mean(mu[idx]-target[idx]*eta[idx]))
        gradient[0]+=float(residual.mean())
        gradient[1:]+=(z[idx]*residual[:,None]).mean(axis=0)
    loss/=len(groups);gradient/=len(groups)
    loss+=.005*float(theta[1:]@theta[1:]);gradient[1:]+=.01*theta[1:]
    projected=theta-np.clip(theta-gradient,-5,5)
    return loss,gradient,projected,mu


def interval(numerator,denominator,alpha=.05/54):
    bad=int(np.count_nonzero(denominator<=0))
    return {'ci':None if bad else np.quantile(numerator/denominator,[alpha/2,1-alpha/2]).tolist(),'undefined_replicates':bad,'alpha':alpha}
