"""Independent arithmetic for frozen nonlinear screen. Contains no optimizer or fit."""
import numpy as np
import pandas as pd

FEATURES = ['a','c','c2','ac','a2']


def features(q, ability):
    q, ability = np.asarray(q, float), np.asarray(ability, float)
    assert np.isfinite(q).all() and np.isfinite(ability).all()
    assert (q>0).all() and (ability>0).all()
    a=np.log(q);c=np.log(ability/q)
    return np.column_stack([a,c,c*c,a*c,a*a])


def group_codes(races):
    codes, unique=pd.factorize(races,sort=True)
    assert (codes>=0).all()
    return codes,len(unique)


def softmax(score,codes,n):
    maxima=np.full(n,-np.inf)
    np.maximum.at(maxima,codes,score)
    mass=np.exp(score-maxima[codes])
    return mass/np.bincount(codes,weights=mass,minlength=n)[codes]


def reconstruct(frame,qcol,abilitycol,theta,mean,std):
    theta=np.asarray(theta,float);mean=np.asarray(mean,float);std=np.asarray(std,float)
    x=(features(frame[qcol],frame[abilitycol])[:,:len(theta)]-mean)/std
    codes,n=group_codes(frame.race_id)
    p=softmax(np.log(frame[qcol].to_numpy(float))+x@theta,codes,n)
    np.testing.assert_allclose(np.bincount(codes,weights=p,minlength=n),1,rtol=0,atol=1e-12)
    return p,x,codes,n


def objective_gradient(frame,qcol,abilitycol,ycol,theta,mean,std):
    theta=np.asarray(theta,float)
    p,x,codes,n=reconstruct(frame,qcol,abilitycol,theta,mean,std)
    y=frame[ycol].to_numpy(float)
    assert set(np.unique(y))<={0.,1.}
    assert np.array_equal(np.bincount(codes,weights=y,minlength=n),np.ones(n))
    loss=float(-np.log(p[y==1]).sum()/n+.005*theta@theta)
    gradient=x.T@(p-y)/n+.01*theta
    projected=gradient.copy()
    projected[(theta<=-5+1e-10)&(gradient>0)]=0.
    projected[(theta>=5-1e-10)&(gradient<0)]=0.
    return loss,gradient,projected,p


def quality(frame,pcol,ycol):
    if frame.empty:
        return {'n':0,'races':0,'days':0}
    p=frame[pcol].to_numpy(float);y=frame[ycol].to_numpy(float)
    q=np.clip(p,1e-15,1-1e-15)
    n=len(p);bins=np.minimum((p*20).astype(int),19)
    bin_counts=[int((bins==k).sum()) for k in range(20)]
    return {'n':n,'races':int(frame.race_id.nunique()),'days':int(frame.race_date.nunique()),
            'winner_nll':float(-np.log(p[y==1]).mean()),
            'binary_logloss':float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
            'brier':float(np.mean((p-y)**2)),
            'ece_20_equal_width':float(sum(abs(float((y-p)[bins==k].sum())) for k in range(20))/n),
            'ece_bin_counts':bin_counts,'hits':int(y.sum()),'mean_p':float(p.mean()),
            'hit_rate':float(y.mean()),'gap_actual_minus_predicted':float((y-p).mean())}


def select(frame,pcol,minimum_p,minimum_ev,ycol):
    selected=frame.loc[(frame[pcol]>=minimum_p)&(frame[pcol]*frame.odds>=minimum_ev)].copy()
    selected['p']=selected[pcol]
    selected['hit']=selected[ycol].astype(float)
    selected['return_yen']=selected.hit*selected.odds*100
    return selected.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)


def accounting(bets,universe):
    n=len(bets);races=int(bets.race_id.nunique());days=int(bets.race_date.nunique())
    returns=bets.return_yen.to_numpy(float);hits=bets.hit.to_numpy(float)
    total=float(returns.sum());p=float(bets.p.mean()) if n else None
    wealth=np.r_[0.,np.cumsum(returns-100)]
    maximum_dd=float(np.max(np.maximum.accumulate(wealth)-wealth))
    longest=run=0
    for value in hits:
        run=0 if value else run+1;longest=max(longest,run)
    return {'n':n,'races':races,'days':days,'hits':int(hits.sum()),'stake_yen':n*100,
            'return_yen':total,'profit_yen':total-n*100,'roi':total/n/100 if n else None,
            'hit_rate':float(hits.mean()) if n else None,'mean_p':p,
            'gap_actual_minus_predicted':float(hits.mean())-p if n else None,
            'race_coverage':races/universe.race_id.nunique(),'day_coverage':days/universe.race_date.nunique(),
            'points_per_100_races':n*100/universe.race_id.nunique(),'max_loss_streak':longest,
            'max_drawdown_yen':maximum_dd,'top5_removed_profit_yen':total-float(np.sort(returns)[-5:].sum())-n*100,
            'universe_races':int(universe.race_id.nunique()),'universe_days':int(universe.race_date.nunique())}


def day_matrix(bets,days):
    matrix=np.zeros((len(days),5))
    lookup={day:i for i,day in enumerate(days)}
    for day,g in bets.groupby('race_date'):
        matrix[lookup[day]]=[len(g),g.hit.sum(),g.p.sum(),(g.hit-g.p).sum(),g.return_yen.sum()]
    return matrix


def ratio_interval(numerator,denominator,alpha=.05/55):
    invalid=int((denominator<=0).sum())
    if invalid:return {'ci':None,'undefined_replicates':invalid,'alpha':alpha}
    return {'ci':np.quantile(numerator/denominator,[alpha/2,1-alpha/2]).tolist(),
            'undefined_replicates':0,'alpha':alpha}


def policy_intervals(weights,matrix):
    count,hit,_,gap,returns=(weights@matrix).T
    return {'roi':ratio_interval(returns,count*100),
            'hit_rate':ratio_interval(hit,count),'gap':ratio_interval(gap,count)}


def paired_days(frame,linear,nonlinear,ycol,days):
    winners=frame.loc[frame[ycol].eq(1)].copy()
    winners['difference']=np.log(winners[linear])-np.log(winners[nonlinear])
    sums=winners.groupby('race_date').difference.agg(['sum','count']).reindex(days,fill_value=0)
    return sums[['sum','count']].to_numpy(float)
