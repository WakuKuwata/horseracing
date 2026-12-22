"""Independent catboost-family scoring; Python selection and direct probability arithmetic."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'artifacts/first3f-scarcity-recheck-independent-20261103'))
from math_oracle import heads_from_win,equal_mass_ece

ARMS=('baseline','catboost','hybrid');SEED=20261107
CONTRASTS={'catboost_minus_baseline':('baseline','catboost'),'hybrid_minus_baseline':('baseline','hybrid')}

def quality(frame,p):
    p=np.asarray(p,float);truth=frame.y_win.to_numpy(float);c=np.clip(p,1e-15,1-1e-15)
    result={'winner_nll':float(-np.log(p[truth==1]).mean()),'win_ece':equal_mass_ece(p,truth)['ece'],
        'win_binary_logloss':float(np.mean(-truth*np.log(c)-(1-truth)*np.log1p(-c))),
        'win_brier':float(np.mean((p-truth)**2)),'n_races':int(frame.race_id.nunique()),'n_rows':len(frame),
        'topk_interpretation':'Harville lambda1 implied heads; no top2/3 model trained'}
    complete=frame.complete_results.fillna(False).to_numpy(bool)
    implied=np.full((len(frame),2),np.nan)
    for ix in frame.groupby('race_id',sort=False).indices.values():
        assert np.unique(complete[ix]).size==1
        if complete[ix].all():implied[ix]=heads_from_win(p[ix])[:,1:]
    result['complete_result_races']=int(frame.loc[complete,'race_id'].nunique());result['complete_result_rows']=int(complete.sum())
    for j,h in enumerate(('top2','top3')):
        if complete.any():
            y=frame.loc[complete,f'y_{h}'].to_numpy(float);assert np.isin(y,[0,1]).all()
            q=np.clip(implied[complete,j],1e-15,1-1e-15)
            result[f'implied_{h}_logloss']=float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q)))
            result[f'implied_{h}_brier']=float(np.mean((implied[complete,j]-y)**2))
        else:
            result[f'implied_{h}_logloss']=None;result[f'implied_{h}_brier']=None
    return result

def stakes(frame,p,policy):
    p=np.asarray(p);odds=frame.odds.to_numpy();answer=np.zeros(len(frame),dtype=np.int64)
    for indices in frame.groupby('race_id',sort=False).indices.values():
        chosen=[i for i in indices if p[i]*odds[i]>1.2]
        if policy=='budget1000':chosen=sorted(chosen,key=lambda i:(-p[i]*odds[i],frame.horse_number.iloc[i],frame.horse_id.iloc[i]))[:10]
        if chosen:answer[chosen]=100 if policy=='flat100' else 100*(10//len(chosen))
    return answer

def point(frame,p,policy):
    investment=stakes(frame,p,policy);returns=investment/100*frame.payout_yen.to_numpy(float)
    order=['race_date','post_time','race_id'] if 'post_time' in frame else ['race_date','race_id']
    ledger=frame[order].copy();ledger['stake_yen']=investment;ledger['return_yen']=returns;ledger['profit_yen']=returns-investment
    race=ledger.groupby(order,sort=True,dropna=False)[['stake_yen','return_yen','profit_yen']].sum().reset_index()
    days=race.groupby('race_date',sort=True)[['stake_yen','return_yen','profit_yen']].sum()
    cum=np.r_[0.,np.cumsum(race.profit_yen.to_numpy())];cost=float(investment.sum());pay=float(returns.sum())
    result={'n_races':int(frame.race_id.nunique()),'n_days':int(frame.race_date.nunique()),
        'n_bets':int((investment>0).sum()),'n_hits':int(np.count_nonzero((investment>0)&frame.y_win.eq(1).to_numpy())),
        'stake_yen':cost,'return_yen':pay,'profit_yen':pay-cost,'roi':pay/cost if cost else None,
        'max_drawdown_yen':float((np.maximum.accumulate(cum)-cum).max()),
        'profit_top5_returns_zero_yen':pay-cost-float(np.sort(returns)[-5:].sum())}
    return result,investment,returns,race,days

def accuracy(frame,b):
    points={a:quality(frame,frame[f'{a}_p']) for a in ARMS}
    winner=frame[frame.y_win.eq(1)]
    assert len(winner)==frame.race_id.nunique()
    day=winner.groupby('race_date',sort=True)
    nr=day.size().to_numpy();draws=None
    if len(nr)>1:draws=np.random.default_rng(SEED).multinomial(len(nr),np.full(len(nr),1/len(nr)),size=b)
    contrasts={}
    for name,(baseline,candidate) in CONTRASTS.items():
        loss=winner[['race_date']].copy()
        loss['difference']=np.log(winner[f'{baseline}_p'].to_numpy())-np.log(winner[f'{candidate}_p'].to_numpy())
        delta=loss.groupby('race_date',sort=True).difference.sum().to_numpy()
        ci95=ci975=None
        if draws is not None:
            replicate=(draws@delta)/(draws@nr)
            ci95=np.percentile(replicate,[2.5,97.5]).tolist();ci975=np.percentile(replicate,[1.25,98.75]).tolist()
        keys=('winner_nll','win_ece','win_binary_logloss','win_brier','implied_top2_logloss','implied_top3_logloss','implied_top2_brier','implied_top3_brier')
        diff={k:points[candidate][k]-points[baseline][k] if points[candidate][k] is not None and points[baseline][k] is not None else None for k in keys}
        contrasts[name]={'differences':diff,'nll_difference_ci95':ci95,'nll_difference_family95_ci':ci975,'nll_difference_ci975':ci975}
    return {'arms':points,'contrasts':contrasts,'accuracy_ci_note':'NLL two-contrast Bonferroni 97.5%; other metrics diagnostic points; ROI family separate'}

def policy_pair(frame,policy,b):
    records={a:point(frame,frame[f'{a}_p'].to_numpy(),policy) for a in ARMS}
    points={a:records[a][0] for a in ARMS};days=records['baseline'][4].index
    assert all(days.equals(records[a][4].index) for a in ARMS)
    nr=frame.groupby('race_date').race_id.nunique().reindex(days).to_numpy()
    draws=None;cash={}
    if len(days)>1:
        n=len(days);draws=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=b)
        cash={a:(draws@records[a][4].stake_yen.to_numpy(),draws@records[a][4].return_yen.to_numpy()) for a in ARMS}
    comparisons={};turnovers={}
    for name,(baseline,candidate) in CONTRASTS.items():
        roi95=familyroi=profit95=familyprofit=per95=familyper=None;undefined=0
        if draws is not None:
            valid=(cash[baseline][0]>0)&(cash[candidate][0]>0);undefined=int(np.count_nonzero(~valid))
            dp=(cash[candidate][1]-cash[candidate][0])-(cash[baseline][1]-cash[baseline][0]);dr=dp/(draws@nr)
            profit95=np.percentile(dp,[2.5,97.5]).tolist();familyprofit=np.percentile(dp,[.625,99.375]).tolist()
            per95=np.percentile(dr,[2.5,97.5]).tolist();familyper=np.percentile(dr,[.625,99.375]).tolist()
            if not undefined:
                dq=cash[candidate][1]/cash[candidate][0]-cash[baseline][1]/cash[baseline][0]
                roi95=np.percentile(dq,[2.5,97.5]).tolist();familyroi=np.percentile(dq,[.625,99.375]).tolist()
        bc=records[baseline][1]>0;ba=records[candidate][1]>0
        turnovers[name]={label:{'n_bets':int(mask.sum()),'n_hits':int(frame.loc[mask,'y_win'].sum())} for label,mask in [('added',ba&~bc),('removed',bc&~ba),('common',bc&ba)]}
        comparisons[name]={'roi_difference':points[candidate]['roi']-points[baseline]['roi'] if points[candidate]['roi'] is not None and points[baseline]['roi'] is not None else None,
            'roi_difference_ci95':roi95,'roi_difference_family95_ci':familyroi,'roi_difference_ci9875':familyroi,'undefined_roi_replicates':undefined,
            'profit_difference_yen':points[candidate]['profit_yen']-points[baseline]['profit_yen'],'profit_difference_ci95_yen':profit95,'profit_difference_family95_ci_yen':familyprofit,
            'profit_difference_per_race_ci95':per95,'profit_difference_per_race_family95_ci':familyper}
    years={str(y):{a:point(g.reset_index(drop=True),g[f'{a}_p'].to_numpy(),policy)[0] for a in ARMS} for y,g in frame.groupby(pd.to_datetime(frame.race_date).dt.year,sort=True)}
    return {'arms':points,'contrasts':comparisons,'by_year':years,'turnover':turnovers},records

def compare(a,b,tol=1e-7,path='root'):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,set(a)^set(b))
        for k in a:compare(a[k],b[k],tol,path+'/'+k)
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,tol,f'{path}/{i}')
    elif isinstance(a,(float,np.floating)):
        assert b is not None and np.isfinite(a) and abs(a-b)<=tol,(path,a,b)
    else:assert a==b,(path,a,b)
