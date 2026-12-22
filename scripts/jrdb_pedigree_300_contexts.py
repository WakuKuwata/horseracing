"""Evaluate 300 registered pedigree-feature/context hypotheses against saved annual forecasts.

Each trial fits one small race-normalized residual coefficient, not a full model.
Historical UKC publication times and previous reuse of evaluation years limit adoption.
"""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_10am_anchored_search as prior

C=prior.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-context-300-20261128'
PROFILE=C.ROOT/'artifacts/sk-10am-pedigree-profile-retrain-20261126/features.parquet'
COLS=['clock','clock_turf_sprint','clock_turf_mile','clock_turf_middle','clock_turf_long','clock_dirt_sprint','clock_dirt_mile','clock_dirt_middle','clock_dirt_long','front_third','late_third','early_growth','clock_upper','clock_std']
CONTEXTS=['all','age_le_3','age_ge_4','debut','career_1_2','career_3_5','career_ge_6','rest_ge_90','front_pressure_ge_half','high_workout']
KEYS=['race_id','horse_id','race_date']

def definitions():
    bases=[(f'{line}_{s}',f'pp_{line}_{s}',None) for line in ('sire','damsire') for s in COLS]
    bases += [('sire_minus_damsire_clock','pp_sire_clock','pp_damsire_clock'),('sire_minus_damsire_growth','pp_sire_early_growth','pp_damsire_early_growth')]
    trials=[{'round':len(CONTEXTS)*i+j+1,'hypothesis':f'{name} | {ctx}','feature':a,'subtract':b,'context':ctx} for i,(name,a,b) in enumerate(bases) for j,ctx in enumerate(CONTEXTS)]
    assert len(trials)==len({x['hypothesis'] for x in trials})==300
    return trials

def metrics(frame,p):
    y=frame.won.to_numpy(float); ids=frame.race_id.to_numpy(); starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
    q=np.clip(p,1e-15,1-1e-15); order=np.argsort(q); bins=np.array_split(order,10)
    return {'races':int(len(starts)), 'starters':len(y), 'nll':float(-np.log(np.clip(p[y==1],1e-15,None)).mean()),
            'logloss':float(-(y*np.log(q)+(1-y)*np.log1p(-q)).mean()),'brier':float(np.mean((p-y)**2)),
            'ece':float(sum(len(i)/len(y)*abs(y[i].mean()-p[i].mean()) for i in bins if len(i)))}

def predict(p,x,starts,beta):
    mass=np.add.reduceat(p,starts); v=p*np.exp(np.clip(beta*x,-20,20)); den=np.add.reduceat(v,starts)
    counts=np.diff(np.r_[starts,len(p)]); return v*np.repeat(mass/den,counts)

def run():
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    reg0=prior.register(prior.OUT); source=reg0['sources']['annual_panel']; trials=definitions()
    registration=C.seal({'created_at':dt.datetime.now(dt.UTC).isoformat(),'trials':trials,'panel':source,'pedigree':prior.winner.ref(PROFILE),'code':prior.winner.ref(Path(__file__).resolve()),
      'method':'One predeclared pedigree feature and one context per trial; annual one-coefficient L2-regularized residual fitted through prior year, race probability mass retained.',
      'selection':'2021-2023 only; 2024-2026 previously inspected research evaluation, not untouched holdout.',
      'limitations':['300 feature-context combinations, not 300 independent biological discoveries','Only races with saved annual forecasts, not all historical races','Retrospective UKC publication before 10am is unproven','Evaluation years were previously reused; multiple testing']},'registration_sha')
    path=OUT/'registration.json'
    if path.exists():
        previous=C.sealed(C.read(path),'registration_sha')
        for k in ('trials','panel','pedigree','code','method','selection','limitations'): assert previous[k]==registration[k]
        registration=previous
    else: C.write(path,registration,immutable=True)
    p=pd.read_parquet(prior.winner.verified(source)); cols=sorted({x for t in trials for x in (t['feature'],t['subtract']) if x})
    blood=pd.read_parquet(PROFILE,columns=KEYS+cols); assert not blood.duplicated(KEYS).any()
    p=p.merge(blood,on=KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    assert p._merge.eq('both').all() and p.race_id.nunique()==17487 and len(p)==239004
    assert not p.duplicated(KEYS).any(); p=p.drop(columns='_merge')
    p=p.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
    assert p.groupby('race_id',sort=False).won.sum().eq(1).all()
    ids=p.race_id.to_numpy(); assert (p.groupby('race_id',sort=False).race_date.nunique()==1).all()
    def boundaries(f):
        r=f.race_id.to_numpy(); return np.r_[0,np.flatnonzero(r[1:]!=r[:-1])+1]
    contexts={'all':np.ones(len(p),bool),'age_le_3':p.age.le(3).to_numpy(), 'age_ge_4':p.age.ge(4).to_numpy(),
      'debut':p.career_starts.eq(0).to_numpy(),'career_1_2':p.career_starts.between(1,2).to_numpy(),
      'career_3_5':p.career_starts.between(3,5).to_numpy(),'career_ge_6':p.career_starts.ge(6).to_numpy(),
      'rest_ge_90':p.days_since_last.ge(90).to_numpy(),'front_pressure_ge_half':p.jrdb190_r_peer_front_share.ge(.5).to_numpy(),
      'high_workout':p.jrdb179_workout_index.ge(70).to_numpy()}
    years=list(range(2021,2027)); year_data={}
    for year in years:
        train=p[p.year.lt(year)]; hold=p[p.year.eq(year)]
        assert train.race_date.max()<hold.race_date.min() and train.race_id.nunique()>0 and hold.race_id.nunique()>0
        year_data[year]=(train.index.to_numpy(),hold.index.to_numpy(),boundaries(train),boundaries(hold),hold)
    def result_path(t): return OUT/'trials'/f'{t["round"]:03}.json'
    for ti,t in enumerate(trials):
        dest=result_path(t)
        if dest.exists():
            saved=C.sealed(C.read(dest),'trial_sha'); assert saved['registration_sha']==registration['registration_sha'] and saved['hypothesis']==t['hypothesis']; continue
        raw=p[t['feature']].to_numpy(float)
        if t['subtract']: raw=raw-p[t['subtract']].to_numpy(float)
        mask=contexts[t['context']] & np.isfinite(raw)
        fold=[]
        for year,(tr,te,starts,teststarts,held) in year_data.items():
            valid=tr[mask[tr]]; valid_eval=int(mask[te].sum())
            if len(valid)<100 or valid_eval<30: fold.append({'year':year,'status':'INSUFFICIENT_SUPPORT','train_supported':len(valid),'evaluation_supported':valid_eval}); continue
            mean=float(np.mean(raw[valid])); scale=float(np.std(raw[valid]));
            if scale<1e-10: fold.append({'year':year,'status':'NO_FEATURE_VARIATION','train_supported':len(valid),'evaluation_supported':valid_eval}); continue
            x=np.zeros(len(p),dtype=float); x[mask]=np.clip((raw[mask]-mean)/scale,-4,4)
            xp=x[tr]; pp=p.current.to_numpy(float)[tr]; won=p.won.to_numpy(bool)[tr]
            def objective(beta):
                predicted=predict(pp,xp,starts,beta)
                return float(-np.log(np.clip(predicted[won],1e-15,None)).mean()+.02*beta*beta)
            res=minimize_scalar(objective,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6})
            if not res.success or not np.isfinite(res.fun): raise RuntimeError('FIT_FAILED')
            q=predict(held.current.to_numpy(float),x[te],teststarts,float(res.x))
            baseline=metrics(held,held.current.to_numpy(float)); score=metrics(held,q)
            assert np.allclose(np.add.reduceat(q,teststarts),np.add.reduceat(held.current.to_numpy(float),teststarts),atol=1e-12)
            fold.append({'year':year,'status':'OK','train_last':p.race_date.iloc[tr].max(),'train_races':len(starts),'train_supported':len(valid),'evaluation_supported':valid_eval,'mean':mean,'scale':scale,'coefficient':float(res.x),'baseline':baseline,'candidate':score,'delta_nll':score['nll']-baseline['nll']})
        C.write(dest,C.seal({'registration_sha':registration['registration_sha'],**t,'folds':fold},'trial_sha'),immutable=True)
        if (ti+1)%25==0: print(f'completed {ti+1}/300',flush=True)
    results=[C.sealed(C.read(result_path(t)),'trial_sha') for t in trials]
    def weighted(r,yearset):
        f=[x for x in r['folds'] if x['year'] in yearset and x['status']=='OK']
        return sum(x['delta_nll']*x['baseline']['races'] for x in f)/sum(x['baseline']['races'] for x in f) if len(f)==len(yearset) else None
    eligible=[r for r in results if weighted(r,{2021,2022,2023}) is not None]
    eligible.sort(key=lambda r:weighted(r,{2021,2022,2023}))
    finalists=[]
    for r in eligible[:10]: finalists.append({'round':r['round'],'hypothesis':r['hypothesis'],'development_delta_nll':weighted(r,{2021,2022,2023}),'evaluation_delta_nll':weighted(r,{2024,2025,2026}),'folds':r['folds']})
    C.write(OUT/'report.json',C.seal({'status':'COMPLETE','registration_sha':registration['registration_sha'],'registered':len(trials),'completed':len(results),'successful_fits':sum(f['status']=='OK' for r in results for f in r['folds']),'unsupported_folds':sum(f['status']!='OK' for r in results for f in r['folds']),'selection_eligible':len(eligible),'development_selected_top10':finalists,'production_changes':0,'limitations':registration['limitations']},'report_sha'),immutable=True)
    print('report',OUT/'report.json',flush=True)

if __name__=='__main__':
    with C.lock(OUT/'run.lock'): run()
