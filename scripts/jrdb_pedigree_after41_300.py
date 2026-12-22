"""300 distinct pedigree contrasts and contexts after production round 41.

Every candidate is one regularized residual feature, fitted using only prior-year
round-41 out-of-fold predictions. This is not 300 full-model retrainings.
"""
from __future__ import annotations
import datetime as dt
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_pedigree_300_contexts as B

C=B.C
ROOT=C.ROOT
OUT=ROOT/'artifacts/sk-10am-pedigree-after41-300-safe-20261128'
TRIAL41=ROOT/'artifacts/sk-10am-pedigree-context-300-20261128/trials/041.json'
TARGET=ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/target-fields.parquet'
STAGE=ROOT/'artifacts/sk-10am-pedigree-41-conservative-20261128/manifest.json'
SAFETY=ROOT/'artifacts/sk-10am-pedigree-41-annual-safety-20261128/audit.json'
CONTEXTS=('all','turf','dirt','sprint','mile','middle','long','debut','career_1_2','career_3_plus')

def definitions():
    # Twelve unlike the two father-minus-damsire contrasts already tested.
    attrs=[s for s in B.COLS if s not in ('clock','early_growth')]
    ops=[(f'sire_minus_damsire_{v}',f'pp_sire_{v}',f'pp_damsire_{v}') for v in attrs]
    for line in ('sire','damsire'):
        for band in ('sprint','mile','middle','long'):
            ops.append((f'{line}_turf_minus_dirt_{band}',f'pp_{line}_clock_turf_{band}',f'pp_{line}_clock_dirt_{band}'))
        for surface in ('turf','dirt'):
            for left,right in (('long','sprint'),('middle','mile')):
                ops.append((f'{line}_{surface}_{left}_minus_{right}',f'pp_{line}_clock_{surface}_{left}',f'pp_{line}_clock_{surface}_{right}'))
        ops.append((f'{line}_front_minus_late',f'pp_{line}_front_third',f'pp_{line}_late_third'))
    assert len(ops)==30 and len({v[0] for v in ops})==30
    result=[]
    for name,left,right in ops:
        for ctx in CONTEXTS:
            result.append({'round':len(result)+1,'hypothesis':f'{name} | {ctx}','feature':left,'subtract':right,'context':ctx})
    assert len(result)==len({t['hypothesis'] for t in result})==300
    return result

def groups(frame):
    r=frame.race_id.to_numpy();return np.r_[0,np.flatnonzero(r[1:]!=r[:-1])+1]

def forecast(p,z,starts,beta):
    out=B.predict(p,z,starts,beta)
    # Preserve production round-41 fallback for any race with an invalid >1 probability.
    idx=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(p)]))
    bad=np.unique(idx[out>1]); out[np.isin(idx,bad)]=p[np.isin(idx,bad)]
    return out

def load_panel(reg):
    p=pd.read_parquet(B.prior.winner.verified(reg['panel'])); p=p.loc[p.year.ge(2021)].copy()
    wanted=sorted({x for t in reg['trials'] for x in (t['feature'],t['subtract'])}|{'pp_sire_clock_turf_long'})
    blood=pd.read_parquet(B.prior.winner.verified(reg['pedigree']),columns=B.KEYS+wanted)
    p=p.merge(blood,on=B.KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    assert p._merge.eq('both').all();p=p.drop(columns='_merge')
    t=pd.read_parquet(B.prior.winner.verified(reg['target']),columns=B.KEYS+['track_type','distance'])
    p=p.merge(t,on=B.KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    assert p._merge.eq('both').all();p=p.drop(columns='_merge')
    p=p.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
    assert len(p)==177705 and p.race_id.nunique()==12996 and p.groupby('race_id',sort=False).won.sum().eq(1).all()
    trial=C.sealed(C.read(B.prior.winner.verified(reg['trial41'])),'trial_sha')
    stage=C.sealed(C.read(B.prior.winner.verified(reg['stage'])),'manifest_sha')
    assert stage['fold']==next(f for f in trial['folds'] if f['year']==2026) and stage['historical_replay_mismatch']==0
    safety=C.sealed(C.read(B.prior.winner.verified(reg['safety_audit'])),'audit_sha')
    safe=pd.read_parquet(B.prior.winner.verified(safety['annual_safety_features']),
                         columns=B.KEYS+['safe_41_feature','deployed41_oof'])
    p=p.merge(safe,on=B.KEYS,how='left',validate='one_to_one',sort=False,indicator=True)
    assert p._merge.eq('both').all();p=p.drop(columns='_merge')
    p['baseline41']=np.nan
    for fold in trial['folds']:
        y=fold['year']; idx=np.flatnonzero(p.year.to_numpy()==y); x=p.safe_41_feature.to_numpy(float)[idx]
        valid=np.isfinite(x);z=np.zeros(len(x));z[valid]=np.clip((x[valid]-fold['mean'])/fold['scale'],-4,4)
        part=p.iloc[idx]; base=part.current.to_numpy(float); q=forecast(base,z,groups(part),fold['coefficient'])
        assert np.allclose(q,part.deployed41_oof.to_numpy(float),rtol=0,atol=1e-12)
        if y==2026: assert np.isclose(B.metrics(part,q)['nll'],fold['candidate']['nll'],atol=1e-12,rtol=0)
        p.loc[idx,'baseline41']=q
    assert p.baseline41.notna().all()
    return p

def run():
    OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
    previous=B.prior.register(B.prior.OUT); trials=definitions()
    registration=C.seal({'created_at':dt.datetime.now(dt.UTC).isoformat(),'trials':trials,'panel':previous['sources']['annual_panel'],
      'pedigree':B.prior.winner.ref(B.PROFILE),'target':B.prior.winner.ref(TARGET),'trial41':B.prior.winner.ref(TRIAL41),
      'stage':B.prior.winner.ref(STAGE),'safety_audit':B.prior.winner.ref(SAFETY),'code':B.prior.winner.ref(Path(__file__).resolve()),
      'selection':'Rank using race-weighted NLL in 2022-2023 only; 2024-2026 are previously used temporal evaluations.',
      'training':'Each fold uses only round-41 OOF predictions for 2021 through the year before evaluation; no earlier 204 predictions relabeled as 41.',
      'limitations':['300 combinations of 30 pedigree contrasts and 10 conditions, not 300 independent biological theories',
       '2021 used for initial training only; evaluation covers 2022-2026 with saved annual forecasts, not every historical race',
       '2024-2026 and baseline 41 were repeatedly used in earlier experiments; multiple selection makes significance exploratory',
       'JRDB retrospective 10am win odds, not archived JRA official 10am odds','Parent names may have aliases; missing contrast components remain missing',
       '2021–2025 baseline is a counterfactual replay of the deployed identity safety rule using frozen original fold coefficients']},'registration_sha')
    path=OUT/'registration.json'
    if path.exists():
        old=C.sealed(C.read(path),'registration_sha')
        for k in ('trials','panel','pedigree','target','trial41','stage','safety_audit','code','selection','training','limitations'):assert old[k]==registration[k]
        registration=old
    else:C.write(path,registration,immutable=True)
    p=load_panel(registration); years=list(range(2022,2027)); values=p.baseline41.to_numpy(float)
    contexts={'all':np.ones(len(p),bool),'turf':p.track_type.eq('芝').to_numpy(),
       'dirt':p.track_type.isin(['ダ','ダート']).to_numpy(),'sprint':p.distance.le(1400).to_numpy(),
       'mile':p.distance.gt(1400).to_numpy() & p.distance.le(1800).to_numpy(),
       'middle':p.distance.gt(1800).to_numpy() & p.distance.le(2200).to_numpy(),
       'long':p.distance.gt(2200).to_numpy(), 'debut':p.career_starts.eq(0).to_numpy(),
       'career_1_2':p.career_starts.between(1,2).to_numpy(),'career_3_plus':p.career_starts.ge(3).to_numpy()}
    yearly={}
    for year in years:
        tr=np.flatnonzero(p.year.to_numpy()<year); te=np.flatnonzero(p.year.to_numpy()==year); a=p.iloc[tr]; b=p.iloc[te]
        assert a.year.min()==2021 and a.race_date.max()<b.race_date.min()
        yearly[year]=(tr,te,groups(a),groups(b),b)
    def file(t):return OUT/'trials'/f'{t["round"]:03}.json'
    hashes={}; duplicates=[]
    for i,t in enumerate(trials):
        raw=p[t['feature']].to_numpy(float)-p[t['subtract']].to_numpy(float)
        valid=contexts[t['context']] & np.isfinite(raw)
        # Positive affine transformations and sign reversals give the same
        # standardized design. Detect them without using outcomes.
        count=int(valid.sum()); center=float(raw[valid].mean()) if count else 0.0
        scale=float(raw[valid].std()) if count else 0.0
        normalized=(raw-center)/scale if scale>1e-12 else np.zeros(len(raw))
        norm=(np.where(valid,np.round(normalized,9),0)+0.0).astype('<f8')
        opposite=(np.where(valid,np.round(-normalized,9),0)+0.0).astype('<f8')
        first=hashlib.sha256(valid.tobytes()+norm.tobytes()).hexdigest(); second=hashlib.sha256(valid.tobytes()+opposite.tobytes()).hexdigest()
        signature=min(first,second); duplicate_of=hashes.get(signature);hashes.setdefault(signature,t['round'])
        if duplicate_of:duplicates.append([t['round'],duplicate_of])
        dest=file(t)
        if dest.exists():
            saved=C.sealed(C.read(dest),'trial_sha');assert saved['registration_sha']==registration['registration_sha'] and saved['signature']==signature;continue
        if duplicate_of:
            C.write(dest,C.seal({'registration_sha':registration['registration_sha'],**t,'signature':signature,'status':'DUPLICATE_OR_SIGN_REVERSED','duplicate_of':duplicate_of,'folds':[]},'trial_sha'),immutable=True);continue
        fold=[]
        for year,(tr,te,starts,teststarts,held) in yearly.items():
            fit_index=tr[valid[tr]]; supported=int(valid[te].sum())
            if len(fit_index)<100 or supported<30:
                fold.append({'year':year,'status':'INSUFFICIENT_SUPPORT','train_supported':len(fit_index),'evaluation_supported':supported});continue
            mu=float(np.mean(raw[fit_index]));sd=float(np.std(raw[fit_index]))
            if sd<1e-10:
                fold.append({'year':year,'status':'NO_FEATURE_VARIATION','train_supported':len(fit_index),'evaluation_supported':supported});continue
            z=np.zeros(len(p));z[valid]=np.clip((raw[valid]-mu)/sd,-4,4);pp=values[tr]; target=p.won.to_numpy(bool)[tr]
            def objective(beta): return float(-np.log(np.clip(forecast(pp,z[tr],starts,beta)[target],1e-15,None)).mean()+.02*beta*beta)
            result=minimize_scalar(objective,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6});assert result.success and np.isfinite(result.fun)
            q=forecast(values[te],z[te],teststarts,float(result.x)); baseline=B.metrics(held,values[te]); score=B.metrics(held,q)
            assert np.allclose(np.add.reduceat(q,teststarts),np.add.reduceat(values[te],teststarts),rtol=0,atol=1e-12)
            fold.append({'year':year,'status':'OK','train_first':p.race_date.iloc[tr].min(),'train_last':p.race_date.iloc[tr].max(),
              'train_races':len(starts),'train_supported':len(fit_index),'evaluation_supported':supported,
              'mean':mu,'scale':sd,'coefficient':float(result.x),'baseline':baseline,'candidate':score,'delta_nll':score['nll']-baseline['nll']})
        C.write(dest,C.seal({'registration_sha':registration['registration_sha'],**t,'signature':signature,'status':'EVALUATED','folds':fold},'trial_sha'),immutable=True)
        if (i+1)%25==0:print(f'evaluated {i+1}/300',flush=True)
    results=[C.sealed(C.read(file(t)),'trial_sha') for t in trials]
    def weighted(r,scope):
        f=[x for x in r['folds'] if x['year'] in scope and x['status']=='OK']
        return sum(x['delta_nll']*x['baseline']['races'] for x in f)/sum(x['baseline']['races'] for x in f) if len(f)==len(scope) else None
    elig=[r for r in results if weighted(r,{2022,2023}) is not None];elig.sort(key=lambda r:weighted(r,{2022,2023}))
    top=[{'round':r['round'],'hypothesis':r['hypothesis'],'development_delta_nll':weighted(r,{2022,2023}),
          'evaluation_delta_nll':weighted(r,{2024,2025,2026}),'folds':r['folds']} for r in elig[:10]]
    report=C.seal({'status':'COMPLETE','registration_sha':registration['registration_sha'],'registered':len(trials),
       'evaluated_distinct':sum(r['status']=='EVALUATED' for r in results),'duplicate_or_sign_reversed':duplicates,
       'successful_fits':sum(f['status']=='OK' for r in results for f in r['folds']),
       'unsupported_folds':sum(f['status']!='OK' for r in results for f in r['folds']),
       'selection_eligible':len(elig),'development_selected_top10':top,'limitations':registration['limitations'],
       'baseline':'Each evaluation-year 41 coefficient is trained through its prior year; 2026 matches deployed conservative stage.',
       'production_changes':0},'report_sha')
    C.write(OUT/'report.json',report,immutable=True);print('report',OUT/'report.json',flush=True)

if __name__=='__main__':
    with C.lock(OUT/'run.lock'):run()
