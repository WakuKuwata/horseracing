"""Independently rebuild trial 161 with ambiguous sire histories withheld."""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_pedigree_41_staging as S, jrdb_maternal_clock204 as M
from scripts import jrdb_pedigree_after41_300 as T, jrdb_pedigree_300_contexts as B
C=S.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-after41-161-independent-safe-20261128'

def ref(p): return S.reference(p)

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 reg=C.sealed(C.read(T.OUT/'registration.json'),'registration_sha'); candidate=reg['trials'][160]
 assert candidate['round']==161 and candidate['context']=='all' and candidate['feature']=='pp_sire_clock_turf_long' and candidate['subtract']=='pp_sire_clock_turf_sprint'
 safety=C.sealed(C.read(B.prior.winner.verified(reg['safety_audit'])),'audit_sha'); conf=M.registration()
 refs={'registration':ref(T.OUT/'registration.json'),'history':conf['canonical_starts'],'clock':conf['clock_labels'],'keys':ref(S.KEYS),
       'old_profile':reg['pedigree'],'safety_audit':reg['safety_audit'],'safety_features':safety['annual_safety_features'],'code':ref(Path(__file__).resolve())}
 keys=pd.read_parquet(B.prior.winner.verified(refs['keys']))[['race_date','horse_id','sire']].sort_values(['horse_id','race_date'],kind='stable')
 assert not keys.duplicated(['horse_id','race_date']).any()
 panel=pd.read_parquet(B.prior.winner.verified(refs['safety_features']))
 original=pd.read_parquet(B.prior.winner.verified(refs['old_profile']),columns=B.KEYS+['pp_sire_clock_turf_long','pp_sire_clock_turf_sprint'])
 panel=panel.merge(original,on=B.KEYS,validate='one_to_one',sort=False).merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one',sort=False)
 panel=panel.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 assert len(panel)==239004 and panel.race_id.nunique()==17487
 hist=pd.read_parquet(B.prior.winner.verified(refs['history']),columns=B.KEYS+['track_type','distance'])
 hist=hist.loc[hist.track_type.eq('芝') & ((hist.distance.gt(2200)&hist.distance.le(5000)) | (hist.distance.gt(0)&hist.distance.le(1400)))].copy()
 clock=pd.read_parquet(B.prior.winner.verified(refs['clock']),columns=B.KEYS+['clock_target','reference_last_day'])
 assert clock.reference_last_day.str[:4].lt(clock.race_date.str[:4]).all()
 hist=hist.merge(clock,on=B.KEYS,validate='one_to_one').merge(keys,on=['race_date','horse_id'],how='left',validate='many_to_one').dropna(subset=['sire','clock_target'])
 hist['band']=np.where(hist.distance.gt(2200),'long','sprint')
 results=[]; coverage={}
 for year,portion in panel.groupby('year',sort=True):
  year=int(year); boundary=f'{year}-01-01'; k=keys.loc[keys.race_date.lt(boundary)]
  unique=k.groupby('horse_id').sire.nunique(); ambiguous=set(unique[unique.gt(1)].index)
  prior=k.drop_duplicates('horse_id',keep='last')[['horse_id','sire']].rename(columns={'sire':'prior_sire'}); prior['ambiguous']=prior.horse_id.isin(ambiguous)
  current=portion.merge(prior,on='horse_id',how='left',validate='many_to_one',sort=False)
  blocked=current.prior_sire.notna() & (current.ambiguous.fillna(False).astype(bool) | (current.sire.notna() & current.sire.ne(current.prior_sire)))
  current.loc[blocked,'sire']=None
  raw=hist.loc[hist.race_date.lt(boundary)]; past=raw.loc[~raw.horse_id.isin(ambiguous)]
  assert past.empty or past.race_date.max()<boundary
  computed={}
  for band in ('long','sprint'):
   individual=past.loc[past.band.eq(band)].groupby(['sire','horse_id']).clock_target.mean().rename('value').reset_index()
   totals=individual.groupby('sire').value.agg(['sum','count']).reset_index()
   computed[band]=S.values(current,totals,individual)
  contrast=(computed['long']-computed['sprint']).astype('float32')
  original_long=current.pp_sire_clock_turf_long.to_numpy(float);original_short=current.pp_sire_clock_turf_sprint.to_numpy(float)
  original_contrast=original_long-original_short
  modified=~np.isclose(contrast,original_contrast,rtol=1e-6,atol=1e-7,equal_nan=True)
  res=current[B.KEYS+['year','horse_number','won','current','deployed41_oof']].copy()
  res['safe_sire_long']=computed['long'];res['safe_sire_sprint']=computed['sprint'];res['safe_161_contrast']=contrast
  res['original_161_contrast']=original_contrast;res['target_identity_withheld']=blocked.to_numpy();res['contrast_changed']=modified
  coverage[str(year)]={'starters':len(res),'races':int(res.race_id.nunique()),'ambiguous_prior_horses':len(ambiguous),
   'excluded_ambiguous_offspring':int(raw.loc[raw.horse_id.isin(ambiguous),'horse_id'].nunique()),'target_identity_withheld':int(blocked.sum()),
   'valid_contrast':int(np.isfinite(contrast).sum()),'changed_from_old_contrast':int(modified.sum()),'last_training_history_date':None if past.empty else past.race_date.max()}
  print(year,coverage[str(year)],flush=True);results.append(res)
 frame=pd.concat(results,ignore_index=True);frame=frame.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 assert frame.loc[frame.year.ge(2021),'deployed41_oof'].notna().all()
 folds=[]; pred=[]
 for year in range(2022,2027):
  train=frame.loc[frame.year.ge(2021)&frame.year.lt(year)]; held=frame.loc[frame.year.eq(year)]
  assert train.race_date.max()<held.race_date.min() and train.year.min()==2021
  tr_valid=np.isfinite(train.safe_161_contrast.to_numpy(float));te_valid=np.isfinite(held.safe_161_contrast.to_numpy(float))
  x=train.safe_161_contrast.to_numpy(float);y=held.safe_161_contrast.to_numpy(float)
  assert tr_valid.sum()>=100 and te_valid.sum()>=30
  mu=float(x[tr_valid].mean());sigma=float(x[tr_valid].std());assert sigma>1e-10
  z=np.zeros(len(train)); z[tr_valid]=np.clip((x[tr_valid]-mu)/sigma,-4,4)
  z2=np.zeros(len(held)); z2[te_valid]=np.clip((y[te_valid]-mu)/sigma,-4,4)
  ps=train.deployed41_oof.to_numpy(float);pt=held.deployed41_oof.to_numpy(float); win=train.won.to_numpy(bool)
  starts=T.groups(train);teststarts=T.groups(held)
  def loss(beta):return float(-np.log(np.clip(T.forecast(ps,z,starts,beta)[win],1e-15,None)).mean()+.02*beta*beta)
  model=minimize_scalar(loss,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6});assert model.success and np.isfinite(model.fun)
  q=T.forecast(pt,z2,teststarts,float(model.x)); base=B.metrics(held,pt); new=B.metrics(held,q)
  assert np.allclose(np.add.reduceat(q,teststarts),np.add.reduceat(pt,teststarts),rtol=0,atol=1e-12)
  folds.append({'year':year,'training_first':train.race_date.min(),'training_last':train.race_date.max(),'training_races':len(starts),'training_supported':int(tr_valid.sum()),'evaluation_supported':int(te_valid.sum()),
    'mean':mu,'scale':sigma,'coefficient':float(model.x),'baseline41':base,'candidate':new,'delta_nll':new['nll']-base['nll']})
  pred.append(held[B.KEYS+['year','won']].assign(baseline41=pt,safe161=q));print('fold',year,'delta',folds[-1]['delta_nll'],flush=True)
 preds=pd.concat(pred,ignore_index=True); allmetrics={'baseline41':B.metrics(preds,preds.baseline41.to_numpy()),'candidate':B.metrics(preds,preds.safe161.to_numpy())}
 win=preds.loc[preds.won.astype(bool)].copy();win['d']=-np.log(win.safe161)+np.log(win.baseline41); daily=win.groupby('race_date').d.agg(['sum','size']); rng=np.random.default_rng(1612026);draws=[]
 for _ in range(20):
  ix=rng.integers(0,len(daily),size=(500,len(daily)));draws.append(daily['sum'].to_numpy()[ix].sum(axis=1)/daily['size'].to_numpy()[ix].sum(axis=1))
 features=OUT/'annual-161-features.parquet'; results_path=OUT/'predictions.parquet';changes=OUT/'changed-contrast.parquet'
 if any(p.exists() for p in (features,results_path,changes,OUT/'report.json')):raise FileExistsError('independent result exists')
 frame.to_parquet(features,index=False);preds.to_parquet(results_path,index=False);frame.loc[frame.contrast_changed].to_parquet(changes,index=False)
 C.write(OUT/'report.json',C.seal({'status':'COMPLETE','hypothesis':candidate,'sources':refs,'features':ref(features),'predictions':ref(results_path),'changed_rows':ref(changes),
   'coverage':coverage,'folds':folds,'overall':allmetrics,'ci_95':np.quantile(np.concatenate(draws),[.025,.975]).tolist(),
   'limitations':['Sire aliases with more than one historical key are withheld; unknown is not treated as zero.',
   'Historical acquisition times remain unproven; 2024-2026 were previously examined, 161 was selected after searching 300 hypotheses.',
   'The 41 baseline safety replay uses frozen original annual coefficients and is counterfactual in 2021-2025.',
   'JRDB retrospective 10am prices are not archived timestamped JRA prices.'],'production_changes':0},'report_sha'),immutable=True)
 print('overall',allmetrics,'ci',np.quantile(np.concatenate(draws),[.025,.975]),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):run()
