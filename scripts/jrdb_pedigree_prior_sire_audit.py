"""Re-evaluate sire turf-long effect with pedigree keys from earlier starts only.

Date-stamped historical archives do not prove contemporaneous receipt: research only.
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_pedigree_300_contexts as X, jrdb_maternal_clock204 as M

C=X.C
OUT=C.ROOT/'artifacts/sk-10am-pedigree-prior-sire-20261128'
KEYS_PATH=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/dated-sire-keys.parquet'

def run():
 OUT.mkdir(parents=True,exist_ok=True,mode=0o700)
 prior=X.prior.register(X.prior.OUT); inputs=M.registration(); feature=C.ROOT/'artifacts/sk-10am-pedigree-profile-retrain-20261126/features.parquet'
 refs={'panel':prior['sources']['annual_panel'],'keys':X.prior.winner.ref(KEYS_PATH),'history':inputs['canonical_starts'],'clock':inputs['clock_labels'],'old_features':X.prior.winner.ref(feature),'code':X.prior.winner.ref(Path(__file__).resolve())}
 reg=C.seal({'sources':refs,'created_at':dt.datetime.now(dt.UTC).isoformat(),'hypothesis':'Sire turf-long profile based on strictly earlier start source, each other horse averaged once, self excluded, prior-year outcomes only',
  'limitations':['UKC historical archive dates do not prove actual contemporaneous acquisition','Research only; historical evaluation and candidate were previously selected using these years','JRDB 10am retrospective odds, not JRA timestamped snapshots']},'registration_sha')
 path=OUT/'registration.json'
 if path.exists():
  prev=C.sealed(C.read(path),'registration_sha'); assert prev['sources']==refs; reg=prev
 else:C.write(path,reg,immutable=True)
 keys=pd.read_parquet(X.prior.winner.verified(refs['keys']))[['horse_id','race_date','sire']].sort_values(['horse_id','race_date'],kind='stable').reset_index(drop=True)
 assert not keys.duplicated(['horse_id','race_date']).any()
 keys['earlier_sire']=keys.groupby('horse_id',sort=False).sire.shift(1)
 keys['earlier_date']=keys.groupby('horse_id',sort=False).race_date.shift(1)
 assert keys.loc[keys.earlier_sire.notna(),'earlier_date'].lt(keys.loc[keys.earlier_sire.notna(),'race_date']).all()
 hist=pd.read_parquet(X.prior.winner.verified(refs['history']),columns=X.KEYS+['track_type','distance'])
 clock=pd.read_parquet(X.prior.winner.verified(refs['clock']),columns=X.KEYS+['clock_target','reference_last_day'])
 assert clock.reference_last_day.str[:4].lt(clock.race_date.str[:4]).all()
 hist=hist.loc[hist.track_type.eq('芝') & hist.distance.gt(2200) & hist.distance.le(5000)].merge(clock,on=X.KEYS,validate='one_to_one')
 hist=hist.merge(keys[['horse_id','race_date','earlier_sire']],on=['horse_id','race_date'],how='left',validate='many_to_one').dropna(subset=['earlier_sire','clock_target'])
 panel=pd.read_parquet(X.prior.winner.verified(refs['panel']))
 panel=panel.merge(keys[['horse_id','race_date','earlier_sire','earlier_date']],on=['horse_id','race_date'],how='left',validate='many_to_one',sort=False)
 assert len(panel)==239004 and not panel.duplicated(X.KEYS).any()
 old=pd.read_parquet(X.prior.winner.verified(refs['old_features']),columns=X.KEYS+['pp_sire_clock_turf_long'])
 panel=panel.merge(old,on=X.KEYS,how='left',validate='one_to_one',sort=False)
 panel=panel.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 pieces=[]
 for year,scope in panel.groupby('year',sort=True):
  past=hist.loc[hist.race_date.lt(f'{int(year)}-01-01')]
  assert past.empty or past.race_date.max()<scope.race_date.min()
  individuals=past.groupby(['earlier_sire','horse_id'],sort=False).clock_target.mean().rename('own').reset_index()
  agg=individuals.groupby('earlier_sire',sort=False).own.agg(['sum','count']).reset_index()
  cur=scope[['earlier_sire','horse_id']].merge(agg,on='earlier_sire',how='left',validate='many_to_one').merge(individuals,on=['earlier_sire','horse_id'],how='left',validate='many_to_one')
  count=cur['count'].fillna(0)-cur.own.notna().astype(int); total=cur['sum'].fillna(0)-cur.own.fillna(0)
  assert count.ge(0).all()
  val=np.where(count.gt(0),total/(count+10),np.nan)
  pieces.append(pd.DataFrame({'index':scope.index,'prior_sire_turf_long':val,'support':count.to_numpy()}))
  print(year,'targets',len(scope),'feature',np.isfinite(val).sum(),flush=True)
 feat=pd.concat(pieces).set_index('index').sort_index(); assert feat.index.equals(panel.index)
 panel=panel.join(feat); feature_path=OUT/'panel.parquet'; panel.to_parquet(feature_path,index=False)
 f=[]; predictions=[]
 for year in range(2021,2027):
  train=panel.loc[panel.year.lt(year)]; held=panel.loc[panel.year.eq(year)]
  assert train.race_date.max()<held.race_date.min()
  raw=panel.prior_sire_turf_long.to_numpy(float); valid=np.isfinite(raw); train_index=train.index.to_numpy(); test_index=held.index.to_numpy(); fit_index=train_index[valid[train_index]]
  mu=float(np.mean(raw[fit_index])); sd=float(np.std(raw[fit_index])); assert len(fit_index)>100 and sd>1e-10
  x=np.zeros(len(panel)); x[valid]=np.clip((raw[valid]-mu)/sd,-4,4)
  def bounds(frame):
   rid=frame.race_id.to_numpy();return np.r_[0,np.flatnonzero(rid[1:]!=rid[:-1])+1]
  starts=bounds(train); tstarts=bounds(held); p=train.current.to_numpy(float); won=train.won.to_numpy(bool)
  def objective(beta): return float(-np.log(np.clip(X.predict(p,x[train_index],starts,beta)[won],1e-15,None)).mean()+.02*beta*beta)
  result=minimize_scalar(objective,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6}); assert result.success
  pred=X.predict(held.current.to_numpy(float),x[test_index],tstarts,float(result.x)); base=X.metrics(held,held.current.to_numpy(float)); candidate=X.metrics(held,pred)
  f.append({'year':year,'train_first':train.race_date.min(),'train_last':train.race_date.max(),'train_races':len(starts),'supported_starters':int(valid[test_index].sum()),'mean':mu,'scale':sd,'coefficient':float(result.x),'baseline':base,'candidate':candidate,'delta_nll':candidate['nll']-base['nll']})
  predictions.append(held[X.KEYS+['won','current']].assign(candidate=pred,year=year))
  print(year,'delta_nll',f[-1]['delta_nll'],flush=True)
 out=pd.concat(predictions,ignore_index=True); predictions_path=OUT/'predictions.parquet'; out.to_parquet(predictions_path,index=False)
 valid=out.won.astype(bool); day=out.loc[valid,['race_date','current','candidate']].copy();day['delta']=-np.log(day.candidate)+np.log(day.current)
 totals=day.groupby('race_date').delta.agg(['sum','size']); rng=np.random.default_rng(414141); n=len(totals); draws=[]
 for _ in range(20):
  ix=rng.integers(0,n,size=(500,n)); draws.append(totals['sum'].to_numpy()[ix].sum(axis=1)/totals['size'].to_numpy()[ix].sum(axis=1))
 summary={'baseline':X.metrics(out,out.current.to_numpy(float)),'candidate':X.metrics(out,out.candidate.to_numpy(float))}
 C.write(OUT/'report.json',C.seal({'registration_sha':reg['registration_sha'],'panel':X.prior.winner.ref(feature_path),'predictions':X.prior.winner.ref(predictions_path),'folds':f,'overall':summary,'ci_95':np.quantile(np.concatenate(draws),[.025,.975]).tolist(),'limitations':reg['limitations']},'report_sha'),immutable=True)
 print('overall',summary,'ci',np.quantile(np.concatenate(draws),[.025,.975]),flush=True)

if __name__=='__main__':
 with C.lock(OUT/'run.lock'):run()
