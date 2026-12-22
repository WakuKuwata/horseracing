"""Reconstruct selected pedigree trials and audit distinct materialized inputs."""
import hashlib
import numpy as np
import pandas as pd
from scripts import jrdb_pedigree_300_contexts as R
C=R.C

def run():
 reg=C.sealed(C.read(R.OUT/'registration.json'),'registration_sha'); report=C.sealed(C.read(R.OUT/'report.json'),'report_sha')
 p=pd.read_parquet(R.prior.winner.verified(reg['panel'])); names=sorted({v for t in reg['trials'] for v in (t['feature'],t['subtract']) if v})
 b=pd.read_parquet(R.prior.winner.verified(reg['pedigree']),columns=R.KEYS+names)
 p=p.merge(b,on=R.KEYS,how='left',validate='one_to_one',sort=False).sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 contexts={'all':np.ones(len(p),bool),'age_le_3':p.age.le(3).to_numpy(), 'age_ge_4':p.age.ge(4).to_numpy(),'debut':p.career_starts.eq(0).to_numpy(),'career_1_2':p.career_starts.between(1,2).to_numpy(),'career_3_5':p.career_starts.between(3,5).to_numpy(),'career_ge_6':p.career_starts.ge(6).to_numpy(),'rest_ge_90':p.days_since_last.ge(90).to_numpy(),'front_pressure_ge_half':p.jrdb190_r_peer_front_share.ge(.5).to_numpy(),'high_workout':p.jrdb179_workout_index.ge(70).to_numpy()}
 fingerprints={}
 for t in reg['trials']:
  raw=p[t['feature']].to_numpy(float)
  if t['subtract']: raw=raw-p[t['subtract']].to_numpy(float)
  valid=contexts[t['context']] & np.isfinite(raw)
  value=np.where(valid,raw,0).astype('<f8'); h=hashlib.sha256(valid.tobytes()+value.tobytes()).hexdigest()
  fingerprints.setdefault(h,[]).append(t['round'])
 duplicates=[v for v in fingerprints.values() if len(v)>1]
 selected=[]
 for tid in (41,121):
  rec=C.sealed(C.read(R.OUT/'trials'/f'{tid:03}.json'),'trial_sha'); trial=reg['trials'][tid-1]; raw=p[trial['feature']].to_numpy(float)
  if trial['subtract']: raw=raw-p[trial['subtract']].to_numpy(float)
  mask=contexts[trial['context']] & np.isfinite(raw); pred=np.full(len(p),np.nan)
  for f in rec['folds']:
   idx=np.flatnonzero(p.year.to_numpy()==f['year']); z=np.zeros(len(idx)); ok=mask[idx]; z[ok]=np.clip((raw[idx[ok]]-f['mean'])/f['scale'],-4,4)
   ids=p.race_id.to_numpy()[idx]; starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
   pred[idx]=R.predict(p.current.to_numpy(float)[idx],z,starts,f['coefficient'])
  scope=p.year.between(2021,2026).to_numpy(); frame=p.loc[scope].copy(); q=pred[scope]; assert np.isfinite(q).all()
  winner=frame.won.to_numpy(bool); diff=-np.log(q[winner])+np.log(frame.current.to_numpy(float)[winner]); days=frame.race_date.to_numpy()[winner]
  daily=pd.DataFrame({'date':days,'diff':diff}).groupby('date').agg(total=('diff','sum'),n=('diff','size')); rng=np.random.default_rng(3002026); chunks=[]
  for _ in range(20):
   ix=rng.integers(0,len(daily),size=(500,len(daily))); chunks.append(daily.total.to_numpy()[ix].sum(axis=1)/daily.n.to_numpy()[ix].sum(axis=1))
  ci=np.quantile(np.concatenate(chunks),[.025,.975]).tolist()
  blocks={}
  for label,mask0 in [('all',np.ones(len(frame),bool)),('development',frame.year.le(2023).to_numpy()),('evaluation',frame.year.ge(2024).to_numpy())]:
   blocks[label]={'baseline':R.metrics(frame.loc[mask0],frame.current.to_numpy(float)[mask0]),'candidate':R.metrics(frame.loc[mask0],q[mask0])}
  selected.append({'round':tid,'hypothesis':rec['hypothesis'],'metrics':blocks,'paired_race_day_bootstrap_95ci':ci,'bootstrap_days':len(daily),'bootstrap_draws':10000})
 C.write(R.OUT/'audit.json',C.seal({'registration_sha':reg['registration_sha'],'materialized_input_unique':len(fingerprints),'duplicate_feature_contexts':duplicates,'selected':selected},'audit_sha'),immutable=True)
 print('unique',len(fingerprints),'duplicates',duplicates)
 for s in selected: print(s)

if __name__=='__main__': run()
