"""Independent reconstruction of round 41 chronology, offspring averaging, self removal."""
from pathlib import Path
import datetime as dt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scripts import jrdb_maternal_clock204 as M
from scripts import jrdb_pedigree_300_contexts as E
C=E.C
O=C.ROOT/'artifacts/sk-10am-pedigree-41-temporal-independent-20261128'
P=C.ROOT/'artifacts/sk-10am-pedigree-patterns204-20261126/dated-sire-keys.parquet'
TRIAL=C.ROOT/'artifacts/sk-10am-pedigree-context-300-20261128/trials/041.json'
PROFILE=C.ROOT/'artifacts/sk-10am-pedigree-profile-retrain-20261126/features.parquet'

def run():
 O.mkdir(parents=True,exist_ok=True,mode=0o700)
 prior=M.registration(); priorreg=E.prior.register(E.prior.OUT)
 refs={'history':prior['canonical_starts'],'clock':prior['clock_labels'],'parent_keys':E.prior.winner.ref(P),'profile':E.prior.winner.ref(PROFILE),'panel':priorreg['sources']['annual_panel'],'trial':E.prior.winner.ref(TRIAL),'code':E.prior.winner.ref(Path(__file__).resolve())}
 for x in refs.values(): E.prior.winner.verified(x)
 k=pd.read_parquet(P,columns=['race_date','horse_id','sire']);assert not k.duplicated(['race_date','horse_id']).any()
 h=pd.read_parquet(E.prior.winner.verified(refs['history']),columns=E.KEYS+['track_type','distance'])
 h=h.loc[h.track_type.eq('芝')&h.distance.gt(2200)&h.distance.le(5000)]
 clk=pd.read_parquet(E.prior.winner.verified(refs['clock']),columns=E.KEYS+['clock_target','reference_last_day','reference_seconds','reference_scale','finish_seconds'])
 assert not clk.duplicated(E.KEYS).any()
 year=clk.race_date.str[:4].astype(int)
 future_clock=int((clk.reference_last_day.str[:4].astype(int)>=year).sum())
 expected=((clk.reference_seconds-clk.finish_seconds)/clk.reference_scale).clip(-6,6)
 max_diff=float(np.max(np.abs(expected-clk.clock_target)))
 assert future_clock==0 and max_diff<1e-12 and np.isfinite(clk.clock_target).all()
 h=h.merge(clk[E.KEYS+['clock_target','reference_last_day']],on=E.KEYS,validate='one_to_one').merge(k,on=['race_date','horse_id'],how='left',validate='many_to_one').dropna(subset=['sire','clock_target'])
 assert h.race_date.str[:4].astype(int).max()<=2025
 panel=pd.read_parquet(E.prior.winner.verified(refs['panel']))
 original=pd.read_parquet(PROFILE,columns=E.KEYS+['pp_sire_clock_turf_long'])
 panel=panel.merge(original,on=E.KEYS,validate='one_to_one',how='left',sort=False).merge(k,on=['race_date','horse_id'],validate='many_to_one',how='left',sort=False)
 assert len(panel)==239004 and panel.race_id.nunique()==17487
 panel=panel.sort_values(['race_date','race_id','horse_number'],kind='stable').reset_index(drop=True)
 allvals=np.full(len(panel),np.nan); annual=[]
 for y,target in panel.groupby('year',sort=True):
  historical=h[h.race_date.lt(f'{int(y)}-01-01')]; assert historical.empty or historical.race_date.max()<f'{int(y)}-01-01'
  indiv=historical.groupby(['sire','horse_id'],sort=False).clock_target.mean().rename('individual_mean').reset_index()
  assert not indiv.duplicated(['sire','horse_id']).any()
  aggregate=indiv.groupby('sire',sort=False).individual_mean.agg(['sum','count']).reset_index()
  scope=target[['sire','horse_id']].reset_index(drop=True)
  groups=scope.merge(aggregate,on='sire',how='left',validate='many_to_one',sort=False)
  own=scope.merge(indiv,on=['sire','horse_id'],how='left',validate='many_to_one',sort=False)
  count=groups['count'].fillna(0).to_numpy()-own.individual_mean.notna().to_numpy()
  sums=groups['sum'].fillna(0).to_numpy()-own.individual_mean.fillna(0).to_numpy()
  assert (count>=0).all()
  pred=np.where(count>0,sums/(count+10),np.nan).astype(np.float32)
  before=target.pp_sire_clock_turf_long.to_numpy(); mismatches=~np.isclose(pred,before,rtol=1e-6,atol=1e-7,equal_nan=True)
  assert not mismatches.any(),(y,int(mismatches.sum()))
  # Explicit paired check: the own-horse contribution is excluded from both numerator and denominator.
  index=np.flatnonzero(own.individual_mean.notna().to_numpy())
  assert np.allclose(sums[index]+own.individual_mean.to_numpy()[index],groups['sum'].to_numpy()[index])
  assert np.array_equal(count[index]+1,groups['count'].to_numpy()[index])
  allvals[target.index]=pred
  annual.append({'year':int(y),'target_rows':len(target),'prior_races':historical.race_id.nunique(),'prior_last_date':str(historical.race_date.max()),'historical_starts':len(historical),'individual_sire_horse_pairs':len(indiv),'target_own_contribution_removed':len(index),'matched_profiles':int(np.isfinite(pred).sum()),'profile_mismatches':int(mismatches.sum())})
 trial=C.sealed(C.read(TRIAL),'trial_sha'); folds=[]
 for fold in trial['folds']:
  y=fold['year']; train=panel.year.lt(y).to_numpy(); valid=train & np.isfinite(allvals); assert valid.sum()==fold['train_supported']
  mean=float(np.mean(allvals[valid].astype(float))); scale=float(np.std(allvals[valid].astype(float)))
  assert abs(mean-fold['mean'])<1e-12 and abs(scale-fold['scale'])<1e-12
  train_df=panel.loc[train]; assert train_df.race_date.max()==fold['train_last'] and fold['train_last']<f'{y}-01-01'
  rid=train_df.race_id.to_numpy(); starts=np.r_[0,np.flatnonzero(rid[1:]!=rid[:-1])+1]
  assert len(starts)==fold['train_races']
  raw=allvals[train].astype(float); finite=np.isfinite(raw); z=np.zeros(len(raw)); z[finite]=np.clip((raw[finite]-mean)/scale,-4,4)
  base=train_df.current.to_numpy(float); win=train_df.won.to_numpy(bool)
  def f(beta):return float(-np.log(np.clip(E.predict(base,z,starts,beta)[win],1e-15,None)).mean()+.02*beta*beta)
  result=minimize_scalar(f,bounds=(-.5,.5),method='bounded',options={'xatol':1e-6}); assert result.success
  delta=abs(float(result.x)-fold['coefficient']); assert delta<1e-10
  folds.append({'year':y,'train_first':train_df.race_date.min(),'train_last':fold['train_last'],'train_races':len(starts),'valid_training_rows':int(valid.sum()),'beta_absolute_difference':delta})
 out=C.seal({'status':'VERIFIED_TEMPORAL_AND_AGGREGATION','created_at':dt.datetime.now(dt.UTC).isoformat(),'sources':refs,'clock_rows':len(clk),'clock_reference_current_or_future_year':future_clock,'clock_target_max_absolute_formula_diff':max_diff,'per_year':annual,'coefficient_folds':folds,'limitations':['Archived pedigree parent linkage consistency is separately audited','Source collection timing is a separate issue','Evaluation years have been used for research selection']},'audit_sha')
 C.write(O/'audit.json',out,immutable=True)
 print('completed',len(clk),'clock rows',len(panel),'profiles','own removed',sum(v['target_own_contribution_removed'] for v in annual),'audit',O/'audit.json',flush=True)
 print(annual,flush=True)

if __name__=='__main__':run()
